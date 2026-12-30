mod common;

use ccb::*;
use std::collections::{BTreeMap, BTreeSet};

fn d(day: u8) -> Date {
    Date::from_ymd(2024, 1, day).unwrap()
}

fn spec(steps: u8) -> ConvertibleBondSpec {
    common::base_cb_spec("governance-cb", d(2), d(3), d(8 + steps), d(8), 10.0, 106.0)
}

fn resolve(s: ConvertibleBondSpec) -> ResolvedConvertibleBond {
    common::resolve_sse_2024(s, d(8))
}

fn market(spot: f64, vol: f64, rate: f64, hazard: f64) -> ConvertibleMarketSnapshot {
    common::flat_market(d(8), vec![1.0, 2.0], rate, Some(hazard), spot, vol, None)
}

fn grid() -> JointClauseReferenceConfig {
    JointClauseReferenceConfig {
        spot_nodes: 33,
        max_window_days: 8,
        max_joint_states: 100_000,
        steps_per_year: 1,
    }
}

fn rule(direction: TriggerDirection, threshold: f64) -> TriggerRule {
    TriggerRule {
        threshold,
        required_days: 2,
        window_days: 3,
        direction,
        ..Default::default()
    }
}

fn call(end: Date, trigger: Option<TriggerRule>) -> IssuerCallWindow {
    common::issuer_call(d(8), end, 100.0, false, trigger)
}

fn put(end: Date, trigger: Option<TriggerRule>) -> HolderPutWindow {
    common::holder_put(d(8), end, 110.0, false, trigger)
}

fn reset(date: Date, price: f64, trigger: Option<TriggerRule>) -> ResetRule {
    ResetRule {
        effective_date: date,
        lower_bound: price,
        upper_bound: None,
        reset_price: price,
        trigger,
        floor_ratio: None,
        statutory_floor: Some(StatutoryResetFloor {
            audited_bps: Some(price),
            par_floor: Some(1.0),
            avg_20d_spot: Some(price),
            prev_1d_spot: Some(price),
        }),
        source_id: "egm-reset".into(),
    }
}

fn history(c: &mut ResolvedConvertibleBond, rule: TriggerRule, bits: &[u8]) {
    let count = bits.iter().filter(|&&x| x == 1).count();
    c.state.trigger_counters.push(TriggerCounterState {
        rule,
        qualifying_days: count,
        window_observations: bits.len(),
        active: count >= rule.required_days,
        window_qualifying_mask: bits.iter().map(|&x| if x == 1 { 3 } else { 2 }).collect(),
        audit: vec![],
    });
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a:.16} != {b:.16} (tol {tol})");
}

// Independent exhaustive binary path tree: chronological bool vectors, no
// bitmask/DFA, no memoization and no reference-engine helper calls.
#[derive(Clone, Copy, Default)]
struct Split {
    cash: f64,
    equity: f64,
}
impl Split {
    fn total(self) -> f64 {
        self.cash + self.equity
    }
    fn max(self, other: Self) -> Self {
        if other.total() > self.total() {
            other
        } else {
            self
        }
    }
    fn min(self, other: Self) -> Self {
        if other.total() < self.total() {
            other
        } else {
            self
        }
    }
}

struct BinaryTree<'a> {
    spec: &'a ConvertibleBondSpec,
    steps: usize,
    sigma: f64,
    r: f64,
    hazard: f64,
}
impl BinaryTree<'_> {
    fn price(&self, t: usize, spot: f64, mut strike: f64, mut histories: [Vec<bool>; 3]) -> Split {
        let date = d(8 + t as u8);
        let active = |r: Option<TriggerRule>, h: &[bool]| {
            r.is_none_or(|r| h.iter().filter(|&&x| x).count() >= r.required_days)
        };
        for reset in &self.spec.resets {
            if reset.effective_date == date
                && active(reset.trigger, &histories[2])
                && reset.reset_price < strike
            {
                strike = reset.reset_price;
                histories[0].clear();
                histories[2].clear();
            }
        }
        let mut value = if t == self.steps {
            Split {
                cash: self.spec.maturity_redemption_pct,
                equity: 0.0,
            }
        } else {
            let up = (self.sigma / 365.0_f64.sqrt()).exp();
            let p = ((self.r / 365.0).exp() - 1.0 / up) / (up - 1.0 / up);
            let mut next = Split::default();
            for (factor, weight) in [(1.0 / up, 1.0 - p), (up, p)] {
                let child_spot = spot * factor;
                let mut child_histories = histories.clone();
                let rules = [
                    self.spec.issuer_calls.first().and_then(|x| x.trigger),
                    self.spec.holder_puts.first().and_then(|x| x.trigger),
                    self.spec.resets.first().and_then(|x| x.trigger),
                ];
                for (i, rule) in rules.iter().enumerate() {
                    if let Some(rule) = rule {
                        child_histories[i].push(rule.qualifies(child_spot, strike));
                        if child_histories[i].len() > rule.window_days {
                            child_histories[i].remove(0);
                        }
                    }
                }
                let v = self.price(t + 1, child_spot, strike, child_histories);
                next.cash += weight * (-(self.r + self.hazard * 0.6) / 365.0).exp() * v.cash;
                next.equity += weight * (-self.r / 365.0).exp() * v.equity;
            }
            next
        };
        let conversion = Split {
            cash: 0.0,
            equity: 100.0 * spot / strike,
        };
        value = value.max(conversion);
        for put in &self.spec.holder_puts {
            if date >= put.start_date && date <= put.end_date && active(put.trigger, &histories[1])
            {
                value = value.max(Split {
                    cash: put.price,
                    equity: 0.0,
                });
            }
        }
        for call in &self.spec.issuer_calls {
            if date >= call.start_date
                && date <= call.end_date
                && active(call.trigger, &histories[0])
            {
                value = value.min(
                    Split {
                        cash: call.price,
                        equity: 0.0,
                    }
                    .max(conversion),
                );
            }
        }
        value
    }
}

#[test]
fn exact_two_of_three_joint_history_matches_exhaustive_three_and_four_steps() {
    for steps in [3, 4] {
        for with_reset in [false, true] {
            let mut s = spec(steps);
            s.issuer_calls.push(call(
                s.maturity_date,
                Some(rule(TriggerDirection::AtLeast, 0.98)),
            ));
            s.holder_puts.push(put(
                s.maturity_date,
                Some(rule(TriggerDirection::AtMost, 0.97)),
            ));
            if with_reset {
                s.resets.push(reset(
                    d(10),
                    8.0,
                    Some(rule(TriggerDirection::AtMost, 1.05)),
                ));
            }
            let c = resolve(s.clone());
            let m = market(9.5, 1.1, 0.03, 0.02);
            let expected = BinaryTree {
                spec: &s,
                steps: steps as usize,
                sigma: 1.1,
                r: 0.03,
                hazard: 0.02,
            }
            .price(0, m.spot, 10.0, Default::default());
            let result = price_joint_clause_reference(&c, &m, &grid()).unwrap();
            close(result.total_price, expected.total(), 2e-11);
            close(result.cash_bond_component, expected.cash, 2e-11);
            close(result.equity_component, expected.equity, 2e-11);
            close(
                result.total_price,
                result.cash_bond_component + result.equity_component,
                1e-13,
            );
            assert!(result.joint_state_count > steps as usize);
        }
    }
}

#[test]
fn eviction_age_order_not_just_popcount_and_eight_bit_boundary() {
    let trigger = rule(TriggerDirection::AtLeast, 1.0);
    let mut s = spec(1);
    let mut clause = call(s.maturity_date, Some(trigger));
    clause.hard_protection_until = Some(d(8));
    clause.price = 90.0;
    s.issuer_calls.push(clause);
    let mut old = resolve(s.clone());
    let mut young = resolve(s);
    history(&mut old, trigger, &[1, 0, 1]);
    history(&mut young, trigger, &[0, 1, 1]);
    let m = market(8.0, 0.0, 0.0, 0.0);
    let a = price_joint_clause_reference(&old, &m, &grid()).unwrap();
    let b = price_joint_clause_reference(&young, &m, &grid()).unwrap();
    close(a.total_price, 106.0, 1e-12);
    close(b.total_price, 90.0, 1e-12);
    assert!(!a.call_active_at_spot); // protected today, not a second observation of spot
    let eight = TriggerRule {
        required_days: 8,
        window_days: 8,
        ..trigger
    };
    let mut s = spec(1);
    s.issuer_calls.push(call(s.maturity_date, Some(eight)));
    let mut c = resolve(s);
    history(&mut c, eight, &[1; 8]);
    let r = price_joint_clause_reference(&c, &m, &grid()).unwrap();
    assert!(r.call_active_at_spot);
    close(r.total_price, 100.0, 1e-12);
    let mut c = c.clone();
    c.spec.spec.issuer_calls[0].hard_protection_until = Some(d(8));
    // Re-resolve to remove today's exercise while retaining the full eight-bit history.
    let mut c = resolve(c.spec.spec);
    history(&mut c, eight, &[1; 8]);
    close(
        price_joint_clause_reference(&c, &m, &grid())
            .unwrap()
            .total_price,
        106.0,
        1e-12,
    );
}

#[test]
fn distinct_clause_histories_even_with_identical_trigger_rules() {
    let trigger = rule(TriggerDirection::AtLeast, 0.5);
    let mut s = spec(1);
    s.issuer_calls.push(call(d(9), Some(trigger)));
    s.holder_puts.push(put(d(9), Some(trigger)));
    let mut c = resolve(s);
    history(&mut c, trigger, &[1, 1]);
    history(&mut c, trigger, &[0, 0]);
    let r = price_joint_clause_reference(&c, &market(8.0, 0.0, 0.0, 0.0), &grid()).unwrap();
    assert!(r.call_active_at_spot);
    assert!(!r.put_active_at_spot);
    close(r.total_price, 100.0, 1e-12);
}

fn game_config() -> CbGovernanceGameConfig {
    CbGovernanceGameConfig {
        reference: grid(),
        allow_discretionary_reset: false,
        allow_call_waiver: false,
        ..Default::default()
    }
}

#[test]
fn no_discretion_recovers_independent_zero_sum_callable_putable_value() {
    let mut s = spec(2);
    s.issuer_calls
        .push(call(d(10), Some(rule(TriggerDirection::AtLeast, 1.001))));
    s.holder_puts
        .push(put(d(10), Some(rule(TriggerDirection::AtMost, 0.999))));
    let c = resolve(s.clone());
    let m = market(10.0, 0.7, 0.02, 0.01);
    let expected = BinaryTree {
        spec: &s,
        steps: 2,
        sigma: 0.7,
        r: 0.02,
        hazard: 0.01,
    }
    .price(0, 10.0, 10.0, Default::default());
    let r = solve_cb_governance_game(&c, &m, &game_config()).unwrap();
    close(r.holder_cb_value, expected.total(), 1e-11);
    close(
        r.holder_cb_value,
        price_joint_clause_reference(&c, &m, &grid())
            .unwrap()
            .total_price,
        1e-12,
    );
    assert!(r.max_unilateral_deviation_gain <= 1e-10);
}

fn equity_game() -> CbGovernanceGameConfig {
    CbGovernanceGameConfig {
        reference: grid(),
        issuer_objective: IssuerGovernanceObjective::MaximizeExistingShareholderValue,
        allow_discretionary_reset: true,
        allow_call_waiver: true,
        egm_notice_trading_days: 0,
        reset_floor_price: 5.0,
        existing_shares: 100.0,
        outstanding_cb_units: 10.0,
        firm_asset_value: 2000.0,
        available_redemption_cash: 0.0,
        distress_penalty: 1000.0,
        ..Default::default()
    }
}

// Independently enumerate the board's four root actions, both EGM ballots,
// each holder response, both stock paths and the second-stage board actions.
#[test]
fn exhaustive_two_stage_stackelberg_game_has_no_unilateral_gain() {
    let mut s = spec(1);
    s.issuer_calls.push(call(d(9), None));
    let mut p = put(d(9), None);
    p.price = 105.0;
    s.holder_puts.push(p);
    s.resets.push(reset(d(8), 5.0, None));
    let c = resolve(s);
    let m = market(8.0, 0.8, 0.0, 0.0);
    let cfg = equity_game();
    #[derive(Clone, Copy)]
    struct Pay {
        h: f64,
        g: f64,
    }
    fn cash(s: f64, amount: f64) -> Pay {
        Pay {
            h: amount,
            g: (250.0 * s - 10.0 * amount) / 100.0 - 10.0,
        }
    }
    fn conv(s: f64, k: f64) -> Pay {
        Pay {
            h: 100.0 * s / k,
            g: 250.0 * s / (100.0 + 1000.0 / k),
        }
    }
    fn holder(continuation: Pay, s: f64, k: f64, called: bool) -> Pay {
        let mut choices = vec![continuation, conv(s, k)];
        if !called {
            choices.push(cash(s, 105.0));
        }
        choices
            .into_iter()
            .reduce(|a, b| if b.h > a.h { b } else { a })
            .unwrap()
    }
    fn terminal(s: f64, k: f64, waived: bool) -> Pay {
        let no_call = holder(cash(s, 106.0), s, k, false);
        let call = holder(cash(s, 100.0), s, k, true);
        if !waived && call.g > no_call.g {
            call
        } else {
            no_call
        }
    }
    let u = (0.8 / 365.0_f64.sqrt()).exp();
    let p_up = (1.0 - 1.0 / u) / (u - 1.0 / u);
    let continuation = |k, waived| {
        let down = terminal(8.0 / u, k, waived);
        let up = terminal(8.0 * u, k, waived);
        Pay {
            h: (1.0 - p_up) * down.h + p_up * up.h,
            g: (1.0 - p_up) * down.g + p_up * up.g,
        }
    };
    let reject = holder(continuation(10.0, false), 8.0, 10.0, false);
    let approve = holder(continuation(5.0, false), 8.0, 5.0, false);
    let stakes = [0.4, 0.4];
    let ballots = [approve.g > reject.g; 2];
    let passed = |b: [bool; 2]| {
        stakes
            .iter()
            .zip(b)
            .map(|(s, yes)| if yes { *s } else { 0.0 })
            .sum::<f64>()
            >= 0.8 * 2.0 / 3.0
    };
    let vote = if passed(ballots) { approve } else { reject };
    let choices = [
        reject,
        holder(cash(8.0, 100.0), 8.0, 10.0, true),
        holder(continuation(10.0, true), 8.0, 10.0, false),
        vote,
    ];
    let best = choices
        .into_iter()
        .reduce(|a, b| if b.g > a.g { b } else { a })
        .unwrap();
    for action in choices {
        assert!(action.g - best.g <= 1e-10);
    }
    for voter in 0..2 {
        let mut b = ballots;
        b[voter] = !b[voter];
        let deviated = if passed(b) { approve } else { reject };
        assert!(deviated.g - vote.g <= 1e-10);
    }
    let result = solve_cb_governance_game(&c, &m, &cfg).unwrap();
    close(result.holder_cb_value, best.h, 1e-10);
    close(result.existing_shareholder_value_per_share, best.g, 1e-10);
    assert_eq!(
        result.initial_issuer_action,
        IssuerGovernanceAction::ProposeReset {
            new_conversion_price: 5.0
        }
    );
    assert!(result.egm_reset_approved_at_spot);
    assert!(result.max_unilateral_deviation_gain <= 1e-10);
    assert_eq!(result.optimal_waiver_days_at_spot, None);
}

#[test]
fn cb_owners_recuse_from_both_votes_and_attendance_denominator() {
    let voting = ShareholderVoteStructure {
        controlling_stake: 0.7,
        controlling_holds_cb: true,
        minority_attending_stake: 0.3,
        minority_holds_cb_fraction: 0.0,
    };
    assert!(!voting.approves_reset(100.0, -1.0).unwrap());
    assert!(voting.approves_reset(-100.0, 1.0).unwrap());
    assert!(
        ShareholderVoteStructure {
            controlling_holds_cb: false,
            ..voting
        }
        .approves_reset(100.0, -1.0)
        .unwrap()
    );
    assert!(
        !ShareholderVoteStructure {
            minority_holds_cb_fraction: 1.0,
            ..voting
        }
        .approves_reset(1.0, 1.0)
        .unwrap()
    );
    assert!(!voting.approves_reset(1.0, 0.0).unwrap());
    let threshold = ShareholderVoteStructure {
        controlling_stake: 0.5,
        controlling_holds_cb: false,
        minority_attending_stake: 0.25,
        minority_holds_cb_fraction: 0.0,
    };
    assert!(threshold.approves_reset(1.0, -1.0).unwrap()); // exactly 2/3
    let mut s = spec(1);
    s.resets.push(reset(d(8), 5.0, None));
    let c = resolve(s);
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = equity_game();
    cfg.shareholders = voting;
    assert!(
        solve_cb_governance_game(&c, &m, &cfg)
            .unwrap()
            .egm_reset_approved_at_spot
    );
    cfg.shareholders.minority_holds_cb_fraction = 1.0;
    let denied = solve_cb_governance_game(&c, &m, &cfg).unwrap();
    assert!(!denied.egm_reset_approved_at_spot);
    assert_eq!(
        denied.initial_issuer_action,
        IssuerGovernanceAction::Continue
    );
    close(denied.holder_cb_value, 106.0, 1e-12);
}

#[test]
fn legal_reset_floors_egm_lag_and_waiver_commitments_are_not_bypassed() {
    let mut s = spec(1);
    s.resets.push(reset(d(8), 5.0, None));
    let c = resolve(s);
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = equity_game();
    cfg.reset_floor_price = 6.0;
    assert_eq!(
        solve_cb_governance_game(&c, &m, &cfg)
            .unwrap()
            .initial_issuer_action,
        IssuerGovernanceAction::Continue
    );
    cfg.reset_floor_price = 1.0;
    cfg.reset_conversion_prices = vec![4.0];
    assert_eq!(
        solve_cb_governance_game(&c, &m, &cfg)
            .unwrap()
            .initial_issuer_action,
        IssuerGovernanceAction::Continue
    );
    cfg.reset_conversion_prices.clear();
    cfg.egm_notice_trading_days = 1;
    let delayed = solve_cb_governance_game(&c, &m, &cfg).unwrap();
    assert_eq!(
        delayed.initial_issuer_action,
        IssuerGovernanceAction::ProposeReset {
            new_conversion_price: 5.0
        }
    );
    assert!(!delayed.egm_reset_approved_at_spot);
    close(delayed.holder_cb_value, 160.0, 1e-12);
    cfg.egm_notice_trading_days = 2;
    assert_eq!(
        solve_cb_governance_game(&c, &m, &cfg)
            .unwrap()
            .initial_issuer_action,
        IssuerGovernanceAction::Continue
    );
    cfg.waiver_trading_days = vec![62];
    assert!(matches!(
        solve_cb_governance_game(&c, &m, &cfg),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn announced_call_preserves_conversion_option_until_resolved_deadline() {
    let mut s = spec(1);
    let mut clause = call(d(8), None);
    clause.notice_days = 1;
    s.issuer_calls.push(clause);
    let c = resolve(s);
    let m = market(10.0, 1.0, 0.0, 0.0);
    let u = (1.0 / 365.0_f64.sqrt()).exp();
    let p = (1.0 - 1.0 / u) / (u - 1.0 / u);
    let expected = (1.0 - p) * 100.0 + p * 100.0 * u;
    let r = solve_cb_governance_game(&c, &m, &game_config()).unwrap();
    close(r.holder_cb_value, expected, 1e-11);
    assert!(r.holder_cb_value > 100.0);
    assert_eq!(
        r.initial_issuer_action,
        IssuerGovernanceAction::AnnounceCall
    );
    assert_eq!(r.initial_holder_action, HolderGovernanceAction::Continue);
    close(
        price_joint_clause_reference(&c, &m, &grid())
            .unwrap()
            .total_price,
        expected,
        1e-11,
    );
}

#[test]
fn conditional_put_once_per_interest_year_rolls_on_actual_anniversary() {
    let trigger = TriggerRule {
        threshold: 2.0,
        direction: TriggerDirection::AtMost,
        ..Default::default()
    };
    let mut s = spec(4);
    let mut p = put(d(12), Some(trigger));
    p.price = 120.0;
    s.holder_puts.push(p);
    let mut c = resolve(s.clone());
    history(&mut c, trigger, &[1]);
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = game_config();
    cfg.initial_put_used_interest_year = Some(0);
    close(
        solve_cb_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_cb_value,
        106.0,
        1e-12,
    );
    cfg.annual_single_put_limit = false;
    let free = solve_cb_governance_game(&c, &market(8.0, 0.0, 0.01, 0.0), &cfg).unwrap();
    close(free.holder_cb_value, 120.0, 1e-12);
    assert_eq!(
        free.initial_holder_action,
        HolderGovernanceAction::DeclarePut
    );
    s.issue_date = Date::from_ymd(2023, 1, 10).unwrap();
    s.listing_date = Date::from_ymd(2023, 1, 11).unwrap();
    let mut c = resolve(s.clone());
    history(&mut c, trigger, &[1]);
    cfg.annual_single_put_limit = true;
    let renewed = solve_cb_governance_game(&c, &m, &cfg).unwrap();
    close(renewed.holder_cb_value, 120.0, 1e-12);
    assert_eq!(
        renewed.initial_holder_action,
        HolderGovernanceAction::Continue
    );
    s.issue_date = d(2);
    s.listing_date = d(3);
    s.holder_puts[0].trigger = None;
    close(
        solve_cb_governance_game(&resolve(s), &m, &cfg)
            .unwrap()
            .holder_cb_value,
        120.0,
        1e-12,
    );
}

fn no_fees() -> CbHedgeExecutionConfig {
    CbHedgeExecutionConfig {
        stock_stamp_duty_sell_bps: 0.0,
        ..Default::default()
    }
}
fn bar(day: u8, open: f64, close: f64, delta: f64) -> CbMarketSessionBar {
    CbMarketSessionBar {
        date: d(day),
        stock_open: open,
        stock_close: close,
        cb_dirty_close: 100.0,
        cb_model_delta: delta,
        stock_dividend_per_share: 0.0,
        cb_coupon_per_unit: 0.0,
        limit_up_locked: false,
        limit_down_locked: false,
        borrow_recall_shares: 0.0,
    }
}
fn order(day: u8, close_orders: Vec<CbHedgeOrder>) -> CbHedgeSessionOrders {
    CbHedgeSessionOrders {
        date: d(day),
        close_orders,
    }
}

#[test]
fn hedge_partial_sale_credits_only_the_shares_delivered() {
    let initial = CbHedgeInventoryState {
        sellable_shares: 1.0,
        locate_capacity_shares: 2.0,
        ..Default::default()
    };
    let report = replay_cb_t0_t1_hedge_book_with_orders(
        &initial,
        &[bar(8, 10.0, 10.0, 0.0)],
        &[order(8, vec![CbHedgeOrder::TradeStock { shares: -1e20 }])],
        &no_fees(),
    )
    .unwrap();
    assert_eq!(report.blocked_trade_count, 1);
    assert_eq!(report.final_state.short_borrowed_shares, 2.0);
    assert_eq!(report.final_state.cash, 30.0);
    assert_eq!(report.total_net_pnl, 0.0);
}

#[test]
fn hedge_replay_rejects_nonfinite_intermediate_pnl() {
    let initial = CbHedgeInventoryState {
        cb_units: 1e306,
        short_borrowed_shares: 1e307,
        locate_capacity_shares: 1e307,
        ..Default::default()
    };
    let mut bars = [bar(8, 16.0, 0.01, 0.0), bar(9, 0.01, 16.0, 0.0)];
    bars[0].cb_dirty_close = 160.0;
    bars[1].cb_dirty_close = 1.0;
    assert!(matches!(
        replay_cb_t0_t1_hedge_book_with_orders(&initial, &bars, &[], &no_fees()),
        Err(CbPricingError::NonFiniteResult)
    ));
}

#[test]
fn hedge_executable_quotes_must_round_to_a_positive_tick() {
    let initial = CbHedgeInventoryState::default();
    let mut session = bar(8, 10.0, 10.0, 0.0);
    let mut config = policy_config(CbConstrainedHedgeGridConfig::default(), 0.0);
    for price in [1e-16, 0.001] {
        session.cb_dirty_close = price;
        config.node_inputs[0][0].cb_dirty_price = price;
        assert_eq!(
            replay_cb_t0_t1_hedge_book(&initial, &[session], &no_fees()).is_ok(),
            price == 0.001
        );
        assert_eq!(
            solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).is_ok(),
            price == 0.001
        );
    }
}

#[test]
fn hedge_small_crr_jumps_preserve_both_reachable_observations() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        ..Default::default()
    };
    let mut config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 1,
            periods_per_session: 1,
            trading_sessions_per_year: 1,
            annual_stock_volatility: 1e-18,
            stock_trade_sizes: vec![0.0],
            terminal_conversion_ratio: 0.0,
            ..Default::default()
        },
        0.0,
    );
    config.node_inputs[1][1].cb_coupon_per_unit = 2.0;
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    assert_eq!(solved.constrained_expected_squared_error, 2.0);
    for path in [0, 1] {
        let tape = policy_tape(&config, path).0;
        let replay =
            replay_cb_t0_t1_optimal_policy(&solved, &tape, T0T1ReplayMode::OnGridExact).unwrap();
        assert_eq!(replay.realized_squared_errors, [4.0 * path as f64; 3]);
    }
    config.grid.annual_stock_drift = 2e-18;
    assert!(solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).is_err());
}

#[test]
fn zero_sellable_and_zero_locate_never_invents_short_inventory() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        ..Default::default()
    };
    let r = replay_cb_t0_t1_hedge_book(
        &initial,
        &[bar(8, 10.0, 11.0, 5.0), bar(9, 12.0, 12.0, 6.0)],
        &no_fees(),
    )
    .unwrap();
    assert!(r.blocked_trade_count > 0);
    assert_eq!(r.final_state.sellable_shares, 0.0);
    assert_eq!(r.final_state.short_borrowed_shares, 0.0);
    assert_eq!(r.final_state.cash, 0.0);
    close(r.session_pnls.iter().sum(), r.total_net_pnl, 1e-12);
}

#[test]
fn ordered_cb_t0_round_trip_stock_t1_and_conversion_delivery_reconcile() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        cash: 1000.0,
        ..Default::default()
    };
    let mut sessions = vec![
        bar(8, 10.0, 10.0, 0.0),
        bar(9, 11.0, 12.0, 0.0),
        bar(10, 12.0, 12.0, 0.0),
    ];
    sessions[1].limit_down_locked = true;
    let orders = vec![
        order(
            8,
            vec![
                CbHedgeOrder::TradeCb { units: 1.0 },
                CbHedgeOrder::TradeCb { units: -1.0 },
                CbHedgeOrder::TradeStock { shares: 5.0 },
                CbHedgeOrder::TradeStock { shares: -5.0 },
                CbHedgeOrder::ConvertCb {
                    units: 1.0,
                    face_per_unit: 100.0,
                    conversion_price: 10.0,
                },
                CbHedgeOrder::TradeStock { shares: -10.0 },
            ],
        ),
        order(9, vec![CbHedgeOrder::TradeStock { shares: -15.0 }]),
        order(10, vec![CbHedgeOrder::TradeStock { shares: -15.0 }]),
    ];
    let first =
        replay_cb_t0_t1_hedge_book_with_orders(&initial, &sessions[..1], &orders[..1], &no_fees())
            .unwrap();
    assert_eq!(first.final_state.cb_units, 0.0);
    assert_eq!(first.final_state.sellable_shares, 0.0);
    assert_eq!(first.final_state.locked_today_shares, 5.0);
    assert_eq!(first.final_state.pending_conversion_shares, 10.0);
    close(first.total_net_pnl, 0.0, 1e-12);
    let second =
        replay_cb_t0_t1_hedge_book_with_orders(&initial, &sessions[..2], &orders[..2], &no_fees())
            .unwrap();
    assert_eq!(second.final_state.sellable_shares, 15.0);
    assert_eq!(second.final_state.locked_today_shares, 0.0);
    let full =
        replay_cb_t0_t1_hedge_book_with_orders(&initial, &sessions, &orders, &no_fees()).unwrap();
    close(full.final_total_wealth, 1130.0, 1e-12);
    close(full.total_net_pnl, 30.0, 1e-12);
    close(full.overnight_gap_pnl, 15.0, 1e-12);
    close(full.unhedged_t1_lock_slippage, -15.0, 1e-12);
    assert_eq!(full.blocked_trade_count, 3);
    assert_eq!(full.final_state.sellable_shares, 0.0);
    close(full.session_pnls.iter().sum(), full.total_net_pnl, 1e-12);
}

#[test]
fn causal_open_retry_buys_cannot_be_resold_at_that_close() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        cash: 100.0,
        ..Default::default()
    };
    let mut sessions = vec![
        bar(8, 10.0, 10.0, -5.0),
        bar(9, 10.0, 11.0, 5.0),
        bar(10, 12.0, 12.0, 5.0),
    ];
    sessions[0].limit_up_locked = true;
    let first = replay_cb_t0_t1_hedge_book(&initial, &sessions[..1], &no_fees()).unwrap();
    assert_eq!(first.final_state.locked_today_shares, 0.0);
    let second = replay_cb_t0_t1_hedge_book(&initial, &sessions[..2], &no_fees()).unwrap();
    assert_eq!(second.final_state.locked_today_shares, 5.0);
    assert_eq!(second.final_state.sellable_shares, 0.0);
    close(second.final_state.cash, 50.0, 1e-12);
    let final_book = replay_cb_t0_t1_hedge_book(&initial, &sessions, &no_fees()).unwrap();
    assert_eq!(final_book.final_state.locked_today_shares, 0.0);
    assert_eq!(final_book.final_state.sellable_shares, 0.0);
    close(final_book.final_state.cash, 110.0, 1e-12);
    close(final_book.unhedged_t1_lock_slippage, -5.0, 1e-12);
}

#[test]
fn unfilled_recall_survives_limit_lock_and_reduces_future_locate() {
    let initial = CbHedgeInventoryState {
        short_borrowed_shares: 5.0,
        locate_capacity_shares: 5.0,
        cash: 100.0,
        ..Default::default()
    };
    let mut first_bar = bar(8, 10.0, 10.0, 0.0);
    first_bar.limit_up_locked = true;
    first_bar.borrow_recall_shares = 5.0;
    let first = replay_cb_t0_t1_hedge_book(&initial, &[first_bar], &no_fees()).unwrap();
    assert!(first.blocked_trade_count > 0);
    assert_eq!(first.final_state.short_borrowed_shares, 5.0);
    assert_eq!(first.final_state.locate_capacity_shares, 0.0);
    let full =
        replay_cb_t0_t1_hedge_book(&initial, &[first_bar, bar(9, 12.0, 12.0, 0.0)], &no_fees())
            .unwrap();
    assert_eq!(full.final_state.short_borrowed_shares, 0.0);
    close(full.final_state.cash, 40.0, 1e-12);
    close(full.total_net_pnl, -10.0, 1e-12);
}

#[test]
fn dividend_coupon_stamp_commission_and_calendar_funding_accounting() {
    let initial = CbHedgeInventoryState {
        cb_units: 2.0,
        sellable_shares: 10.0,
        locked_today_shares: 2.0,
        pending_conversion_shares: 3.0,
        short_borrowed_shares: 4.0,
        same_day_borrowed_shares: 0.0,
        locate_capacity_shares: 4.0,
        cash: 100.0,
    };
    let mut b = bar(8, 10.0, 11.0, 0.0);
    b.cb_dirty_close = 101.0;
    b.stock_dividend_per_share = 0.2;
    b.cb_coupon_per_unit = 1.5;
    let r = replay_cb_t0_t1_hedge_book_with_orders(&initial, &[b], &[], &no_fees()).unwrap();
    close(r.final_state.cash, 104.6, 1e-12);
    close(r.final_total_wealth, 427.6, 1e-12);
    close(r.total_net_pnl, 15.6, 1e-12);
    let config = CbHedgeExecutionConfig {
        stock_commission_bps: 2.0,
        cb_commission_bps: 1.0,
        annual_borrow_rate: 0.0365,
        annual_cash_rate: 0.073,
        ..Default::default()
    };
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        sellable_shares: 10.0,
        short_borrowed_shares: 2.0,
        locate_capacity_shares: 2.0,
        cash: 100.0,
        ..Default::default()
    };
    let orders = vec![order(
        8,
        vec![
            CbHedgeOrder::TradeStock { shares: -10.0 },
            CbHedgeOrder::TradeCb { units: -1.0 },
        ],
    )];
    let bars = [bar(8, 10.0, 10.0, 0.0), bar(11, 10.0, 10.0, 0.0)];
    let r = replay_cb_t0_t1_hedge_book_with_orders(&initial, &bars, &orders, &config).unwrap();
    let cash_after_trades = 100.0 + 100.0 * (1.0 - 7.0 / 10_000.0) + 100.0 * (1.0 - 1.0 / 10_000.0);
    close(
        r.final_state.cash,
        cash_after_trades * (0.073_f64 * 3.0 / 365.0).exp() - 20.0 * 0.0365 * 3.0 / 365.0,
        1e-11,
    );
    close(r.session_pnls.iter().sum(), r.total_net_pnl, 1e-12);
}

// Independent finite policy enumeration with signed total holdings. For this
// fee-free two-step test all inventories are integral and cash is path-exact.
#[allow(clippy::too_many_arguments)]
fn exhaustive_hedge(
    t: usize,
    spot: f64,
    shares: f64,
    locked: f64,
    cash: f64,
    relaxed: bool,
    u: f64,
    p: f64,
) -> f64 {
    if t == 2 {
        return (cash + shares * spot + (10.0 * spot).max(100.0) - 100.0).powi(2);
    }
    [-10.0, 0.0, 10.0]
        .into_iter()
        .filter_map(|trade| {
            if !relaxed && trade < 0.0 && -trade > shares - locked {
                return None;
            }
            let next_shares = shares + trade;
            let next_locked = locked + trade.max(0.0);
            let next_cash = cash - trade * spot;
            Some(
                (1.0 - p)
                    * exhaustive_hedge(
                        t + 1,
                        spot / u,
                        next_shares,
                        next_locked,
                        next_cash,
                        relaxed,
                        u,
                        p,
                    )
                    + p * exhaustive_hedge(
                        t + 1,
                        spot * u,
                        next_shares,
                        next_locked,
                        next_cash,
                        relaxed,
                        u,
                        p,
                    ),
            )
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn hedge_dynamic_program_matches_exhaustive_policies_and_strict_relaxation() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        ..Default::default()
    };
    let cfg = CbConstrainedHedgeGridConfig {
        horizon_sessions: 1,
        periods_per_session: 2,
        annual_stock_volatility: 0.8,
        execution: no_fees(),
        ..Default::default()
    };
    let u = (0.8 / 504.0_f64.sqrt()).exp();
    let p = (1.0 - 1.0 / u) / (u - 1.0 / u);
    let result = solve_cb_t0_t1_constrained_hedge(&initial, &cfg).unwrap();
    close(
        result.min_expected_squared_hedging_error,
        exhaustive_hedge(0, 10.0, 0.0, 0.0, 0.0, false, u, p),
        1e-10,
    );
    close(
        result.unconstrained_hedging_error,
        exhaustive_hedge(0, 10.0, 0.0, 0.0, 0.0, true, u, p),
        1e-10,
    );
    assert!(result.min_expected_squared_hedging_error > result.unconstrained_hedging_error + 1e-5);
    close(
        result.t1_constraint_variance_penalty,
        result.min_expected_squared_hedging_error - result.unconstrained_hedging_error,
        1e-12,
    );
    assert!(result.optimal_initial_stock_trade >= 0.0);
    let locked = CbHedgeInventoryState {
        cb_units: 1.0,
        locked_today_shares: 10.0,
        cash: -100.0,
        ..Default::default()
    };
    let sellable = CbHedgeInventoryState {
        sellable_shares: 10.0,
        locked_today_shares: 0.0,
        ..locked
    };
    let a = solve_cb_t0_t1_constrained_hedge(&locked, &cfg).unwrap();
    let b = solve_cb_t0_t1_constrained_hedge(&sellable, &cfg).unwrap();
    assert!(a.min_expected_squared_hedging_error > b.min_expected_squared_hedging_error);
}

#[test]
fn zero_volatility_ample_inventory_has_zero_squared_error_and_pnl_residual() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        sellable_shares: 10.0,
        cash: -100.0,
        ..Default::default()
    };
    let cfg = CbConstrainedHedgeGridConfig {
        annual_stock_volatility: 0.0,
        execution: no_fees(),
        ..Default::default()
    };
    let r = solve_cb_t0_t1_constrained_hedge(&initial, &cfg).unwrap();
    assert!(r.min_expected_squared_hedging_error < 1e-10);
    assert!(r.unconstrained_hedging_error < 1e-10);
    assert!(r.t1_constraint_variance_penalty < 1e-10);
    let replay = replay_cb_t0_t1_hedge_book(
        &initial,
        &[bar(8, 10.0, 10.0, 0.0), bar(9, 10.0, 10.0, 0.0)],
        &no_fees(),
    )
    .unwrap();
    close(replay.total_net_pnl, 0.0, 1e-12);
    close(replay.overnight_gap_pnl, 0.0, 1e-12);
}

#[test]
fn fees_and_funding_keep_relaxed_dp_a_superset_even_for_overfunded_books() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        locked_today_shares: 10.0,
        locate_capacity_shares: 10.0,
        cash: 5.0,
        ..Default::default()
    };
    let cfg = CbConstrainedHedgeGridConfig {
        horizon_sessions: 1,
        execution: CbHedgeExecutionConfig {
            stock_commission_bps: 10.0,
            annual_borrow_rate: 0.2,
            annual_cash_rate: -0.01,
            ..Default::default()
        },
        ..Default::default()
    };
    let r = solve_cb_t0_t1_constrained_hedge(&initial, &cfg).unwrap();
    assert!(r.min_expected_squared_hedging_error >= r.unconstrained_hedging_error - 1e-10);
}

#[test]
fn invalid_inputs_and_resource_budgets_fail_with_typed_errors() {
    let c = resolve(spec(2));
    let m = market(10.0, 0.5, 0.0, 0.0);
    for config in [
        JointClauseReferenceConfig {
            max_window_days: 9,
            ..grid()
        },
        JointClauseReferenceConfig {
            max_joint_states: 1,
            ..grid()
        },
        JointClauseReferenceConfig {
            spot_nodes: 1,
            ..grid()
        },
    ] {
        assert!(matches!(
            price_joint_clause_reference(&c, &m, &config),
            Err(CbPricingError::ResourceLimit(_))
        ));
    }
    let mut cfg = game_config();
    cfg.shareholders.minority_holds_cb_fraction = f64::NAN;
    assert!(matches!(
        solve_cb_governance_game(&c, &m, &cfg),
        Err(CbPricingError::InvalidRequest(_))
    ));
    let mut wrong = m.clone();
    wrong.valuation_date = d(9);
    assert!(price_joint_clause_reference(&c, &wrong, &grid()).is_err());
    let mut broken = m.clone();
    broken.discount_curve.times.clear();
    assert!(price_joint_clause_reference(&c, &broken, &grid()).is_err());
    let mut broken = m.clone();
    broken.credit_curve.as_mut().unwrap().hazard_rates[0] = -0.1;
    assert!(price_joint_clause_reference(&c, &broken, &grid()).is_err());
    let initial = CbHedgeInventoryState::default();
    assert!(replay_cb_t0_t1_hedge_book(&initial, &[], &no_fees()).is_err());
    assert!(
        replay_cb_t0_t1_hedge_book(
            &initial,
            &[bar(9, 10.0, 10.0, 0.0), bar(8, 10.0, 10.0, 0.0)],
            &no_fees()
        )
        .is_err()
    );
    let mut bad_tick = bar(8, 10.0, 10.0, 0.0);
    bad_tick.cb_dirty_close = 100.0005;
    assert!(replay_cb_t0_t1_hedge_book(&initial, &[bad_tick], &no_fees()).is_err());
    assert!(
        replay_cb_t0_t1_hedge_book(
            &CbHedgeInventoryState {
                sellable_shares: -1.0,
                ..initial
            },
            &[bar(8, 10.0, 10.0, 0.0)],
            &no_fees()
        )
        .is_err()
    );
    assert!(matches!(
        solve_cb_t0_t1_constrained_hedge(
            &initial,
            &CbConstrainedHedgeGridConfig {
                max_states: 1,
                ..Default::default()
            }
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
    assert!(
        solve_cb_t0_t1_constrained_hedge(
            &initial,
            &CbConstrainedHedgeGridConfig {
                stock_trade_sizes: vec![-1.0, 1.0],
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn governance_supports_thirty_and_sixty_four_close_histories_but_reference_stays_u8() {
    for window in [30, 64] {
        let trigger = TriggerRule {
            threshold: 1.0,
            required_days: window,
            window_days: window,
            ..Default::default()
        };
        let mut s = spec(1);
        let mut clause = call(d(9), Some(trigger));
        clause.hard_protection_until = Some(d(8));
        s.issuer_calls.push(clause);
        let mut c = resolve(s);
        history(&mut c, trigger, &vec![1; window]);
        let m = market(8.0, 0.0, 0.0, 0.0);
        close(
            solve_cb_governance_game(&c, &m, &game_config())
                .unwrap()
                .holder_cb_value,
            106.0,
            1e-12,
        );
        assert!(matches!(
            price_joint_clause_reference(&c, &m, &grid()),
            Err(CbPricingError::ResourceLimit(_))
        ));
    }
}

#[test]
fn optimal_waiver_is_a_commitment_and_expiry_restarts_the_call_counter() {
    for (steps, days) in [(1, 63), (2, 1)] {
        let trigger = rule(TriggerDirection::AtLeast, 0.5);
        let mut s = spec(steps);
        s.issuer_calls.push(call(s.maturity_date, Some(trigger)));
        let mut p = put(d(8), None);
        p.price = 112.0;
        s.holder_puts.push(p);
        let mut c = resolve(s);
        history(&mut c, trigger, &[1, 1]);
        let m = market(10.0, 4.0, 0.0, 0.0);
        let mut cfg = equity_game();
        cfg.allow_discretionary_reset = false;
        // The one-day commitment is an explicit small-game benchmark, not a legal default.
        cfg.minimum_waiver_trading_days = days;
        cfg.waiver_trading_days = vec![days];
        let r = solve_cb_governance_game(&c, &m, &cfg).unwrap();
        let vanilla = spec(steps);
        let expected = BinaryTree {
            spec: &vanilla,
            steps: steps as usize,
            sigma: 4.0,
            r: 0.0,
            hazard: 0.0,
        }
        .price(0, 10.0, 10.0, Default::default());
        assert_eq!(
            r.initial_issuer_action,
            IssuerGovernanceAction::WaiveCall {
                waiver_trading_days: days
            }
        );
        assert_eq!(r.initial_holder_action, HolderGovernanceAction::Continue);
        assert_eq!(r.optimal_waiver_days_at_spot, Some(days));
        close(r.holder_cb_value, expected.total(), 2e-11);
        assert!(r.max_unilateral_deviation_gain <= 1e-10);
    }
}

#[test]
fn diffusion_substeps_never_count_as_extra_exchange_closes() {
    let mut s = spec(1);
    s.issuer_calls
        .push(call(d(9), Some(rule(TriggerDirection::AtLeast, 0.5))));
    let config = JointClauseReferenceConfig {
        steps_per_year: 365 * 256,
        ..grid()
    };
    let r =
        price_joint_clause_reference(&resolve(s), &market(8.0, 0.0, 0.0, 0.0), &config).unwrap();
    close(r.total_price, 106.0, 1e-12);
    assert_eq!(r.joint_state_count, 257);
    let excessive = JointClauseReferenceConfig {
        steps_per_year: 100_000,
        ..config
    };
    let mut long = spec(4);
    long.maturity_date = Date::from_ymd(2024, 2, 8).unwrap();
    long.conversion.window_end = long.maturity_date;
    assert!(matches!(
        price_joint_clause_reference(&resolve(long), &market(8.0, 0.0, 0.0, 0.0), &excessive),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn coupons_final_coupon_inclusion_and_explicit_default_are_cash_not_equity() {
    let mut s = spec(1);
    s.coupons.push(CouponPeriod {
        start_date: d(8),
        end_date: d(9),
        payment_date: d(9),
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let m = market(1.0, 0.0, 0.03, 0.02);
    let cash_discount = (-(0.03_f64 + 0.02 * 0.6) / 365.0).exp();
    let r = price_joint_clause_reference(&resolve(s.clone()), &m, &grid()).unwrap();
    close(r.cash_bond_component, 106.1 * cash_discount, 1e-11);
    close(r.equity_component, 0.0, 1e-12);
    s.final_coupon_included_in_redemption = true;
    close(
        price_joint_clause_reference(&resolve(s.clone()), &m, &grid())
            .unwrap()
            .total_price,
        106.0 * cash_discount,
        1e-11,
    );
    s.default_terms.default_date = Some(d(8));
    close(
        price_joint_clause_reference(&resolve(s), &m, &grid())
            .unwrap()
            .total_price,
        40.0,
        1e-12,
    );
}

#[test]
fn exact_reference_rejects_incomplete_or_ambiguous_history_instead_of_fabricating_age() {
    let trigger = rule(TriggerDirection::AtLeast, 1.0);
    let mut s = spec(1);
    s.issuer_calls.push(call(d(9), Some(trigger)));
    let mut c = resolve(s.clone());
    history(&mut c, trigger, &[1, 0, 1]);
    c.state.trigger_counters[0].window_qualifying_mask.clear();
    assert!(price_joint_clause_reference(&c, &market(8.0, 0.0, 0.0, 0.0), &grid()).is_err());
    s.holder_puts.push(put(d(9), Some(trigger)));
    let mut c = resolve(s);
    history(&mut c, trigger, &[1, 1]);
    assert!(price_joint_clause_reference(&c, &market(8.0, 0.0, 0.0, 0.0), &grid()).is_err());
}

#[test]
fn hedge_dp_releases_purchases_only_at_next_session_not_next_price_move() {
    let sigma = 0.8;
    let u = (sigma / 504.0_f64.sqrt()).exp();
    let p = (1.0 - 1.0 / u) / (u - 1.0 / u);
    let fair_liability = 100.0 + p * p * (100.0 * u * u - 100.0);
    let initial = CbHedgeInventoryState {
        cash: fair_liability,
        ..Default::default()
    };
    let same_day = CbConstrainedHedgeGridConfig {
        horizon_sessions: 1,
        periods_per_session: 2,
        annual_stock_volatility: sigma,
        stock_trade_sizes: vec![-10.0, -5.0, 0.0, 5.0, 10.0],
        execution: no_fees(),
        target_cash: 0.0,
        target_cb_units: 1.0,
        ..Default::default()
    };
    // Same stock law, horizon, target and actions; only the session boundary changes.
    let next_day = CbConstrainedHedgeGridConfig {
        horizon_sessions: 2,
        periods_per_session: 1,
        trading_sessions_per_year: 504,
        ..same_day.clone()
    };
    let locked = solve_cb_t0_t1_constrained_hedge(&initial, &same_day).unwrap();
    let released = solve_cb_t0_t1_constrained_hedge(&initial, &next_day).unwrap();
    assert!(locked.optimal_initial_stock_trade > 0.0);
    assert!(
        locked.min_expected_squared_hedging_error
            > released.min_expected_squared_hedging_error + 1e-6
    );
    close(
        locked.unconstrained_hedging_error,
        released.unconstrained_hedging_error,
        1e-10,
    );
    close(
        released.min_expected_squared_hedging_error,
        released.unconstrained_hedging_error,
        1e-10,
    );
    let deepest = CbConstrainedHedgeGridConfig {
        horizon_sessions: 64,
        periods_per_session: 1,
        annual_stock_volatility: 0.0,
        stock_trade_sizes: vec![0.0],
        target_cash: 0.0,
        ..Default::default()
    };
    close(
        solve_cb_t0_t1_constrained_hedge(&CbHedgeInventoryState::default(), &deepest)
            .unwrap()
            .min_expected_squared_hedging_error,
        0.0,
        1e-12,
    );
}

#[test]
fn installment_redemptions_continue_with_principal_and_shareholder_cash_depletion() {
    let mut s = spec(4);
    s.maturity_redemption_pct = 100.0;
    s.transfer_restrictions.restricted = true;
    for (day, source) in [(9, "first"), (10, "second")] {
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(day),
                fraction: 0.5,
                source_id: source.into(),
            });
    }
    s.coupons.push(CouponPeriod {
        start_date: d(8),
        end_date: d(12),
        payment_date: d(12),
        kind: CouponKind::Fixed {
            rate: 0.01 * 365.0 / 4.0,
        },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve(s);
    for rate in [0.0, 0.02] {
        let m = market(1.0, 0.0, rate, 0.0);
        let expected = c
            .event_book
            .events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::Redemption | EventKind::Coupon))
            .map(|e| e.cash_amount * m.discount_factor((e.date - d(8)) as f64 / 365.0))
            .sum::<f64>();
        let reference = price_joint_clause_reference(&c, &m, &grid()).unwrap();
        let cfg = game_config();
        let game = solve_cb_governance_game(&c, &m, &cfg).unwrap();
        close(reference.total_price, expected, 1e-10);
        close(game.holder_cb_value, expected, 1e-10);
        close(
            game.existing_shareholder_value_per_share,
            (cfg.firm_asset_value - expected * cfg.outstanding_cb_units) / cfg.existing_shares,
            1e-10,
        );
    }
}

#[test]
fn conversion_accrues_on_election_principal_in_both_governance_prices() {
    let m = market(14., 0., 0., 0.);
    for (day, fraction, cash, shares) in [(10, 0.5, 7., 10.), (10, 1., 7., 10.), (9, 0.5, 53.5, 5.)]
    {
        let mut s = spec(4);
        s.conversion.window_start = d(9);
        s.conversion.window_end = d(9);
        s.conversion.accrued_interest = true;
        s.conversion_settlement.accrued_interest_on_conversion = true;
        s.coupons.push(w10_coupon(12, 12));
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(day),
                fraction,
                source_id: "amortization".into(),
            });
        let c = resolve(s);
        let reference = price_joint_clause_reference(&c, &m, &grid()).unwrap();
        let game = solve_cb_governance_game(&c, &m, &game_config()).unwrap();
        close(reference.cash_bond_component, cash, 1e-10);
        close(reference.equity_component, shares * 14., 1e-10);
        close(game.holder_cb_value, cash + shares * 14., 1e-10);
    }
}

#[test]
fn amortization_preserves_only_the_remaining_conversion_entitlement() {
    let mut s = spec(4);
    s.maturity_redemption_pct = 100.0;
    s.conversion.window_start = d(12);
    for (day, source) in [(9, "first"), (10, "second")] {
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(day),
                fraction: 0.5,
                source_id: source.into(),
            });
    }
    let c = resolve(s);
    let before = c.clone();
    let m = market(20.0, 0.0, 0.0, 0.0);
    let expected = 50.0 + 25.0 + 2.5 * 20.0;
    close(
        price_joint_clause_reference(&c, &m, &grid())
            .unwrap()
            .total_price,
        expected,
        1e-10,
    );
    close(
        solve_cb_governance_game(&c, &m, &game_config())
            .unwrap()
            .holder_cb_value,
        expected,
        1e-10,
    );
    assert_eq!(c, before);
}

#[test]
fn installments_during_call_notice_reduce_the_pending_redemption_entitlement() {
    let mut s = spec(4);
    s.maturity_redemption_pct = 100.0;
    s.transfer_restrictions.restricted = true;
    for (day, source) in [(9, "first"), (10, "second")] {
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(day),
                fraction: 0.5,
                source_id: source.into(),
            });
    }
    let mut call = call(d(9), None);
    call.start_date = d(9);
    call.price = 80.0;
    call.notice_days = 1;
    s.issuer_calls.push(call);
    let c = resolve(s);
    let m = market(1.0, 0.0, 0.0, 0.0);
    // 50 paid at announcement; 25 at settlement, then 80% of the final 25.
    let expected = 50.0 + 25.0 + 20.0;
    close(
        price_joint_clause_reference(&c, &m, &grid())
            .unwrap()
            .total_price,
        expected,
        1e-10,
    );
    close(
        solve_cb_governance_game(&c, &m, &game_config())
            .unwrap()
            .holder_cb_value,
        expected,
        1e-10,
    );
}

#[test]
fn installments_during_put_notice_pay_once_before_residual_exercise() {
    let mut s = spec(4);
    s.transfer_restrictions.restricted = true;
    s.maturity_redemption_pct = 100.;
    for day in [9, 10] {
        s.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(day),
                fraction: 0.5,
                source_id: format!("payment-{day}"),
            });
    }
    let mut window = put(d(9), None);
    window.start_date = d(9);
    window.notice_days = 1;
    window.price = 120.;
    s.holder_puts.push(window);
    let c = resolve(s);
    let m = market(1., 0., 0., 0.);
    // At exercise, the 120% quote applies only to the 25 left outstanding.
    let expected = 50. + 25. + 1.2 * 25.;
    close(
        price_joint_clause_reference(&c, &m, &grid())
            .unwrap()
            .total_price,
        expected,
        1e-10,
    );
    close(
        solve_cb_governance_game(&c, &m, &game_config())
            .unwrap()
            .holder_cb_value,
        expected,
        1e-10,
    );
}

#[test]
fn previously_redeemed_principal_is_not_restored_at_a_later_valuation() {
    let mut s = spec(4);
    s.maturity_redemption_pct = 100.0;
    s.corporate_actions
        .push(CorporateAction::PartialRedemption {
            effective_date: d(9),
            fraction: 0.5,
            source_id: "settled-installment".into(),
        });
    let c = resolve_contract(
        s.clone().validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        d(10),
        Some(&CbHistoricalState {
            closes: &[],
            corporate_actions: &s.corporate_actions,
            observed_at: Timestamp("2024-01-10T15:00:00+08:00".into()),
            missing_observation_policy: MissingObservationPolicy::Skip,
        }),
    )
    .unwrap();
    assert_eq!(c.state.outstanding_principal, 50.0);
    let mut m = market(20.0, 0.0, 0.0, 0.0);
    m.valuation_date = d(10);
    m.discount_curve.reference_date = d(10);
    m.credit_curve.as_mut().unwrap().reference_date = d(10);
    m.equity_surface.as_mut().unwrap().valuation_date = d(10);
    close(
        price_joint_clause_reference(&c, &m, &grid())
            .unwrap()
            .total_price,
        100.0,
        1e-10,
    );
    close(
        solve_cb_governance_game(&c, &m, &game_config())
            .unwrap()
            .holder_cb_value,
        100.0,
        1e-10,
    );
}

fn endogenous_config() -> EndogenousBpsResetConfig {
    EndogenousBpsResetConfig {
        governance: CbGovernanceGameConfig {
            reset_floor_price: 1.0,
            allow_call_waiver: false,
            ..equity_game()
        },
        audited_bps_per_share: 7.0,
        par_floor: 1.0,
        initial_close_history: vec![8.0; 20],
        annual_retained_earnings_per_share: 0.0,
    }
}

fn endogenous_contract(reset_date: Date) -> ResolvedConvertibleBond {
    let mut s = spec(3);
    s.maturity_redemption_pct = 90.0;
    s.resets.push(reset(reset_date, 8.0, None));
    resolve(s)
}

#[test]
fn endogenous_reset_votes_compare_dilution_with_cash_distress_and_recusal() {
    let c = endogenous_contract(d(8));
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = endogenous_config();
    let r = evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap();
    close(r.initial_statutory_floor, 8.0, 1e-12);
    close(r.no_reset_cb_price, 90.0, 1e-12);
    close(r.equilibrium_cb_price, 100.0, 1e-12);
    close(r.reset_option_value, 10.0, 1e-12);
    close(
        r.existing_shareholder_value_per_share,
        2000.0 / (100.0 + 10.0 * 100.0 / 8.0),
        1e-12,
    );
    assert_eq!(
        r.initial_issuer_action,
        IssuerGovernanceAction::ProposeReset {
            new_conversion_price: 8.0
        }
    );
    assert!(r.egm_reset_approved_at_spot);
    assert_eq!(r.reset_approval_probability, 1.0);
    assert!(r.max_unilateral_deviation_gain <= 1e-12);
    cfg.governance.shareholders.controlling_holds_cb = true;
    // The eligible minority alone is the denominator, not all attending shares.
    assert_eq!(
        evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg)
            .unwrap()
            .reset_approval_probability,
        1.0
    );
    cfg.governance.shareholders.minority_holds_cb_fraction = 1.0;
    let recused = evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap();
    assert_eq!(recused.reset_approval_probability, 0.0);
    close(recused.equilibrium_cb_price, 90.0, 1e-12);
    cfg = endogenous_config();
    cfg.governance.available_redemption_cash = 1000.0;
    cfg.governance.distress_penalty = 0.0;
    let rejected = evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap();
    // Without distress: cash exit leaves 11/share, reset dilution only 8.8889.
    assert_eq!(
        rejected.initial_issuer_action,
        IssuerGovernanceAction::Continue
    );
    assert_eq!(rejected.reset_approval_probability, 0.0);
    close(rejected.existing_shareholder_value_per_share, 11.0, 1e-12);
}

#[test]
fn endogenous_egm_uses_ordered_ma20_not_just_its_current_average() {
    let c = endogenous_contract(d(8));
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = endogenous_config();
    cfg.governance.egm_notice_trading_days = 1;
    cfg.initial_close_history[0] = 12.0;
    cfg.initial_close_history[1] = 4.0;
    let passes = evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap();
    cfg.initial_close_history.swap(0, 1);
    let fails = evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap();
    assert_eq!(
        passes.initial_statutory_floor,
        fails.initial_statutory_floor
    );
    assert!(!passes.egm_reset_approved_at_spot);
    assert_eq!(passes.reset_approval_probability, 1.0);
    assert_eq!(fails.reset_approval_probability, 0.0);
    close(passes.equilibrium_cb_price, 100.0, 1e-12);
    close(fails.equilibrium_cb_price, 90.0, 1e-12);
}

#[test]
fn endogenous_book_floor_evolves_and_is_rechecked_at_delayed_meeting() {
    let c = endogenous_contract(d(8));
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = endogenous_config();
    cfg.governance.egm_notice_trading_days = 1;
    cfg.annual_retained_earnings_per_share = 1.1 * 365.0;
    let r = evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap();
    assert_eq!(r.initial_statutory_floor, 8.0);
    assert_eq!(r.reset_approval_probability, 0.0); // BPS rises to 8.1 at the EGM.
    let future = endogenous_contract(d(9));
    cfg.governance.egm_notice_trading_days = 0;
    cfg.audited_bps_per_share = 8.1;
    cfg.annual_retained_earnings_per_share = -0.2 * 365.0;
    let r = evaluate_endogenous_bps_reset_equilibrium(&future, &m, &cfg).unwrap();
    close(r.initial_statutory_floor, 8.1, 1e-12);
    assert_eq!(r.reset_approval_probability, 1.0); // BPS 7.9, so the price floor binds at 8.
    assert_eq!(r.initial_issuer_action, IssuerGovernanceAction::Continue);
    assert!(!r.egm_reset_approved_at_spot);
    cfg.annual_retained_earnings_per_share = 0.0;
    assert_eq!(
        evaluate_endogenous_bps_reset_equilibrium(&future, &m, &cfg)
            .unwrap()
            .reset_approval_probability,
        0.0
    );
}

#[test]
fn endogenous_statutory_floors_round_up_and_never_understate_par_or_bps() {
    let c = endogenous_contract(d(8));
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = endogenous_config();
    for (bps, par, floor) in [(8.00001, 1.0, 8.0001), (7.0, 9.0, 9.0), (9.0, 1.0, 9.0)] {
        cfg.audited_bps_per_share = bps;
        cfg.par_floor = par;
        let r = evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap();
        close(r.initial_statutory_floor, floor, 1e-12);
        assert_eq!(r.reset_approval_probability, 0.0);
        assert_eq!(r.reset_option_value, 0.0);
    }
    cfg = endogenous_config();
    cfg.governance.reset_conversion_prices = vec![8.00001];
    assert!(evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).is_err());
}

#[test]
fn endogenous_stochastic_equilibrium_matches_the_same_chain_and_is_bounded() {
    let c = endogenous_contract(d(8));
    let m = market(8.0, 0.5, 0.0, 0.0);
    let mut cfg = endogenous_config();
    cfg.governance.egm_notice_trading_days = 1;
    let r = evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap();
    assert!(r.reset_approval_probability > 0.0 && r.reset_approval_probability < 1.0);
    assert!(r.max_unilateral_deviation_gain <= 1e-10);
    let no_reset = solve_cb_governance_game(
        &c,
        &m,
        &CbGovernanceGameConfig {
            allow_discretionary_reset: false,
            ..cfg.governance.clone()
        },
    )
    .unwrap();
    close(r.no_reset_cb_price, no_reset.holder_cb_value, 1e-12);
    assert_eq!(
        r,
        evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).unwrap()
    );
    cfg.governance.reference.max_joint_states = 1;
    assert!(matches!(
        evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg),
        Err(CbError::ResourceLimit(_))
    ));
    cfg = endogenous_config();
    cfg.initial_close_history.pop();
    assert!(evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).is_err());
    cfg = endogenous_config();
    cfg.initial_close_history[19] = 9.0;
    assert!(evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).is_err());
    cfg = endogenous_config();
    cfg.annual_retained_earnings_per_share = f64::NAN;
    assert!(evaluate_endogenous_bps_reset_equilibrium(&c, &m, &cfg).is_err());
    let mut eb = spec(2);
    eb.instrument_class = InstrumentClass::Exchangeable;
    assert!(matches!(
        evaluate_endogenous_bps_reset_equilibrium(&resolve(eb), &m, &endogenous_config()),
        Err(CbError::UnsupportedClause(_))
    ));
}

fn policy_config(grid: CbConstrainedHedgeGridConfig, locate: f64) -> T0T1PolicyConfig {
    let steps = grid.horizon_sessions * grid.periods_per_session;
    let dt = 1.0 / grid.trading_sessions_per_year as f64 / grid.periods_per_session as f64;
    let jump = grid.annual_stock_volatility * dt.sqrt();
    let node_inputs = (0..=steps)
        .map(|step| {
            (0..=step)
                .map(|i| {
                    let spot = grid.initial_stock_price
                        * if jump == 0.0 {
                            (grid.annual_stock_drift * dt * step as f64).exp()
                        } else {
                            (jump * (2 * i as i32 - step as i32) as f64).exp()
                        };
                    T0T1NodeInput {
                        cb_dirty_price: if step == steps {
                            grid.terminal_cb_redemption
                                .max(grid.terminal_conversion_ratio * spot)
                        } else {
                            100.0
                        },
                        cb_delta: 7.0,
                        cb_gamma: 0.4,
                        locate_capacity_shares: locate,
                        ..Default::default()
                    }
                })
                .collect()
        })
        .collect();
    T0T1PolicyConfig {
        grid,
        cb_trade_sizes: vec![0.0],
        node_inputs,
    }
}

fn policy_tape(config: &T0T1PolicyConfig, path: usize) -> (Vec<CbHedgeSessionBar>, f64) {
    let grid = &config.grid;
    let steps = grid.horizon_sessions * grid.periods_per_session;
    let dt = 1.0 / grid.trading_sessions_per_year as f64 / grid.periods_per_session as f64;
    let jump = grid.annual_stock_volatility * dt.sqrt();
    let up = jump.exp();
    let p = if jump == 0.0 {
        1.0
    } else {
        ((grid.annual_stock_drift * dt).exp() - 1.0 / up) / (up - 1.0 / up)
    };
    let mut tape = Vec::new();
    let mut node = 0_i32;
    let mut probability = 1.0;
    for (step, node_inputs) in config.node_inputs.iter().take(steps + 1).enumerate() {
        if step > 0 && jump != 0.0 {
            if path & (1 << (step - 1)) == 0 {
                node -= 1;
                probability *= 1.0 - p;
            } else {
                node += 1;
                probability *= p;
            }
        }
        let index = if jump == 0.0 {
            0
        } else {
            ((node + step as i32) / 2) as usize
        };
        tape.push(CbHedgeSessionBar {
            step,
            session_index: step / grid.periods_per_session,
            stock_price: grid.initial_stock_price
                * if jump == 0.0 {
                    (grid.annual_stock_drift * dt * step as f64).exp()
                } else {
                    (jump * f64::from(node)).exp()
                },
            node: node_inputs[index],
        });
    }
    (tape, probability)
}

fn reconcile_policy(report: &T0T1OptimalReplayReport, initial: f64) {
    close(
        report.delta_hedge_pnl
            + report.gamma_scalping_pnl
            + report.carry_and_fees_pnl
            + report.model_revaluation_residual_pnl
            - report.t1_lockup_cost
            + report.t0_proxy_alpha,
        report.net_pnl,
        1e-11,
    );
    close(report.net_pnl, report.final_wealth[2] - initial, 1e-11);
    close(
        report.t1_lockup_cost,
        report.final_wealth[0] - report.final_wealth[1],
        1e-13,
    );
    close(
        report.t0_proxy_alpha,
        report.final_wealth[2] - report.final_wealth[1],
        1e-13,
    );
}

#[test]
fn policy_zero_proxy_reduces_to_legacy_and_all_key_coordinates_are_preserved() {
    for vol in [0.0, 0.8] {
        let initial = CbHedgeInventoryState {
            cb_units: 1.0,
            sellable_shares: 2.0,
            locked_today_shares: 3.0,
            pending_conversion_shares: 1.0,
            short_borrowed_shares: 1.0,
            same_day_borrowed_shares: 0.0,
            locate_capacity_shares: 4.0,
            cash: -30.0,
        };
        let grid = CbConstrainedHedgeGridConfig {
            horizon_sessions: 2,
            periods_per_session: 2,
            annual_stock_volatility: vol,
            stock_trade_sizes: vec![-2.0, 0.0, 2.0],
            execution: CbHedgeExecutionConfig {
                stock_commission_bps: 2.0,
                annual_borrow_rate: 0.1,
                annual_cash_rate: -0.01,
                ..Default::default()
            },
            ..Default::default()
        };
        let legacy = solve_cb_t0_t1_constrained_hedge(&initial, &grid).unwrap();
        let config = policy_config(grid, 4.0);
        let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
        assert_eq!(
            solved.constrained_expected_squared_error,
            legacy.min_expected_squared_hedging_error
        );
        assert_eq!(
            solved.no_proxy_expected_squared_error,
            solved.constrained_expected_squared_error
        );
        let key = T0T1PolicyStateKey::new(0, 0, &initial).unwrap();
        assert_eq!(
            solved.actions[solved.policy[&key].action_index].stock_shares,
            legacy.optimal_initial_stock_trade
        );
        assert_eq!(
            solved.state_counts,
            [
                solved.t1_relaxed_policy.len(),
                solved.no_proxy_policy.len(),
                solved.policy.len()
            ]
        );
    }
    let base = CbHedgeInventoryState::default();
    let key = T0T1PolicyStateKey::new(0, 0, &base).unwrap();
    for coordinate in 0..7 {
        let mut state = base;
        *[
            &mut state.cb_units,
            &mut state.sellable_shares,
            &mut state.locked_today_shares,
            &mut state.pending_conversion_shares,
            &mut state.short_borrowed_shares,
            &mut state.locate_capacity_shares,
            &mut state.cash,
        ][coordinate] = 1.0;
        let next = T0T1PolicyStateKey::new(0, 0, &state).unwrap();
        assert_ne!(next, key);
        for (i, bits) in next.inventory_bits.iter().enumerate() {
            assert_eq!(
                *bits,
                if i == coordinate {
                    1.0_f64.to_bits()
                } else {
                    0
                }
            );
        }
    }
    assert_eq!(
        key,
        T0T1PolicyStateKey::new(0, 0, &CbHedgeInventoryState { cash: -0.0, ..base }).unwrap()
    );
    assert!(
        T0T1PolicyStateKey::new(
            0,
            0,
            &CbHedgeInventoryState {
                cash: f64::NAN,
                ..base
            }
        )
        .is_err()
    );
}

#[test]
fn policy_exhaustive_replay_matches_all_three_bellman_objectives_and_is_causal() {
    let initial = CbHedgeInventoryState {
        cash: 100.0,
        ..Default::default()
    };
    let mut config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 2,
            periods_per_session: 2,
            annual_stock_volatility: 0.8,
            stock_trade_sizes: vec![-2.0, 0.0, 2.0],
            execution: no_fees(),
            target_cash: 0.0,
            target_cb_units: 1.0,
            ..Default::default()
        },
        0.0,
    );
    config.cb_trade_sizes = vec![-0.5, 0.0, 0.5, 1.0];
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    assert!(solved.constrained_expected_squared_error < 1e-20);
    assert!(solved.no_proxy_expected_squared_error > 0.1);
    let key = T0T1PolicyStateKey::new(0, 0, &initial).unwrap();
    // Buying the proxy at any later observation is equally exact here;
    // the mandated no-turnover tie break waits at the root.
    assert_eq!(
        solved.actions[solved.policy[&key].action_index],
        T0T1HedgeAction::default()
    );
    for (action, value) in solved
        .actions
        .iter()
        .zip(&solved.policy[&key].action_values)
    {
        if action.cb_units < 0.0 {
            assert_eq!(*value, None);
        }
    }
    let mut expected = [0.0; 3];
    let mut root = None;
    for path in 0..16 {
        let (tape, p) = policy_tape(&config, path);
        let report =
            replay_cb_t0_t1_optimal_policy(&solved, &tape, T0T1ReplayMode::OnGridExact).unwrap();
        assert_eq!(report.interpolation_count, 0);
        for (e, r) in expected.iter_mut().zip(report.realized_squared_errors) {
            *e += p * r;
        }
        reconcile_policy(&report, 100.0);
        assert!(
            report
                .final_inventories
                .iter()
                .all(|s| s.cb_units >= 0.0 && s.short_borrowed_shares <= s.locate_capacity_shares)
        );
        let actions: Vec<_> = report.executions[..3].iter().map(|e| e.action).collect();
        if let Some(prior) = &root {
            assert_eq!(&actions, prior);
        } else {
            root = Some(actions);
        }
    }
    for (actual, wanted) in expected.into_iter().zip([
        solved.t1_relaxed_expected_squared_error,
        solved.no_proxy_expected_squared_error,
        solved.constrained_expected_squared_error,
    ]) {
        close(actual, wanted, 256.0 * f64::EPSILON * (1.0 + wanted));
    }
    let mut lookahead = policy_tape(&config, 0).0;
    lookahead[2].node.cb_dirty_price += 0.001;
    assert!(
        replay_cb_t0_t1_optimal_policy(&solved, &lookahead, T0T1ReplayMode::OnGridExact).is_err()
    );
}

fn mna_at(date: Date) -> InstitutionalInstant {
    InstitutionalInstant {
        date,
        phase: 0,
        sequence: 0,
    }
}

fn mna_fixture(
    kind: MnaCbAssetKindV13,
    quantity: u64,
    audit: bool,
    unrelated: bool,
) -> MnaCbConfigV13 {
    let entity = ActorIdV11("entity".into());
    let board = ActorIdV11("board".into());
    let vendor = ActorIdV11("vendor".into());
    let decision = ActorIdV11("decision".into());
    let lender = ActorIdV11("lender".into());
    let gift_owners = ["a", "b", "c"]
        .into_iter()
        .map(|id| (ActorIdV11(id.into()), if id == "a" { 2 } else { 1 }))
        .collect();
    let basis = u128::from(quantity);
    let consideration = MnaCbConsiderationV13 {
        lineage_id: "line".into(),
        target_asset_id: "target".into(),
        vendor_id: "v".into(),
        target_stake: ExactRatio::integer(1),
        agreed_fen: ExactRatio::integer(basis),
        bond_units: if kind == MnaCbAssetKindV13::Bond {
            quantity
        } else {
            0
        },
        bond_issue_credit_fen: ExactRatio::integer(if kind == MnaCbAssetKindV13::Bond {
            1
        } else {
            0
        }),
        principal_per_unit_fen: ExactRatio::integer(100),
        shares: if kind == MnaCbAssetKindV13::Bond {
            0
        } else {
            quantity
        },
        share_issue_credit_fen: ExactRatio::integer(if kind == MnaCbAssetKindV13::Bond {
            0
        } else {
            1
        }),
        cash_fen: 0,
    };
    let mut opening_lots = vec![MnaCbLotV13 {
        lot_id: "eligible".into(),
        lineage_id: Some("line".into()),
        kind,
        quantity,
        registered_owner: vendor.clone(),
        beneficial_owner: vendor.clone(),
        basis_fen: ExactRatio::integer(basis),
        tiers: BTreeSet::from(["tier".into()]),
        registered_at: mna_at(Date::from_ymd(2024, 1, 2).unwrap()),
        pledge_id: None,
        judicially_blocked: false,
    }];
    if kind == MnaCbAssetKindV13::Bond {
        opening_lots.push(MnaCbLotV13 {
            lot_id: "treasury".into(),
            lineage_id: None,
            kind: MnaCbAssetKindV13::TreasuryShare,
            quantity: quantity.max(1),
            registered_owner: entity.clone(),
            beneficial_owner: entity.clone(),
            basis_fen: ExactRatio::integer(0),
            tiers: BTreeSet::new(),
            registered_at: mna_at(Date::from_ymd(2024, 1, 2).unwrap()),
            pledge_id: None,
            judicially_blocked: false,
        });
    }
    if unrelated {
        opening_lots.push(MnaCbLotV13 {
            lot_id: "unrelated".into(),
            lineage_id: None,
            kind: MnaCbAssetKindV13::Bond,
            quantity: 100,
            registered_owner: vendor.clone(),
            beneficial_owner: vendor.clone(),
            basis_fen: ExactRatio::integer(0),
            tiers: BTreeSet::new(),
            registered_at: mna_at(Date::from_ymd(2024, 1, 2).unwrap()),
            pledge_id: None,
            judicially_blocked: true,
        });
    }
    let vendors = vec![MnaCbVendorTermsV13 {
        vendor_id: "v".into(),
        issue_end: mna_at(Date::from_ymd(2024, 1, 1).unwrap()),
        asset_owned_from: Date::from_ymd(2020, 1, 1).unwrap(),
        lock_class: MnaCbLockClassV13::Ordinary,
        maturity: Date::from_ymd(2025, 12, 31).unwrap(),
        commitment_end: Date::from_ymd(2024, 12, 31).unwrap(),
        cumulative_targets: vec![ExactValueV11::new(1, 1).unwrap()],
        total_commitment: ExactRatio::integer(1),
        weights: vec![ExactRatio::integer(1)],
        cap_fen: ExactRatio::integer(basis),
        profit_basis_id: "profit".into(),
        priority: vec![MnaCbAssetKindV13::Share, MnaCbAssetKindV13::Bond],
    }];
    let audits = if audit {
        vec![MnaCbAuditV13 {
            audit_id: "audit".into(),
            vendor_id: "v".into(),
            period: 0,
            period_end: Date::from_ymd(2024, 1, 2).unwrap(),
            effective_at: mna_at(Date::from_ymd(2024, 1, 2).unwrap()),
            cumulative_actual: ExactValueV11::new(0, 1).unwrap(),
            report_id: "report".into(),
            basis_id: "profit".into(),
        }]
    } else {
        vec![]
    };
    MnaCbConfigV13 {
        regime: MnaCbRegimeV13::AssetPurchaseCsrc2023,
        venue: Venue::Sse,
        rule_date: Date::from_ymd(2023, 11, 14).unwrap(),
        registration_at: mna_at(Date::from_ymd(2024, 1, 2).unwrap()),
        calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
        roles: MnaCbRolesV13 {
            acquirer: entity.clone(),
            board,
            vendors: BTreeMap::from([("v".into(), vendor.clone())]),
            lenders: BTreeMap::from([("l".into(), lender.clone())]),
            batch_decision_actor: decision,
            eligible_gift_weights: gift_owners,
            recused: BTreeSet::from([vendor]),
        },
        consideration: vec![consideration],
        vendors,
        audits,
        impairments: vec![],
        tiers: vec![MnaCbUnlockTierV13 {
            vendor_id: "v".into(),
            tier_id: "tier".into(),
            original_fraction: ExactRatio::integer(1),
            statutory_not_before: Date::from_ymd(2025, 1, 2).unwrap(),
            required_audits: if audit { vec!["audit".into()] } else { vec![] },
            required_batches: if audit {
                vec!["v:audit".into()]
            } else {
                vec![]
            },
            conditions: BTreeSet::new(),
            registry_release_at: mna_at(Date::from_ymd(2025, 1, 2).unwrap()),
        }],
        ratchets: vec![],
        pledges: vec![],
        opening_lots,
        opening_cash: [
            entity,
            ActorIdV11("board".into()),
            ActorIdV11("vendor".into()),
            ActorIdV11("decision".into()),
            lender,
            ActorIdV11("a".into()),
            ActorIdV11("b".into()),
            ActorIdV11("c".into()),
        ]
        .into_iter()
        .map(|actor| (actor, 1_000))
        .collect(),
        opening_strike_fen: ExactRatio::integer(100),
        price_tick_fen: ExactRatio::integer(1),
        buyback_total_fen: 0,
        cash_rounding: MnaCbCashRoundingV13::Exact,
        transfers: BTreeMap::new(),
        max_histories: 1000,
        max_actions_per_stage: 8,
        max_depth: 16,
    }
}

fn mna_node(at: InstitutionalInstant, audit: bool) -> MnaCbNodeV13 {
    MnaCbNodeV13 {
        at,
        cash_open: true,
        securities_open: true,
        audit_ids: if audit { vec!["audit".into()] } else { vec![] },
        impairment_ids: vec![],
        conditions: BTreeSet::new(),
        transfer_ids: BTreeSet::new(),
        stages: vec![],
        successors: vec![],
        entity_noncash_value_fen: ExactRatio::integer(0),
    }
}

#[test]
fn w14_r2_f01_convert_and_treasury_window_boundaries() {
    let c = mna_fixture(MnaCbAssetKindV13::Bond, 1, false, false);
    let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    let before = mna_node(mna_at(Date::from_ymd(2024, 6, 30).unwrap()), false);
    let after = mna_node(mna_at(Date::from_ymd(2026, 1, 1).unwrap()), false);
    let inside = mna_node(mna_at(Date::from_ymd(2024, 7, 2).unwrap()), false);
    for n in [&before, &after] {
        assert!(
            advance_mna_cb_compensation_state_v13(
                &c,
                &s,
                n,
                &[(
                    ActorIdV11("vendor".into()),
                    MnaCbActionV13::Convert {
                        lot_id: "eligible".into(),
                        units: 1,
                        new_lot_id: "converted".into(),
                    },
                )]
            )
            .is_err()
        );
        assert!(
            advance_mna_cb_compensation_state_v13(
                &c,
                &s,
                n,
                &[(
                    ActorIdV11("vendor".into()),
                    MnaCbActionV13::ConvertFromTreasury {
                        lot_id: "eligible".into(),
                        units: 1,
                        new_lot_id: "converted-treasury".into(),
                        treasury_lot_id: "treasury".into(),
                    },
                )]
            )
            .is_err()
        );
    }
    assert!(
        advance_mna_cb_compensation_state_v13(
            &c,
            &s,
            &inside,
            &[(
                ActorIdV11("vendor".into()),
                MnaCbActionV13::Convert {
                    lot_id: "eligible".into(),
                    units: 1,
                    new_lot_id: "converted".into(),
                },
            )]
        )
        .is_ok()
    );
    assert!(
        advance_mna_cb_compensation_state_v13(
            &c,
            &s,
            &inside,
            &[(
                ActorIdV11("vendor".into()),
                MnaCbActionV13::ConvertFromTreasury {
                    lot_id: "eligible".into(),
                    units: 1,
                    new_lot_id: "converted-treasury".into(),
                    treasury_lot_id: "treasury".into(),
                },
            )]
        )
        .is_ok()
    );
    let mut ordinary = spec(1);
    ordinary.conversion.window_end = ordinary.maturity_date.add_months(1, false);
    assert!(ordinary.validate().is_err());
}
#[test]
fn w14_r2_f02_unrelated_vendor_lot_does_not_block_tender() {
    let c = mna_fixture(MnaCbAssetKindV13::Share, 1, true, true);
    let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    let t = advance_mna_cb_compensation_state_v13(
        &c,
        &s,
        &mna_node(mna_at(Date::from_ymd(2024, 1, 2).unwrap()), true),
        &[(
            ActorIdV11("vendor".into()),
            MnaCbActionV13::TenderLots {
                batch_id: "v:audit".into(),
                lots: vec![("eligible".into(), 1)],
            },
        )],
    )
    .unwrap();
    assert_eq!(t.state.batches["v:audit"].reserved["eligible"], 1);
    assert!(
        advance_mna_cb_compensation_state_v13(
            &c,
            &s,
            &mna_node(mna_at(Date::from_ymd(2024, 1, 2).unwrap()), true),
            &[(
                ActorIdV11("vendor".into()),
                MnaCbActionV13::TenderLots {
                    batch_id: "v:audit".into(),
                    lots: vec![("eligible".into(), 2)],
                },
            )],
        )
        .is_err()
    );
}
#[test]
fn w14_r2_f07_mna_gift_quota_remainder() {
    let c = mna_fixture(MnaCbAssetKindV13::Share, 4, true, false);
    let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    let t = advance_mna_cb_compensation_state_v13(
        &c,
        &s,
        &mna_node(mna_at(Date::from_ymd(2024, 1, 2).unwrap()), true),
        &[
            (
                ActorIdV11("vendor".into()),
                MnaCbActionV13::TenderLots {
                    batch_id: "v:audit".into(),
                    lots: vec![("eligible".into(), 2)],
                },
            ),
            (
                ActorIdV11("decision".into()),
                MnaCbActionV13::Vote {
                    batch_id: "v:audit".into(),
                    approve: false,
                },
            ),
            (
                ActorIdV11("decision".into()),
                MnaCbActionV13::ExecuteBatch {
                    batch_id: "v:audit".into(),
                    mode: MnaCbCompensationModeV13::GratisEligibleShareTransfer,
                },
            ),
        ],
    )
    .unwrap();
    let qty = |owner: &str| {
        t.state
            .lots
            .iter()
            .find(|lot| lot.lot_id == format!("gift:v:audit:eligible:{owner}"))
            .map_or(0, |lot| lot.quantity)
    };
    assert_eq!((qty("a"), qty("b"), qty("c")), (1, 1, 0));
}
#[test]
fn w14_r2_f11_two_loan_compulsory_buyin_restricted_proceeds() {
    let mut c = w10_cb_config();
    c.initial.holders[0].cash.free_cash_fen = 100;
    c.initial.holders[0].cash.restricted_short_proceeds_fen = 540;
    c.initial.holders[0].loans = vec![
        CbStockLoanV10 {
            lot_id: "due".into(),
            lender_source: CbLenderSource::BrokerInventory,
            shares_due: ExactRatio::integer(1),
            open_date: d(6),
            earliest_return_date: d(7),
            maturity_date: d(20),
            recall_deadline: Some(d(8)),
            annual_fee_bps: 0,
            restricted_proceeds_fen: 40,
            margin_collateral_fen: 0,
        },
        CbStockLoanV10 {
            lot_id: "not-due".into(),
            lender_source: CbLenderSource::BrokerInventory,
            shares_due: ExactRatio::integer(1),
            open_date: d(6),
            earliest_return_date: d(7),
            maturity_date: d(20),
            recall_deadline: None,
            annual_fee_bps: 0,
            restricted_proceeds_fen: 500,
            margin_collateral_fen: 0,
        },
    ];
    let mut n = w10_cb_node(8);
    n.execution.stock_bid_fen = 40;
    n.execution.stock_ask_fen = 40;
    let contract = resolve(spec(1));
    let t = advance_cb_multi_block_lending_state(&contract, &c, &c.initial, &n, &[]).unwrap();
    assert_eq!(t.state.holders[0].cash.restricted_short_proceeds_fen, 500);
    assert_eq!(t.state.holders[0].loans.len(), 1);
    assert_eq!(t.state.holders[0].loans[0].lot_id, "not-due");
    assert_eq!(t.state.holders[0].loans[0].restricted_proceeds_fen, 500);
}

#[test]
fn policy_t1_relaxation_does_not_relax_locates_and_releases_only_at_sessions() {
    let initial = CbHedgeInventoryState {
        locked_today_shares: 10.0,
        ..Default::default()
    };
    let config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 1,
            periods_per_session: 2,
            annual_stock_volatility: 0.0,
            annual_stock_drift: 0.9_f64.ln() * 504.0,
            stock_trade_sizes: vec![-10.0, 0.0, 10.0],
            execution: no_fees(),
            ..Default::default()
        },
        0.0,
    );
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    let report = replay_cb_t0_t1_optimal_policy(
        &solved,
        &policy_tape(&config, 0).0,
        T0T1ReplayMode::OnGridExact,
    )
    .unwrap();
    close(report.final_wealth[0], 100.0, 1e-12);
    close(report.final_wealth[1], 81.0, 1e-12);
    assert_eq!(report.final_inventories[1].locked_today_shares, 0.0);
    assert_eq!(report.final_inventories[1].sellable_shares, 10.0);
    assert!(
        report
            .final_inventories
            .iter()
            .all(|s| s.short_borrowed_shares == 0.0)
    );
    close(report.t1_lockup_cost, 19.0, 1e-12);
    reconcile_policy(&report, 100.0);
}

#[test]
fn policy_recalls_distributions_and_fees_are_shared_with_self_financing_replay() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        short_borrowed_shares: 5.0,
        locate_capacity_shares: 10.0,
        cash: 50.0,
        ..Default::default()
    };
    let mut config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 1,
            periods_per_session: 2,
            annual_stock_volatility: 0.6,
            stock_trade_sizes: vec![0.0],
            execution: CbHedgeExecutionConfig {
                stock_commission_bps: 3.0,
                annual_cash_rate: 0.04,
                annual_borrow_rate: 0.1,
                ..Default::default()
            },
            ..Default::default()
        },
        10.0,
    );
    config.node_inputs[0][0].borrow_recall_shares = 2.0;
    config.node_inputs[0][0].limit_up_locked = true;
    config.node_inputs[0][0].stock_dividend_per_share = 0.1;
    config.node_inputs[0][0].cb_coupon_per_unit = 1.0;
    for node in &mut config.node_inputs[1] {
        node.locate_capacity_shares = 20.0;
        node.cb_coupon_per_unit = 0.3;
    }
    for node in &mut config.node_inputs[2] {
        node.locate_capacity_shares = 1.0;
    }
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    let mut expected = 0.0;
    for path in 0..4 {
        let (tape, p) = policy_tape(&config, path);
        let report =
            replay_cb_t0_t1_optimal_policy(&solved, &tape, T0T1ReplayMode::OnGridExact).unwrap();
        reconcile_policy(&report, 100.0);
        for e in &report.executions[..3] {
            assert_eq!(e.blocked_recall_shares, 2.0);
            assert_eq!(e.blocked_fill_count, 1);
        }
        for e in &report.executions[3..6] {
            assert_eq!(e.recall_covered_shares, 2.0);
        }
        assert!(
            report
                .final_inventories
                .iter()
                .all(|s| s.short_borrowed_shares == 1.0)
        );
        expected += p * report.realized_squared_errors[2];
        assert_ne!(report.model_revaluation_residual_pnl, 0.0);
    }
    close(
        expected,
        solved.constrained_expected_squared_error,
        256.0 * f64::EPSILON * (1.0 + expected),
    );
}

#[test]
fn off_grid_replay_minimizes_interpolated_action_values_and_rejects_missing_stencils() {
    let initial = CbHedgeInventoryState::default();
    let mut config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 1,
            periods_per_session: 2,
            annual_stock_volatility: 0.02 * 504.0_f64.sqrt(),
            annual_stock_drift: 0.019 * 504.0,
            target_cash: 0.1064,
            stock_trade_sizes: vec![0.0, 1.0],
            execution: no_fees(),
            ..Default::default()
        },
        0.0,
    );
    config.node_inputs[0][0].limit_up_locked = true;
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    let (low, _) = policy_tape(&config, 0);
    let (high, _) = policy_tape(&config, 1);
    let mut tape = low.clone();
    tape[1].stock_price = 0.4 * low[1].stock_price + 0.6 * high[1].stock_price;
    tape[2].stock_price = config.grid.initial_stock_price;
    tape[2].node = config.node_inputs[2][1];
    let lower = &solved.policy[&T0T1PolicyStateKey::new(1, -1, &initial).unwrap()];
    let upper = &solved.policy[&T0T1PolicyStateKey::new(1, 1, &initial).unwrap()];
    assert_ne!(lower.action_index, upper.action_index);
    let expected_action = (0..solved.actions.len())
        .min_by(|&a, &b| {
            let value = |i: usize| {
                0.4 * lower.action_values[i].unwrap() + 0.6 * upper.action_values[i].unwrap()
            };
            value(a).total_cmp(&value(b))
        })
        .unwrap();
    let report =
        replay_cb_t0_t1_optimal_policy(&solved, &tape, T0T1ReplayMode::InterpolatedContinuation)
            .unwrap();
    assert_eq!(report.interpolation_count, 3);
    assert_eq!(report.executions[5].action, solved.actions[expected_action]);
    reconcile_policy(&report, 0.0);
    assert!(replay_cb_t0_t1_optimal_policy(&solved, &tape, T0T1ReplayMode::OnGridExact).is_err());
    let mut missing = solved.clone();
    missing.initial.cash = 0.1;
    assert!(matches!(
        replay_cb_t0_t1_optimal_policy(&missing, &tape, T0T1ReplayMode::InterpolatedContinuation),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    tape[1].node.cb_dirty_price += 0.001;
    assert!(
        replay_cb_t0_t1_optimal_policy(&solved, &tape, T0T1ReplayMode::InterpolatedContinuation)
            .is_err()
    );
}

#[test]
fn policy_validation_and_work_limits_fail_instead_of_truncating() {
    let initial = CbHedgeInventoryState::default();
    let config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 1,
            execution: no_fees(),
            ..Default::default()
        },
        0.0,
    );
    for change in 0..8 {
        let mut bad = config.clone();
        match change {
            0 => {
                bad.node_inputs[1].pop();
            }
            1 => bad.node_inputs[0][0].cb_dirty_price = 100.0001,
            2 => bad.node_inputs[2][0].cb_dirty_price += 1.0,
            3 => bad.node_inputs[1][0].cb_gamma = f64::NAN,
            4 => bad.cb_trade_sizes = vec![1.0],
            5 => bad.cb_trade_sizes = vec![0.0, 0.0],
            6 => bad.grid.max_states = 1,
            _ => bad.grid.periods_per_session = 65,
        }
        assert!(solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &bad).is_err());
    }
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    let mut tape = policy_tape(&config, 0).0;
    tape[1].session_index = 1;
    assert!(replay_cb_t0_t1_optimal_policy(&solved, &tape, T0T1ReplayMode::OnGridExact).is_err());
}

#[test]
fn governance_borrow_integrates_narrow_pillars_between_exchange_closes() {
    let mut s = spec(1);
    s.conversion.window_start = s.maturity_date;
    let c = resolve(s);
    let mut m = market(30.0, 0.0, 0.0, 0.0);
    let dt = 1.0 / 365.0;
    m.borrow_curve = Some(CurveSnapshot {
        times: vec![0.0, 0.1 * dt, 0.2 * dt, dt],
        values: vec![0.0, 0.8, 0.0, 0.0],
        extrapolation: CurveExtrapolation::FlatForward,
    });
    let q = m.average_borrow_rate(0.0, dt);
    let result = price_joint_clause_reference(&c, &m, &grid()).unwrap();
    close(result.total_price, 300.0 * (-q * dt).exp(), 1e-10);
    m.borrow_curve.as_mut().unwrap().times[3] = 0.3 * dt;
    m.borrow_curve.as_mut().unwrap().extrapolation = CurveExtrapolation::Reject;
    assert!(price_joint_clause_reference(&c, &m, &grid()).is_err());
}

fn tail_config() -> ForcedRedemptionTailConfig {
    ForcedRedemptionTailConfig {
        as_of: d(8),
        last_trading_session: d(8),
        last_conversion_session: d(10),
        share_listing_session: d(9),
        redemption_payment_session: d(11),
        cb_units: 1.0,
        cb_dirty_bid: 100.0,
        stock_bid: 11.0,
        sellable_shares: 10.0,
        borrowed_shares: 0.0,
        locate_capacity_shares: 0.0,
        expected_unwind_stock_price: 10.0,
        stressed_unwind_stock_price: 8.0,
        borrow_recall_shares: 0.0,
        stock_limit_down_locked: false,
        execution: no_fees(),
        notice: RedemptionNoticeWindowConfig {
            notice_trade_sessions: 0,
            notice_conversion_sessions: 2,
            payment_settlement_sessions: 1,
            redemption_cash_override: Some(100.0),
            t1_delivery_lag_sessions: 1,
            ..Default::default()
        },
    }
}

fn tail_action(
    report: &ForcedRedemptionTailReport,
    action: ForcedRedemptionTailAction,
) -> &ForcedRedemptionTailActionValue {
    report.actions.iter().find(|r| r.action == action).unwrap()
}

#[test]
fn tail_substitution_locates_recall_stress_and_residual_cash_are_not_free_stock() {
    let c = resolve(spec(10));
    let m = market(11.0, 0.0, 0.0, 0.0);
    let mut cfg = tail_config();
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    assert_eq!(r.integer_share_entitlement, 10);
    assert_eq!(r.residual_cash_entitlement, 0.0);
    assert_eq!(
        r.best_feasible_action,
        Some(ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate)
    );
    let hedge = tail_action(
        &r,
        ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
    );
    close(hedge.expected_net_pv.unwrap(), 10.0, 1e-12);
    close(hedge.stressed_pnl.unwrap(), 10.0, 1e-12);
    close(
        tail_action(&r, ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind)
            .stressed_pnl
            .unwrap(),
        -20.0,
        1e-12,
    );
    // The existing ten shares must be replaced by ten of the delivered shares;
    // there is no second 110 cash sale of that same entitlement.
    assert_eq!(hedge.actually_hedged_shares, 10.0);
    assert_eq!(hedge.residual_unhedged_shares, 0.0);
    cfg.sellable_shares = 5.0;
    cfg.borrowed_shares = 1.0;
    cfg.locate_capacity_shares = 3.0;
    cfg.borrow_recall_shares = 2.0;
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    let hedge = tail_action(
        &r,
        ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
    );
    assert_eq!(hedge.actually_hedged_shares, 7.0);
    assert_eq!(hedge.residual_unhedged_shares, 3.0);
    assert_eq!(hedge.stressed_unhedged_shares, 5.0);
    close(hedge.expected_net_pv.unwrap(), 7.0, 1e-12);
    close(hedge.stressed_pnl.unwrap(), -5.0, 1e-12);
    let mut s = spec(10);
    s.face_per_unit = 50.0;
    s.conversion.initial_price = 6.0;
    s.conversion.initial_ratio = 50.0 / 6.0;
    cfg.sellable_shares = 8.0;
    cfg.borrowed_shares = 0.0;
    cfg.locate_capacity_shares = 0.0;
    cfg.cb_dirty_bid = 50.0;
    cfg.notice.redemption_cash_override = Some(50.0);
    let r = evaluate_cb_forced_redemption_tail_unwind(&resolve(s), &m, &cfg).unwrap();
    assert_eq!(r.integer_share_entitlement, 8);
    close(r.residual_cash_entitlement, 2.0, 1e-12);
    assert_eq!(r.residual_cash_payment_date, d(11));
    close(
        tail_action(
            &r,
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
        )
        .expected_net_pv
        .unwrap(),
        40.0,
        1e-12,
    );
}

#[test]
fn tail_exchange_dates_limits_minimum_units_and_unsupported_terms_are_explicit() {
    let c = resolve(spec(10));
    let m = market(11.0, 0.0, 0.0, 0.0);
    let mut cfg = tail_config();
    cfg.stock_limit_down_locked = true;
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    let hedge = tail_action(
        &r,
        ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
    );
    assert!(!hedge.feasible);
    assert!(
        hedge.expected_net_pv.is_none() && hedge.stressed_pnl.is_none() && hedge.reason.is_some()
    );
    let unhedged = tail_action(&r, ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind);
    assert!(unhedged.feasible && unhedged.stressed_unwind_blocked);
    let mut small = c.clone();
    small.spec.spec.conversion_settlement.minimum_units = 2.0;
    let r = evaluate_cb_forced_redemption_tail_unwind(&small, &m, &cfg).unwrap();
    assert!(!tail_action(&r, ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind).feasible);
    close(r.notice.irrevocable_notice_price, 100.0, 1e-12);
    for change in 0..4 {
        let mut bad = tail_config();
        match change {
            0 => bad.share_listing_session = d(8),
            1 => bad.redemption_payment_session = d(13),
            2 => bad.notice.notice_conversion_sessions = 1,
            _ => bad.cb_dirty_bid = 100.0001,
        }
        assert!(evaluate_cb_forced_redemption_tail_unwind(&c, &m, &bad).is_err());
    }
    let mut independent = c.clone();
    independent.state.conversion_ratio = 12.0;
    assert!(matches!(
        evaluate_cb_forced_redemption_tail_unwind(&independent, &m, &cfg),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    let mut fractional = c.clone();
    fractional.state.conversion_price = 6.0;
    fractional.state.conversion_ratio = 100.0 / 6.0;
    fractional.spec.spec.conversion.fractional_cash_in_lieu = false;
    assert!(evaluate_cb_forced_redemption_tail_unwind(&fractional, &m, &cfg).is_err());
    let mut amortized = c.clone();
    amortized.state.outstanding_principal = 50.0;
    amortized.state.conversion_ratio = 5.0;
    let r = evaluate_cb_forced_redemption_tail_unwind(&amortized, &m, &cfg).unwrap();
    assert_eq!(r.integer_share_entitlement, 5);
}

#[test]
fn tail_after_trading_stop_keeps_conversion_until_its_separate_cutoff() {
    for day in [9_u8, 11] {
        let as_of = d(day);
        let c = resolve_contract(
            spec(10).validate().unwrap(),
            &ChinaExchangeCalendar::sse_2024().unwrap(),
            as_of,
            None,
        )
        .unwrap();
        let mut m = market(11.0, 0.0, 0.0, 0.0);
        m.valuation_date = as_of;
        m.discount_curve.reference_date = as_of;
        m.credit_curve.as_mut().unwrap().reference_date = as_of;
        m.equity_surface.as_mut().unwrap().valuation_date = as_of;
        let mut cfg = tail_config();
        cfg.as_of = as_of;
        cfg.share_listing_session = d(day + 1);
        cfg.redemption_payment_session = d(12);
        cfg.notice.notice_conversion_sessions = usize::from(day == 9);
        cfg.notice.payment_settlement_sessions = if day == 9 { 2 } else { 1 };
        let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
        assert!(!tail_action(&r, ForcedRedemptionTailAction::SellCbBeforeTradingStop).feasible);
        assert_eq!(
            tail_action(
                &r,
                ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
            )
            .feasible,
            day == 9
        );
        assert!(tail_action(&r, ForcedRedemptionTailAction::AcceptForcedRedemptionCash).feasible);
        if day == 11 {
            assert_eq!(
                r.best_feasible_action,
                Some(ForcedRedemptionTailAction::AcceptForcedRedemptionCash)
            );
        }
    }
}

#[test]
fn tail_fees_credit_accrual_and_funding_have_cash_ledger_oracles() {
    let mut s = spec(10);
    s.conversion.accrued_interest = true;
    s.coupons.push(CouponPeriod {
        start_date: d(3),
        end_date: d(18),
        payment_date: d(18),
        kind: CouponKind::Fixed { rate: 0.365 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve(s);
    let m = market(11.0, 0.0, 0.03, 0.2);
    let mut cfg = tail_config();
    cfg.sellable_shares = 5.0;
    cfg.locate_capacity_shares = 5.0;
    cfg.execution = CbHedgeExecutionConfig {
        stock_commission_bps: 2.0,
        stock_stamp_duty_sell_bps: 5.0,
        cb_commission_bps: 1.0,
        annual_borrow_rate: 0.1,
        annual_cash_rate: 0.04,
    };
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    let h = 3.0 / 365.0;
    let t = 1.0 / 365.0;
    let pv = |cash: f64, time: f64| cash * (0.04 * (h - time)).exp() * (-0.03 * h).exp();
    let survival = (-0.2_f64 * t).exp();
    let default_cash = 0.4 * 10.0 * 10.0 - 10.0 * 10.0 * 1.0002;
    let expected = pv(110.0 * (1.0 - 0.0007) + 0.5, 0.0)
        + pv((1.0 - survival) * default_cash - 5.0 * 11.0 * 0.1 * t, t)
        - pv(100.0, 0.0);
    close(
        tail_action(
            &r,
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
        )
        .expected_net_pv
        .unwrap(),
        expected,
        1e-11,
    );
    close(
        tail_action(&r, ForcedRedemptionTailAction::SellCbBeforeTradingStop)
            .expected_net_pv
            .unwrap(),
        pv(-0.01, 0.0),
        1e-11,
    );
}

#[test]
fn policy_a_relaxes_only_t1_while_legacy_relaxes_both_constraints() {
    let initial = CbHedgeInventoryState {
        locked_today_shares: 10.0,
        ..Default::default()
    };
    let config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 1,
            periods_per_session: 2,
            annual_stock_volatility: 0.0,
            annual_stock_drift: 0.9_f64.ln() * 504.0,
            target_cash: 119.0,
            stock_trade_sizes: vec![-20.0, -10.0, 0.0],
            execution: no_fees(),
            ..Default::default()
        },
        0.0,
    );
    let old = solve_cb_t0_t1_constrained_hedge(&initial, &config.grid).unwrap();
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    assert!(old.unconstrained_hedging_error < 1e-20);
    assert!(solved.t1_relaxed_expected_squared_error > 300.0);
    let key = T0T1PolicyStateKey::new(0, 0, &initial).unwrap();
    let short = solved
        .actions
        .iter()
        .position(|a| a.stock_shares == -20.0)
        .unwrap();
    assert_eq!(solved.t1_relaxed_policy[&key].action_values[short], None);
}

#[test]
fn malformed_exported_policy_returns_errors_without_indexing_invalid_nodes() {
    let initial = CbHedgeInventoryState::default();
    let config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 1,
            stock_trade_sizes: vec![0.0],
            ..Default::default()
        },
        0.0,
    );
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    let tape = policy_tape(&config, 0).0;
    for change in 0..4 {
        let mut bad = solved.clone();
        let key = T0T1PolicyStateKey::new(0, 0, &initial).unwrap();
        match change {
            0 => {
                let value = bad.policy.remove(&key).unwrap();
                bad.policy.insert(
                    T0T1PolicyStateKey {
                        spot_node: -2,
                        ..key
                    },
                    value,
                );
            }
            1 => bad.policy.get_mut(&key).unwrap().action_index = bad.actions.len(),
            2 => bad.actions[0].cb_units = 1.0,
            _ => bad.policy.get_mut(&key).unwrap().action_index = 1,
        }
        assert!(replay_cb_t0_t1_optimal_policy(&bad, &tape, T0T1ReplayMode::OnGridExact).is_err());
    }
}

#[test]
fn tail_root_reset_weekend_listing_and_cash_funding_use_actual_session_dates() {
    let mut s = spec(10);
    s.resets.push(reset(d(12), 6.0, None));
    let date = d(12); // Friday: next exchange session is Monday, not Saturday.
    let c = resolve_contract(
        s.validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        date,
        None,
    )
    .unwrap();
    let mut m = market(11.0, 0.0, 0.03, 0.0);
    m.valuation_date = date;
    m.discount_curve.reference_date = date;
    m.credit_curve.as_mut().unwrap().reference_date = date;
    m.equity_surface.as_mut().unwrap().valuation_date = date;
    let mut cfg = tail_config();
    cfg.as_of = date;
    cfg.last_trading_session = date;
    cfg.last_conversion_session = d(15);
    cfg.share_listing_session = d(15);
    cfg.redemption_payment_session = d(16);
    cfg.notice.notice_conversion_sessions = 1;
    cfg.execution.annual_cash_rate = 0.07;
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    assert_eq!(r.integer_share_entitlement, 16);
    close(r.residual_cash_entitlement, 4.0, 1e-12);
    let mut replayed = c.clone();
    replayed.state.conversion_price = 6.0;
    replayed.state.conversion_ratio = 100.0 / 6.0;
    let from_history = evaluate_cb_forced_redemption_tail_unwind(&replayed, &m, &cfg).unwrap();
    assert_eq!(r, from_history);
    let horizon = 4.0 / 365.0;
    close(
        tail_action(&r, ForcedRedemptionTailAction::AcceptForcedRedemptionCash)
            .expected_net_pv
            .unwrap(),
        (100.0 - 100.0 * (0.07_f64 * horizon).exp()) * (-0.03_f64 * horizon).exp(),
        1e-11,
    );
    cfg.share_listing_session = d(13);
    assert!(evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).is_err());
}

#[test]
fn tail_entitlement_floors_large_lots_and_supply_impact_only_hits_unwound_shares() {
    let c = resolve(spec(10));
    let m = market(11.0, 0.0, 0.0, 0.0);
    let mut cfg = tail_config();
    cfg.cb_units = 1e12 + 0.06;
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    assert_eq!(
        r.integer_share_entitlement,
        (cfg.cb_units * 100.0 / 10.0).floor() as u64
    );
    assert!(r.residual_cash_entitlement > 0.0 && r.residual_cash_entitlement < 10.0);
    cfg = tail_config();
    cfg.notice.conversion_supply_impact_bps = 100.0;
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    close(
        tail_action(&r, ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind)
            .expected_net_pv
            .unwrap(),
        -1.0,
        1e-12,
    );
    close(
        tail_action(
            &r,
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
        )
        .expected_net_pv
        .unwrap(),
        10.0,
        1e-12,
    );
}

#[test]
fn tail_minimum_conversion_lot_and_zero_stock_do_not_erase_senior_put_rights() {
    let mut s = spec(10);
    s.conversion.minimum_units = 2.0;
    s.holder_puts.push(put(d(12), None));
    let mut c = resolve(s);
    let mut priority = c.event_book.conflict_policy.clone();
    priority.priority.swap(1, 2); // Contractually senior put over the announced call.
    c.event_book = ResolvedEventBook::new(c.event_book.events.clone(), priority).unwrap();
    let mut cfg = tail_config();
    cfg.stressed_unwind_stock_price = 0.0;
    let r =
        evaluate_cb_forced_redemption_tail_unwind(&c, &market(30.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    close(r.notice.irrevocable_notice_price, 110.0, 1e-12);
    let hold = tail_action(&r, ForcedRedemptionTailAction::HoldInNoticeWindow);
    close(hold.expected_net_pv.unwrap(), 10.0, 1e-12);
    close(hold.stressed_pnl.unwrap(), 10.0, 1e-12);
    close(
        tail_action(&r, ForcedRedemptionTailAction::AcceptForcedRedemptionCash)
            .expected_net_pv
            .unwrap(),
        0.0,
        1e-12,
    );
}

fn w7_institutional_config(
    _c: &ResolvedConvertibleBond,
    closes: &[f64],
) -> CbInstitutionalGameConfig {
    let policy = CbResetHistoryPolicy {
        call: CounterRestart::PreserveContemporaneousComparisons,
        reset: CounterRestart::NextEligibleClose,
        put: CounterRestart::AtEffectiveClose,
    };
    let averages = (1..=20)
        .map(|i| TradingAverageObservation {
            date: d(8).add_days(i - 21),
            close: 8.0,
            turnover_minor_units: 400,
            volume_shares: 1,
        })
        .collect();
    let nodes = closes
        .iter()
        .enumerate()
        .map(|(i, spot)| CbInstitutionalMarketNode {
            observation: TradingAverageObservation {
                date: d(8 + i as u8),
                close: *spot,
                turnover_minor_units: 400,
                volume_shares: 1,
            },
            audited_bps_update: None,
            asset_gross_return: 1.0,
            stock_trading_open: true,
            conversion_service_open: true,
            successors: if i + 1 < closes.len() {
                vec![(i + 1, 1.0)]
            } else {
                vec![]
            },
            interval_default_probability: 0.0,
        })
        .collect();
    CbInstitutionalGameConfig {
        initial_state: CbInstitutionalState {
            market_node: 0,
            strike_ticks: 100000,
            principal_per_unit: 100.0,
            issue_cb_units: 1.0,
            existing_shares: 1_000_000.0,
            economic_book_equity: 1_000_000.0,
            audited_bps: Some(1.0),
            firm_assets: 1_000_000.0,
            histories: Default::default(),
            averages,
            call_decision_due: false,
            reset_decision_due: false,
            noncall_through: None,
            nonreset_through: None,
            pending_vote: None,
            interest_year: 0,
            annual_put: AnnualPutState::NotTriggered,
            pending: vec![],
        },
        market_nodes: nodes,
        issuance_regime: CbIssuanceRegime::Public,
        conversion_eligible_from: d(8),
        delivered_shares_transferable_from: d(8),
        history_policy: policy,
        adjustment_history_policy: policy,
        average_normalizations: vec![],
        shareholders: ShareholderVoteStructure::default(),
        objective: IssuerGovernanceObjective::MaximizeExistingShareholderValue,
        candidate_reset_ticks: vec![],
        board_to_meeting_dates: vec![],
        lawful_decline_call_end_dates: vec![],
        lawful_decline_reset_end_dates: vec![],
        call_notice_dates: vec![],
        put_declaration_windows: vec![],
        par_floor: Some(1.0),
        max_joint_states: 10_000,
    }
}

#[test]
fn w7_f01_turnover_floor_has_exact_rational_and_publication_cutoff_oracles() {
    let c = resolve(spec(2));
    let config = w7_institutional_config(&c, &[8.0, 8.0, 8.0]);
    let mut tape = config.initial_state.averages;
    assert_eq!(
        cb_institutional_floor_ticks(&tape, d(8), Some(1.0), Some(1.0), 0.0, 2).unwrap(),
        400
    );
    for o in &mut tape {
        o.turnover_minor_units *= 3;
        o.volume_shares *= 3;
    }
    assert_eq!(
        cb_institutional_floor_ticks(&tape, d(8), None, None, 0.0, 2).unwrap(),
        400
    );
    tape[19].turnover_minor_units = 3600;
    assert_eq!(
        cb_institutional_floor_ticks(&tape, d(8), None, None, 0.0, 2).unwrap(),
        1200
    );
    tape.push(TradingAverageObservation {
        date: d(10),
        close: 8.0,
        turnover_minor_units: 99999,
        volume_shares: 1,
    });
    assert_eq!(
        cb_institutional_floor_ticks(&tape, d(8), None, None, 0.0, 2).unwrap(),
        1200
    );
    assert!(cb_institutional_floor_ticks(&tape[..19], d(8), None, None, 0.0, 2).is_err());
    tape[0].volume_shares = 0;
    assert!(cb_institutional_floor_ticks(&tape, d(8), None, None, 0.0, 2).is_err());
}

#[test]
fn w7_turnover_ceiling_uses_fen_without_oversized_intermediate_products() {
    let c = resolve(spec(2));
    let mut cfg = w7_institutional_config(&c, &[8.; 3]);
    let tape = &mut cfg.initial_state.averages;
    for o in tape.iter_mut() {
        o.turnover_minor_units = 10u128.pow(36);
        o.volume_shares = 10u64.pow(19);
    }
    for (decimals, ticks) in [(2, 10u64.pow(17)), (4, 10u64.pow(19))] {
        assert_eq!(
            cb_institutional_floor_ticks(tape, d(8), None, None, 0., decimals).unwrap(),
            ticks
        );
        tape[0].turnover_minor_units += 1;
        assert_eq!(
            cb_institutional_floor_ticks(tape, d(8), None, None, 0., decimals).unwrap(),
            ticks + 1
        );
        tape[0].turnover_minor_units -= 1;
    }
    assert!(cb_institutional_floor_ticks(tape, d(8), None, None, 0., 5).is_err());
}
#[test]
fn w7_prospectus_fraction_ceilings_keep_the_quoted_tick_and_adjacent_ratios() {
    let m = market(8., 0., 0., 0.);
    for (ratio, ticks, approval, price) in [
        (0.506f64.next_down(), 50_600, 1., 155.86),
        (0.506, 50_600, 1., 155.86),
        (0.506f64.next_up(), 50_601, 0., 106.),
    ] {
        let mut s = spec(2);
        s.conversion.window_start = d(10);
        let mut rule = reset(d(8), 5., None);
        rule.floor_ratio = Some(ratio);
        s.resets.push(rule);
        let c = resolve(s);
        let mut cfg = w7_institutional_config(&c, &[8.; 3]);
        cfg.candidate_reset_ticks = vec![50_600];
        cfg.board_to_meeting_dates = vec![(d(8), d(9))];
        let report = solve_cb_institutional_governance_game(&c, &m, &cfg).unwrap();
        assert_eq!(report.initial_legal_floor_ticks, Some(ticks));
        assert_eq!(report.reset_approval_probability, approval);
        // 19 shares plus the 3.86 principal remainder at 5.06.
        close(report.holder_price_per_unit, price, 1e-12);
        cfg.average_normalizations
            .push(CbTradingAverageNormalization {
                effective_date: d(8),
                numerator: u128::MAX,
                denominator: u128::MAX,
            });
        assert_eq!(
            solve_cb_institutional_governance_game(&c, &m, &cfg).unwrap(),
            report
        );
        cfg.average_normalizations[0].denominator = 3;
        cfg.average_normalizations[0].numerator = 1;
        assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
    }
}

#[test]
fn w7_k3a_fixed_proposal_is_rechecked_at_egm_with_recusal_and_regime() {
    let mut s = spec(2);
    s.conversion.window_start = d(10);
    s.resets.push(reset(d(8), 5.0, None));
    let c = resolve(s);
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut config = w7_institutional_config(&c, &[8.0, 8.0, 8.0]);
    config.candidate_reset_ticks = vec![50000];
    config.board_to_meeting_dates = vec![(d(8), d(9))];
    let r = solve_cb_institutional_governance_game(&c, &m, &config).unwrap();
    close(r.holder_price_per_unit, 160.0, 1e-10);
    assert_eq!(r.reset_approval_probability, 1.0);
    assert!(matches!(
        r.initial_board_action,
        CbInstitutionalBoardAction::ProposeFixedReset { .. }
    ));
    let mut later = config.clone();
    later.market_nodes[1].audited_bps_update = Some(6.0);
    close(
        solve_cb_institutional_governance_game(&c, &m, &later)
            .unwrap()
            .holder_price_per_unit,
        106.0,
        1e-10,
    );
    config.shareholders.controlling_holds_cb = true;
    config.shareholders.minority_holds_cb_fraction = 1.0;
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &config)
            .unwrap()
            .reset_approval_probability,
        0.0
    );
    config.issuance_regime = CbIssuanceRegime::OrdinaryListedTargeted;
    assert!(solve_cb_institutional_governance_game(&c, &m, &config).is_err());
    config.issuance_regime = CbIssuanceRegime::RestructuringException {
        reset_eligible_from: d(10),
    };
    let mut private = c.clone();
    private.spec.spec.instrument_class = InstrumentClass::PrivatePlacement;
    assert_eq!(
        solve_cb_institutional_governance_game(&private, &m, &config)
            .unwrap()
            .reset_approval_probability,
        0.0
    );
    config.issuance_regime = CbIssuanceRegime::Public;
    config.initial_state.nonreset_through = Some(d(10));
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &config)
            .unwrap()
            .reset_approval_probability,
        0.0
    );
}

#[test]
fn w7_f02_binding_refusal_matches_independent_two_branch_enumeration() {
    let mut s = spec(2);
    s.issuer_calls.push(IssuerCallWindow {
        price: 120.0,
        ..call(d(10), None)
    });
    let c = resolve(s);
    let m = market(5.0, 0.0, 0.0, 0.0);
    let mut config = w7_institutional_config(&c, &[5.0, 5.0, 20.0]);
    config.objective = IssuerGovernanceObjective::MinimizeFinancingCost;
    config.market_nodes[0].successors = vec![(1, 0.9), (2, 0.1)];
    config.market_nodes[1].observation.date = d(10);
    config.market_nodes[1].successors.clear();
    config.market_nodes[2].observation.date = d(10);
    config.lawful_decline_call_end_dates = vec![(d(8), d(10)), (d(10), d(11))];
    config.call_notice_dates = vec![
        CbResolvedNoticeDates {
            announcement: d(8),
            last_trade: d(8),
            last_conversion: d(8),
            registration: d(8),
            payment: d(8),
        },
        CbResolvedNoticeDates {
            announcement: d(10),
            last_trade: d(10),
            last_conversion: d(10),
            registration: d(10),
            payment: d(10),
        },
    ];
    let r = solve_cb_institutional_governance_game(&c, &m, &config).unwrap();
    close(r.holder_price_per_unit, 0.9 * 106.0 + 0.1 * 200.0, 1e-10);
    assert_eq!(
        r.initial_board_action,
        CbInstitutionalBoardAction::DeclineCall { through: d(10) }
    );
    assert_eq!(r.call_announcement_probability, 0.0);
    config.max_joint_states = 1;
    assert!(matches!(
        solve_cb_institutional_governance_game(&c, &m, &config),
        Err(CbPricingError::ResourceLimit(_))
    ));
}

#[test]
fn w7_f04_restart_profiles_keep_order_and_distinguish_effective_close() {
    for (policy, expected) in [
        (
            CounterRestart::PreserveContemporaneousComparisons,
            vec![true, false, true],
        ),
        (CounterRestart::AtEffectiveClose, vec![false]),
        (CounterRestart::NextEligibleClose, vec![]),
    ] {
        let mut h = vec![true, false, true];
        restart_cb_clause_history(&mut h, policy, false);
        assert_eq!(h, expected);
    }
    let mut s = spec(2);
    s.resets.push(reset(d(8), 5.0, None));
    let c = resolve(s);
    let mut config = w7_institutional_config(&c, &[8.0, 8.0, 8.0]);
    config.initial_state.histories[0] = vec![true];
    assert!(
        solve_cb_institutional_governance_game(&c, &market(8.0, 0.0, 0.0, 0.0), &config).is_err()
    );
}

#[test]
fn w7_f05_put_window_forfeits_and_does_not_reopen_same_interest_year() {
    let mut s = spec(2);
    s.conversion.window_start = d(10);
    s.holder_puts.push(HolderPutWindow {
        price: 120.0,
        ..put(d(10), None)
    });
    let c = resolve(s);
    let m = market(5.0, 0.0, 0.0, 0.0);
    let mut config = w7_institutional_config(&c, &[5.0, 5.0, 5.0]);
    config.initial_state.annual_put = AnnualPutState::DeclarationOpen {
        first: d(7),
        last: d(7),
    };
    config.put_declaration_windows = vec![(d(9), d(9), d(10))];
    close(
        solve_cb_institutional_governance_game(&c, &m, &config)
            .unwrap()
            .holder_price_per_unit,
        106.0,
        1e-10,
    );
    config.initial_state.annual_put = AnnualPutState::NotTriggered;
    close(
        solve_cb_institutional_governance_game(&c, &m, &config)
            .unwrap()
            .holder_price_per_unit,
        120.0,
        1e-10,
    );
}

#[test]
fn w7_f15_f16_nested_execution_and_unused_locate_have_replay_oracles() {
    let initial = CbHedgeInventoryState {
        locked_today_shares: 10.0,
        locate_capacity_shares: 10.0,
        ..Default::default()
    };
    let config = policy_config(
        CbConstrainedHedgeGridConfig {
            annual_stock_volatility: 0.0,
            horizon_sessions: 1,
            periods_per_session: 1,
            stock_trade_sizes: vec![-10.0, 0.0],
            target_cash: 90.0,
            execution: CbHedgeExecutionConfig {
                annual_borrow_rate: 25.2,
                ..no_fees()
            },
            ..Default::default()
        },
        10.0,
    );
    let r = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    assert_eq!(r.t1_relaxed_expected_squared_error, 0.0);
    assert_eq!(r.no_proxy_expected_squared_error, 0.0);
    let replay =
        replay_cb_t0_t1_optimal_policy(&r, &policy_tape(&config, 0).0, T0T1ReplayMode::OnGridExact)
            .unwrap();
    assert_eq!(replay.realized_squared_errors, [0.0; 3]);
    let initial = CbHedgeInventoryState {
        short_borrowed_shares: 5.0,
        locate_capacity_shares: 10.0,
        ..Default::default()
    };
    let mut config = policy_config(
        CbConstrainedHedgeGridConfig {
            annual_stock_volatility: 0.0,
            horizon_sessions: 1,
            periods_per_session: 1,
            stock_trade_sizes: vec![-5.0, 0.0],
            execution: no_fees(),
            ..Default::default()
        },
        10.0,
    );
    config.node_inputs[0][0].borrow_recall_shares = 2.0;
    let r = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    let index = r
        .actions
        .iter()
        .position(|a| a.stock_shares == -5.0)
        .unwrap();
    assert!(
        r.no_proxy_policy[&T0T1PolicyStateKey::new(0, 0, &initial).unwrap()].action_values[index]
            .is_some()
    );
}

#[test]
fn w7_f17_decimal_entitlement_never_uses_an_epsilon_to_deliver_shares() {
    let mut s = spec(4);
    s.conversion.initial_price = 1.08;
    s.conversion.initial_ratio = 100.0 / 1.08;
    let c = resolve(s);
    let m = market(2.0, 0.0, 0.0, 0.0);
    let mut cfg = tail_config();
    cfg.cb_units = 81.0;
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    assert_eq!(r.integer_share_entitlement, 7500);
    assert_eq!(r.residual_cash_entitlement, 0.0);
    cfg.cb_units = 81.0_f64.next_down();
    let r = evaluate_cb_forced_redemption_tail_unwind(&c, &m, &cfg).unwrap();
    assert_eq!(r.integer_share_entitlement, 7499);
    assert!(r.residual_cash_entitlement > 1.07);
}

#[test]
fn w7_k3a_pending_coupon_default_and_calendar_eligibility_are_separate() {
    let mut s = spec(1);
    s.conversion.window_start = d(9);
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[5.0, 5.0]);
    let m = market(5.0, 0.0, 0.0, 0.0);
    cfg.initial_state
        .pending
        .push(CbPendingInstitutionalClaim::EarnedCoupon {
            payment: d(8),
            cash_per_unit: 2.0,
        });
    close(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        108.0,
        1e-12,
    );
    cfg.market_nodes[0].interval_default_probability = 1.0;
    close(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        42.0,
        1e-12,
    );
    cfg.market_nodes[0].interval_default_probability = f64::NAN;
    assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
}

#[test]
fn w7_f16_failed_recall_is_not_an_unused_locate_withdrawal() {
    let initial = CbHedgeInventoryState {
        short_borrowed_shares: 5.0,
        locate_capacity_shares: 10.0,
        ..Default::default()
    };
    let mut config = policy_config(
        CbConstrainedHedgeGridConfig {
            annual_stock_volatility: 0.0,
            horizon_sessions: 1,
            periods_per_session: 1,
            stock_trade_sizes: vec![0.0],
            execution: no_fees(),
            ..Default::default()
        },
        10.0,
    );
    config.node_inputs[0][0].borrow_recall_shares = 2.0;
    config.node_inputs[0][0].limit_up_locked = true;
    for node in &mut config.node_inputs[1] {
        node.locate_capacity_shares = 20.0;
        node.limit_up_locked = true;
    }
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    let after = CbHedgeInventoryState {
        locate_capacity_shares: 8.0,
        ..initial
    };
    assert!(
        solved
            .no_proxy_policy
            .contains_key(&T0T1PolicyStateKey::new(1, 0, &after).unwrap())
    );
    let report = replay_cb_t0_t1_optimal_policy(
        &solved,
        &policy_tape(&config, 0).0,
        T0T1ReplayMode::OnGridExact,
    )
    .unwrap();
    for state in report.final_inventories {
        assert_eq!(state.locate_capacity_shares, 20.0);
        assert_eq!(state.short_borrowed_shares, 5.0);
    }
    assert!(
        report
            .executions
            .iter()
            .all(|e| e.blocked_recall_shares == 2.0)
    );
}

#[test]
fn w8_r2_f01_strict_pre_meeting_snapshot_survives_insertion_and_rotation() {
    let mut s = spec(2);
    s.conversion.window_start = d(10);
    s.resets.push(reset(d(8), 5.0, None));
    let c = resolve(s);
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = w7_institutional_config(&c, &[8.0; 3]);
    cfg.candidate_reset_ticks = vec![50000];
    cfg.board_to_meeting_dates = vec![(d(8), d(8))];
    cfg.initial_state.averages[19].turnover_minor_units = 1200;
    for today in [100, 400, 99999] {
        cfg.market_nodes[0].observation.turnover_minor_units = today;
        let r = solve_cb_institutional_governance_game(&c, &m, &cfg).unwrap();
        assert_eq!(r.initial_legal_floor_ticks, Some(120000));
        assert_eq!(r.reset_approval_probability, 0.0);
        assert_eq!(r.holder_price_per_unit, 106.0);
    }
    cfg.initial_state.averages[19].turnover_minor_units = 400;
    cfg.market_nodes[0].observation.turnover_minor_units = 400;
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .reset_approval_probability,
        1.0
    );
    cfg.board_to_meeting_dates = vec![(d(8), d(9))];
    cfg.market_nodes[0].observation.turnover_minor_units = 1200;
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .reset_approval_probability,
        0.0
    );
    cfg.initial_state.averages.remove(0);
    assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
}

#[test]
fn w8_r2_f02_contract_audit_seed_is_superseded_not_maxed() {
    let mut s = spec(2);
    s.conversion.window_start = d(10);
    s.resets.push(reset(d(8), 5.0, None));
    s.resets[0].statutory_floor.as_mut().unwrap().audited_bps = Some(7.0);
    let c = resolve(s);
    let m = market(8.0, 0.0, 0.0, 0.0);
    let mut cfg = w7_institutional_config(&c, &[8.0; 3]);
    cfg.initial_state.audited_bps = None;
    cfg.candidate_reset_ticks = vec![50000];
    cfg.board_to_meeting_dates = vec![(d(8), d(9))];
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        106.0
    );
    cfg.market_nodes[1].audited_bps_update = Some(4.0);
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        160.0
    );
    cfg.market_nodes[1].audited_bps_update = Some(6.0);
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        106.0
    );
}

#[test]
fn w8_r2_f03_unmapped_signal_still_requires_refusal_and_restart() {
    let mut s = spec(2);
    s.conversion.window_start = d(10);
    s.resets.push(reset(
        d(8),
        5.0,
        Some(TriggerRule {
            window_days: 3,
            required_days: 2,
            threshold: 1.0,
            direction: TriggerDirection::Less,
            missing_policy: MissingObservationPolicy::Skip,
        }),
    ));
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[8.0; 3]);
    cfg.initial_state.histories[1] = vec![true];
    cfg.candidate_reset_ticks = vec![50000];
    cfg.board_to_meeting_dates = vec![(d(9), d(9))];
    let r = solve_cb_institutional_governance_game(&c, &market(8.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    assert_eq!(r.holder_price_per_unit, 106.0);
    assert_eq!(r.reset_approval_probability, 0.0);
    assert!(matches!(
        r.initial_board_action,
        CbInstitutionalBoardAction::DeclineReset { .. }
    ));
    cfg.board_to_meeting_dates = vec![(d(10), d(10))];
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &market(8.0, 0.0, 0.0, 0.0), &cfg)
            .unwrap()
            .reset_approval_probability,
        1.0
    );
    cfg.lawful_decline_reset_end_dates = vec![(d(8), d(10))];
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &market(8.0, 0.0, 0.0, 0.0), &cfg)
            .unwrap()
            .reset_approval_probability,
        0.0
    );
}

#[test]
fn w8_r2_f04_executed_amendment_provenance_respects_regime_and_commitment() {
    let mut s = spec(1);
    s.instrument_class = InstrumentClass::PrivatePlacement;
    s.corporate_actions.push(CorporateAction::DownwardReset {
        effective_date: d(9),
        new_price: 5.0,
        source_id: "executed".into(),
    });
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[8.0; 2]);
    cfg.issuance_regime = CbIssuanceRegime::OrdinaryListedTargeted;
    let m = market(8.0, 0.0, 0.0, 0.0);
    assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
    cfg.issuance_regime = CbIssuanceRegime::RestructuringException {
        reset_eligible_from: d(8),
    };
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        160.0
    );
    cfg.initial_state.nonreset_through = Some(d(9));
    assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
    let mut c = c.clone();
    c.event_book
        .events
        .retain(|e| !matches!(e.kind, EventKind::CorporateAction(_)));
    c.event_book.events.push(ResolvedEvent {
        date: d(9),
        phase: EventPhase::PreCashflow,
        priority: EventPriority(50),
        kind: EventKind::Reset {
            price: 5.0,
            lower_bound: 1.0,
            upper_bound: None,
            trigger: None,
        },
        cash_amount: 0.0,
        source_id: "independently-executed".into(),
    });
    assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
}

fn w8_pending_call() -> CbPendingInstitutionalClaim {
    CbPendingInstitutionalClaim::Call {
        dates: CbResolvedNoticeDates {
            announcement: d(8),
            last_trade: d(8),
            last_conversion: d(10),
            registration: d(10),
            payment: d(10),
        },
        cash_per_unit: 110.0,
    }
}
#[test]
fn w8_r2_f05_f06_one_principal_and_default_before_all_cash_settlement() {
    let mut s = spec(2);
    s.conversion.window_start = d(10);
    let c = resolve(s.clone());
    let m = market(5.0, 0.0, 0.0, 0.0);
    let mut cfg = w7_institutional_config(&c, &[5.0; 3]);
    cfg.initial_state.pending.push(w8_pending_call());
    cfg.market_nodes[0].interval_default_probability = 1.0;
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        40.0
    );
    s.default_terms.default_date = Some(d(9));
    let defaulted = resolve(s);
    cfg.market_nodes[0].interval_default_probability = 0.0;
    assert_eq!(
        solve_cb_institutional_governance_game(&defaulted, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        40.0
    );
    cfg.initial_state.principal_per_unit = 0.0;
    for claim in [
        CbPendingInstitutionalClaim::Put {
            payment: d(9),
            cash_per_unit: 100.0,
        },
        CbPendingInstitutionalClaim::EarnedCoupon {
            payment: d(9),
            cash_per_unit: 100.0,
        },
        CbPendingInstitutionalClaim::Conversion {
            delivery: d(9),
            shares: 0,
            residual_minor_units: 10000,
            residual_payment: d(9),
        },
        CbPendingInstitutionalClaim::Call {
            dates: CbResolvedNoticeDates {
                announcement: d(8),
                last_trade: d(8),
                last_conversion: d(9),
                registration: d(9),
                payment: d(9),
            },
            cash_per_unit: 100.0,
        },
    ] {
        cfg.initial_state.pending = vec![claim];
        assert_eq!(
            solve_cb_institutional_governance_game(&defaulted, &m, &cfg)
                .unwrap()
                .holder_price_per_unit,
            40.0
        );
    }
    cfg.initial_state.pending = vec![CbPendingInstitutionalClaim::Put {
        payment: d(8),
        cash_per_unit: 100.0,
    }];
    assert_eq!(
        solve_cb_institutional_governance_game(&defaulted, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        100.0
    );
}

#[test]
fn w8_r2_f07_earned_tail_uses_scenario_discount_and_default_law() {
    let c = resolve(spec(1));
    let mut cfg = w7_institutional_config(&c, &[5.0; 3]);
    cfg.initial_state
        .pending
        .push(CbPendingInstitutionalClaim::EarnedCoupon {
            payment: d(10),
            cash_per_unit: 10.0,
        });
    let mut m = market(5.0, 0.0, 0.0, 9.0);
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        116.0
    );
    cfg.market_nodes[1].interval_default_probability = 1.0;
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        110.0
    );
    m = market(5.0, 0.0, 0.1, 0.0);
    close(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        106.0 * (-0.1_f64 / 365.0).exp() + 4.0 * (-0.2_f64 / 365.0).exp(),
        1e-10,
    );
    cfg.market_nodes[1].successors.clear();
    cfg.market_nodes[1].interval_default_probability = 0.0;
    assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
}

#[test]
fn w8_r2_f08_coverage_is_per_live_edge_not_union_of_dates() {
    let mut s = spec(2);
    s.coupons.push(CouponPeriod {
        start_date: d(2),
        end_date: d(9),
        payment_date: d(9),
        kind: CouponKind::Fixed { rate: 3.65 / 7.0 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let c = resolve(s);
    let m = market(5.0, 0.0, 0.0, 0.0);
    let mut cfg = w7_institutional_config(&c, &[5.0; 3]);
    cfg.market_nodes[0].successors = vec![(1, 0.5), (2, 0.5)];
    assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
    cfg.market_nodes[0].successors = vec![(1, 1.0), (2, 0.0)];
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        107.0
    );
    let mut s = spec(2);
    s.conversion.settlement_lag_days = 1;
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[20.0; 3]);
    cfg.market_nodes[0].successors = vec![(2, 1.0)];
    assert!(
        solve_cb_institutional_governance_game(&c, &market(20.0, 0.0, 0.0, 0.0), &cfg).is_err()
    );
}

#[test]
fn w8_r2_f09_f10_voluntary_restrictions_and_resolved_fractional_convention() {
    let mut s = spec(1);
    s.transfer_restrictions.restricted = true;
    let c = resolve(s.clone());
    let cfg = w7_institutional_config(&c, &[20.0; 2]);
    let m = market(20.0, 0.0, 0.0, 0.0);
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        106.0
    );
    s.conversion.mandatory_conversion_date = Some(d(9));
    assert_eq!(
        solve_cb_institutional_governance_game(&resolve(s), &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        200.0
    );
    let mut s = spec(1);
    s.conversion.initial_price = 30.0;
    s.conversion.initial_ratio = 100.0 / 30.0;
    for flag in [false, true] {
        s.conversion.fractional_cash_in_lieu = flag;
        s.conversion_settlement.fractional_cash_in_lieu = flag;
        let c = resolve(s.clone());
        let mut cfg = w7_institutional_config(&c, &[100.0; 2]);
        cfg.initial_state.strike_ticks = 300000;
        assert_eq!(
            solve_cb_institutional_governance_game(&c, &market(100.0, 0.0, 0.0, 0.0), &cfg)
                .unwrap()
                .holder_price_per_unit,
            if flag { 310.0 } else { 300.0 }
        );
        let mut conflict = c;
        conflict
            .spec
            .spec
            .conversion_settlement
            .fractional_cash_in_lieu = !flag;
        assert!(
            solve_cb_institutional_governance_game(&conflict, &market(100.0, 0.0, 0.0, 0.0), &cfg)
                .is_err()
        );
    }
}

#[test]
fn w8_r2_f11_split_preserves_current_share_and_audited_basis() {
    let mut s = spec(1);
    s.conversion.window_start = d(9);
    s.corporate_actions.push(CorporateAction::BonusOrSplit {
        effective_date: d(9),
        factor: 2.0,
        source_id: "w8-split".into(),
    });
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[22.0, 11.0]);
    cfg.initial_state.existing_shares = 10.0;
    cfg.initial_state.firm_assets = 440.0;
    let r = solve_cb_institutional_governance_game(&c, &market(22.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    assert_eq!(r.shareholder_utility_per_share, 11.0);
    assert_eq!(r.holder_price_per_unit, 220.0);
}

#[test]
fn w8_r2_f12_market_identity_and_default_admission() {
    let c = resolve(spec(1));
    let cfg = w7_institutional_config(&c, &[5.0; 2]);
    let m = market(5.0, 0.0, 0.0, 0.0);
    for change in 0..5 {
        let mut bad = m.clone();
        match change {
            0 => bad.credit_recovery = Some(2.0),
            1 => bad.spot = f64::NAN,
            2 => bad.currency = Currency::Usd,
            3 => bad.venue = Venue::Szse,
            _ => bad.valuation_date = d(9),
        };
        assert!(solve_cb_institutional_governance_game(&c, &bad, &cfg).is_err());
    }
    let mut bad = c.clone();
    bad.spec.spec.default_terms.policy = DefaultResolutionPolicy::StockSettlement;
    assert!(solve_cb_institutional_governance_game(&bad, &m, &cfg).is_err());
}

fn w8_coupled(
    c: &ResolvedConvertibleBond,
    units: &[u64],
    assets: f64,
) -> CoupledInstitutionalGameConfig {
    let mut institutional = w7_institutional_config(c, &[20.0; 2]);
    institutional.initial_state.firm_assets = assets;
    institutional.initial_state.existing_shares = 10.0;
    institutional.initial_state.issue_cb_units = units.iter().sum::<u64>() as f64;
    CoupledInstitutionalGameConfig {
        institutional,
        holder_blocks: units
            .iter()
            .enumerate()
            .map(|(i, u)| CoupledInstitutionalHolderBlock {
                id: format!("block-{i}"),
                cb_units: *u,
                registered_shares: 0,
                move_rank: i as u16,
                conversion_lot_units: 1,
                conversion_choices: vec![*u],
                conversion_dates: vec![],
                conversion_fee: 0.0,
                attends_vote: true,
            })
            .collect(),
        small_balance_call: false,
        board_action_cost: 0.0,
        max_joint_states: 100000,
    }
}
#[test]
fn w8_institutional_default_uses_supported_recovery_before_delivery_and_resource_cap() {
    let mut m = market(5., 0., 0., 0.);
    m.credit_recovery = Some(0.2);
    for dated in [false, true] {
        for (floor, expected) in [(0., 40.), (0.75, 75.)] {
            let mut s = spec(2);
            s.conversion.window_start = d(10);
            s.credit_support.secured = true;
            s.credit_support.recovery_rate = floor;
            s.default_terms.default_date = dated.then(|| d(9));
            let c = resolve(s);
            let mut cfg = w7_institutional_config(&c, &[5.; 3]);
            cfg.market_nodes[0].interval_default_probability = if dated { 0. } else { 1. };
            let price = |config: &CbInstitutionalGameConfig| {
                solve_cb_institutional_governance_game(&c, &m, config)
                    .unwrap()
                    .holder_price_per_unit
            };
            close(price(&cfg), expected, 1e-12);
            let mut coupled = w8_coupled(&c, &[1, 1], 90.);
            coupled.institutional = cfg.clone();
            coupled.institutional.initial_state.issue_cb_units = 2.;
            coupled.institutional.initial_state.firm_assets = 90.;
            let r = solve_cb_coupled_institutional_game(&c, &m, &coupled).unwrap();
            close(r.aggregate_cb_value, 2. * expected.min(45.), 1e-12);
            for (_, v) in r.holder_wealth_by_block {
                close(v, expected.min(45.), 1e-12);
            }
            cfg.initial_state.principal_per_unit = 0.;
            cfg.initial_state
                .pending
                .push(CbPendingInstitutionalClaim::Conversion {
                    delivery: d(9),
                    shares: 11,
                    residual_minor_units: 1000,
                    residual_payment: d(9),
                });
            close(price(&cfg), expected * 0.1, 1e-12);
        }
    }
}
#[test]
fn w8_small_interval_default_mass_survives_rounded_unit_survival() {
    let mut s = spec(1);
    s.maturity_redemption_pct = 0.01;
    let c = resolve(s);
    let mut m = market(1e-6, 0., 0., 0.);
    m.credit_recovery = Some(0.75);
    let mut cfg = w7_institutional_config(&c, &[1e-6; 2]);
    let p = 2f64.powi(-57);
    cfg.market_nodes[0].interval_default_probability = p;
    let expected = 0.01 + p * 75.;
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        expected
    );
    let mut coupled = w8_coupled(&c, &[1], 1e6);
    coupled.institutional = cfg;
    coupled.holder_blocks[0].conversion_choices.clear();
    let r = solve_cb_coupled_institutional_game(&c, &m, &coupled).unwrap();
    assert_eq!(r.aggregate_cb_value, expected);
    assert_eq!(r.aggregate_cash_paid, expected);
    assert_eq!(r.aggregate_holder_wealth, expected);
}

#[test]
fn w8_k3a_dilution_and_independent_two_block_exhaustive_oracles() {
    let m = market(20.0, 0.0, 0.0, 0.0);
    for (k, holder, old) in [(10.0, 150.0, 150.0), (5.0, 200.0, 100.0)] {
        let mut s = spec(1);
        s.conversion.initial_price = k;
        s.conversion.initial_ratio = 100.0 / k;
        let c = resolve(s);
        let mut cfg = w8_coupled(&c, &[1], 300.0);
        cfg.institutional.initial_state.strike_ticks = (k * 10000.0) as u64;
        let r = solve_cb_coupled_institutional_game(&c, &m, &cfg).unwrap();
        assert_eq!(r.aggregate_holder_wealth, holder);
        assert_eq!(r.old_shareholder_wealth, old);
        assert_eq!(r.aggregate_cash_paid, 0.0);
        assert_eq!(r.maximum_unilateral_deviation_residual, 0.0);
    }
    let c = resolve(spec(1));
    let cfg = w8_coupled(&c, &[1, 1], 500.0);
    // Independent one-date sequential enumeration of all four conversion profiles.
    let payoff = |a: bool, b: bool| {
        let debt = 106.0 * (usize::from(!a) + usize::from(!b)) as f64;
        let quote = (500.0 - debt) / (10.0 + 10.0 * (usize::from(a) + usize::from(b)) as f64);
        [
            if a { 10.0 * quote } else { 106.0 },
            if b { 10.0 * quote } else { 106.0 },
            10.0 * quote,
        ]
    };
    let responses = [false, true].map(|a| {
        let no = payoff(a, false);
        let yes = payoff(a, true);
        if yes[1] > no[1] { yes } else { no }
    });
    let oracle = if responses[1][0] > responses[0][0] {
        responses[1]
    } else {
        responses[0]
    };
    let r = solve_cb_coupled_institutional_game(&c, &m, &cfg).unwrap();
    close(r.holder_wealth_by_block[0].1, oracle[0], 1e-10);
    close(r.holder_wealth_by_block[1].1, oracle[1], 1e-10);
    close(r.old_shareholder_wealth, oracle[2], 1e-10);
    let mut reversed = cfg.clone();
    reversed.holder_blocks.reverse();
    let rr = solve_cb_coupled_institutional_game(&c, &m, &reversed).unwrap();
    for (id, v) in &r.holder_wealth_by_block {
        close(
            *v,
            rr.holder_wealth_by_block
                .iter()
                .find(|(i, _)| i == id)
                .unwrap()
                .1,
            1e-10,
        );
    }
    reversed.max_joint_states = 1;
    assert!(matches!(
        solve_cb_coupled_institutional_game(&c, &m, &reversed),
        Err(CbPricingError::ResourceLimit(_))
    ));
}
#[test]
fn w8_k3a_historical_strikes_are_not_retroactively_reissued() {
    let mut s = spec(1);
    s.corporate_actions.push(CorporateAction::DownwardReset {
        effective_date: d(9),
        new_price: 5.0,
        source_id: "authorized".into(),
    });
    let c = resolve(s);
    let mut cfg = w8_coupled(&c, &[1, 1], 500.0);
    cfg.holder_blocks[0].conversion_dates = vec![d(8)];
    cfg.holder_blocks[1].conversion_dates = vec![d(9)];
    let r = solve_cb_coupled_institutional_game(&c, &market(20.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    assert_eq!(
        r.expected_registered_shares_by_block,
        vec![("block-0".into(), 10.0), ("block-1".into(), 20.0)]
    );
    assert_eq!(r.aggregate_holder_wealth + r.old_shareholder_wealth, 500.0);
    assert_eq!(r.expected_live_units, 0.0);
}

#[test]
fn w8_k3a_strict_small_balance_is_optional_and_commitments_bind_crossings() {
    let mut s = spec(1);
    s.issuer_calls.push(call(
        d(9),
        Some(TriggerRule {
            window_days: 1,
            required_days: 1,
            threshold: 100.0,
            direction: TriggerDirection::Greater,
            missing_policy: MissingObservationPolicy::Skip,
        }),
    ));
    let c = resolve(s);
    let m = market(20.0, 0.0, 0.0, 0.0);
    for units in [300000, 299999] {
        let mut cfg = w8_coupled(&c, &[units], units as f64 * 200.0);
        cfg.small_balance_call = true;
        cfg.holder_blocks[0].conversion_choices.clear();
        cfg.institutional.objective = IssuerGovernanceObjective::MinimizeFinancingCost;
        cfg.institutional.lawful_decline_call_end_dates = vec![(d(8), d(9)), (d(9), d(10))];
        cfg.institutional.call_notice_dates = vec![CbResolvedNoticeDates {
            announcement: d(8),
            last_trade: d(8),
            last_conversion: d(8),
            registration: d(8),
            payment: d(8),
        }];
        let r = solve_cb_coupled_institutional_game(&c, &m, &cfg).unwrap();
        assert_eq!(
            r.small_balance_probability,
            if units < 300000 { 1.0 } else { 0.0 }
        );
        assert_eq!(
            r.call_announcement_probability,
            if units < 300000 { 1.0 } else { 0.0 }
        );
        cfg.institutional.initial_state.noncall_through = Some(d(9));
        assert_eq!(
            solve_cb_coupled_institutional_game(&c, &m, &cfg)
                .unwrap()
                .call_announcement_probability,
            0.0
        );
        cfg.institutional.initial_state.noncall_through = None;
        cfg.small_balance_call = false;
        assert_eq!(
            solve_cb_coupled_institutional_game(&c, &m, &cfg)
                .unwrap()
                .call_announcement_probability,
            0.0
        );
    }
    let mut zero = w8_coupled(&c, &[0], 300.0);
    zero.holder_blocks[0].conversion_choices.clear();
    zero.small_balance_call = true;
    let r = solve_cb_coupled_institutional_game(&c, &m, &zero).unwrap();
    assert_eq!(r.expected_live_units, 0.0);
    assert_eq!(r.small_balance_probability, 0.0);
    assert_eq!(r.call_announcement_probability, 0.0);
}

#[test]
fn w8_k3a_joint_decision_does_not_discard_simultaneous_reset_obligation() {
    let mut s = spec(1);
    s.issuer_calls.push(call(d(9), None));
    s.resets.push(reset(d(8), 5.0, None));
    let c = resolve(s);
    let mut cfg = w8_coupled(&c, &[1], 300.0);
    cfg.institutional.candidate_reset_ticks = vec![50000];
    cfg.institutional.board_to_meeting_dates = vec![(d(8), d(8))];
    cfg.institutional.lawful_decline_call_end_dates = vec![(d(8), d(9))];
    cfg.institutional.lawful_decline_reset_end_dates = vec![(d(8), d(9))];
    cfg.institutional.call_notice_dates = vec![CbResolvedNoticeDates {
        announcement: d(8),
        last_trade: d(8),
        last_conversion: d(8),
        registration: d(8),
        payment: d(8),
    }];
    let r = solve_cb_coupled_institutional_game(&c, &market(20.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    assert!(!matches!(
        r.initial_board_decision.call,
        CbInstitutionalBoardAction::Continue
    ));
    assert!(!matches!(
        r.initial_board_decision.reset,
        CbInstitutionalBoardAction::Continue
    ));
    assert_eq!(r.aggregate_holder_wealth + r.old_shareholder_wealth, 300.0);
}

#[test]
fn w8_r2_f02_split_adjusted_audit_publication_and_floor_report_share_one_basis() {
    let mut s = spec(1);
    s.conversion.window_start = d(9);
    s.resets.push(reset(d(8), 2.0, None));
    s.resets[0].statutory_floor.as_mut().unwrap().audited_bps = Some(7.0);
    s.corporate_actions.push(CorporateAction::BonusOrSplit {
        effective_date: d(8),
        factor: 2.0,
        source_id: "root-split".into(),
    });
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[4.0; 2]);
    cfg.initial_state.audited_bps = None;
    cfg.candidate_reset_ticks = vec![30000];
    cfg.board_to_meeting_dates = vec![(d(8), d(8))];
    let m = market(4.0, 0.0, 0.0, 0.0);
    let r = solve_cb_institutional_governance_game(&c, &m, &cfg).unwrap();
    assert_eq!(r.initial_legal_floor_ticks, Some(35000));
    assert_eq!(r.reset_approval_probability, 0.0);
    cfg.market_nodes[0].audited_bps_update = Some(2.5);
    let r = solve_cb_institutional_governance_game(&c, &m, &cfg).unwrap();
    assert_eq!(r.initial_legal_floor_ticks, Some(25000));
    assert_eq!(r.reset_approval_probability, 1.0);
}

#[test]
fn w8_k3a_reset_attrition_changes_future_threshold_and_earlier_board_policy() {
    let mut s = spec(1);
    s.issuer_calls.push(IssuerCallWindow {
        start_date: d(9),
        price: 100.0,
        ..call(
            d(9),
            Some(TriggerRule {
                window_days: 1,
                required_days: 1,
                threshold: 100.0,
                direction: TriggerDirection::Greater,
                missing_policy: MissingObservationPolicy::Skip,
            }),
        )
    });
    s.resets.push(reset(d(8), 5.0, None));
    let c = resolve(s);
    let mut cfg = w8_coupled(&c, &[1, 299999], 100_000_000.0);
    cfg.small_balance_call = true;
    cfg.institutional.initial_state.existing_shares = 10_000_000.0;
    cfg.holder_blocks[0].conversion_dates = vec![d(8)];
    cfg.holder_blocks[1].conversion_choices.clear();
    cfg.institutional.candidate_reset_ticks = vec![50000];
    cfg.institutional.board_to_meeting_dates = vec![(d(8), d(8))];
    cfg.institutional.lawful_decline_call_end_dates = vec![(d(9), d(10))];
    cfg.institutional.call_notice_dates = vec![CbResolvedNoticeDates {
        announcement: d(9),
        last_trade: d(9),
        last_conversion: d(9),
        registration: d(9),
        payment: d(9),
    }];
    let m = market(20.0, 0.0, 0.0, 0.0);
    let r = solve_cb_coupled_institutional_game(&c, &m, &cfg).unwrap();
    // Independent two-block recursion: without reset the first account prefers
    // 106 to ten shares worth 68.2. At K=5 it prefers twenty shares worth ~140;
    // that one cancellation permits the later contractual small-balance call.
    let no_reset_old = 100_000_000.0 - 300000.0 * 106.0;
    let yes_quote = (100_000_000.0 - 299999.0 * 100.0) / (10_000_000.0 + 20.0);
    assert!(yes_quote * 20.0 > 106.0 && yes_quote * 10_000_000.0 > no_reset_old);
    close(r.holder_wealth_by_block[0].1, 20.0 * yes_quote, 1e-8);
    close(r.old_shareholder_wealth, 10_000_000.0 * yes_quote, 1e-8);
    assert_eq!(r.reset_approval_probability, 1.0);
    assert_eq!(r.call_announcement_probability, 1.0);
    assert!(matches!(
        r.initial_board_decision.reset,
        CbInstitutionalBoardAction::ProposeFixedReset { .. }
    ));
    // The same meeting gate applies to the two-block game.
    let mut fractional = c.clone();
    let mut quoted = cfg.clone();
    quoted.institutional.candidate_reset_ticks = vec![50_600];
    for (ratio, approval) in [(0.506, 1.), (0.506f64.next_up(), 0.)] {
        fractional.spec.spec.resets[0].floor_ratio = Some(ratio);
        let q = solve_cb_coupled_institutional_game(&fractional, &m, &quoted).unwrap();
        assert_eq!(q.reset_approval_probability, approval);
    }
    let mut waived = cfg.clone();
    waived.institutional.initial_state.noncall_through = Some(d(9));
    let w = solve_cb_coupled_institutional_game(&c, &m, &waived).unwrap();
    assert_eq!(w.call_announcement_probability, 0.0);
    assert_eq!(w.reset_approval_probability, 0.0);
    close(w.old_shareholder_wealth, no_reset_old, 1e-8);
    cfg.institutional.shareholders.controlling_holds_cb = true;
    cfg.institutional.shareholders.minority_holds_cb_fraction = 1.0;
    assert_eq!(
        solve_cb_coupled_institutional_game(&c, &m, &cfg)
            .unwrap()
            .reset_approval_probability,
        0.0
    );
}

#[test]
fn w8_r2_f08_sparse_edge_cannot_skip_reachable_declaration_window() {
    let mut s = spec(2);
    s.conversion.window_start = d(10);
    s.holder_puts.push(put(d(10), None));
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[5.0; 3]);
    cfg.put_declaration_windows = vec![(d(9), d(9), d(9))];
    cfg.market_nodes[0].successors = vec![(2, 1.0)];
    assert!(solve_cb_institutional_governance_game(&c, &market(5.0, 0.0, 0.0, 0.0), &cfg).is_err());
    cfg.initial_state.annual_put = AnnualPutState::Used;
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &market(5.0, 0.0, 0.0, 0.0), &cfg)
            .unwrap()
            .holder_price_per_unit,
        106.0
    );
}

#[test]
fn w8_k3a_registration_unlock_and_deferred_cash_have_separate_accounts() {
    let mut s = spec(1);
    s.conversion.initial_price = 30.0;
    s.conversion.initial_ratio = 100.0 / 30.0;
    s.conversion.settlement_lag_days = 1;
    let c = resolve(s);
    let mut cfg = w8_coupled(&c, &[1], 1000.0);
    cfg.institutional.initial_state.strike_ticks = 300000;
    cfg.holder_blocks[0].conversion_dates = vec![d(8)];
    let m = market(20.0, 0.0, 0.0, 0.0);
    let r = solve_cb_coupled_institutional_game(&c, &m, &cfg).unwrap();
    assert_eq!(r.pending_cash_value, 10.0);
    assert_eq!(r.aggregate_cash_paid, 10.0);
    assert_eq!(
        r.expected_registered_shares_by_block,
        vec![("block-0".into(), 3.0)]
    );
    close(
        r.aggregate_holder_wealth + r.old_shareholder_wealth,
        1000.0,
        1e-10,
    );
    cfg.institutional.delivered_shares_transferable_from = d(10);
    assert!(solve_cb_coupled_institutional_game(&c, &m, &cfg).is_err());
    let mut tail = cfg.institutional.market_nodes[1].clone();
    tail.observation.date = d(10);
    cfg.institutional.market_nodes[1].successors = vec![(2, 1.0)];
    cfg.institutional.market_nodes.push(tail);
    let r = solve_cb_coupled_institutional_game(&c, &m, &cfg).unwrap();
    assert_eq!(r.pending_cash_value, 10.0);
    assert_eq!(r.expected_registered_shares_by_block[0].1, 3.0);
}

#[test]
fn w8_r2_f08_call_registration_clock_survives_conversion_cutoff() {
    let mut s = spec(2);
    s.conversion.window_start = d(10);
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[5.0; 3]);
    cfg.initial_state.pending = vec![CbPendingInstitutionalClaim::Call {
        dates: CbResolvedNoticeDates {
            announcement: d(8),
            last_trade: d(8),
            last_conversion: d(8),
            registration: d(9),
            payment: d(10),
        },
        cash_per_unit: 110.0,
    }];
    cfg.market_nodes[0].successors = vec![(2, 1.0)];
    let m = market(5.0, 0.0, 0.0, 0.0);
    assert!(solve_cb_institutional_governance_game(&c, &m, &cfg).is_err());
    cfg.market_nodes[0].successors = vec![(1, 1.0)];
    assert_eq!(
        solve_cb_institutional_governance_game(&c, &m, &cfg)
            .unwrap()
            .holder_price_per_unit,
        110.0
    );
}

#[test]
fn w9_f01_coupled_call_respects_senior_put() {
    let mut s = spec(1);
    s.issuer_calls.push(call(d(9), None));
    let mut p = put(d(9), None);
    p.price = 150.0;
    s.holder_puts.push(p);
    let mut c = resolve(s);
    let mut policy = c.event_book.conflict_policy.clone();
    policy.priority.swap(1, 2);
    c.event_book = ResolvedEventBook::new(c.event_book.events.clone(), policy).unwrap();
    let mut cfg = w8_coupled(&c, &[1], 300.0);
    cfg.holder_blocks[0].conversion_choices.clear();
    cfg.institutional.initial_state.annual_put = AnnualPutState::DeclarationOpen {
        first: d(8),
        last: d(9),
    };
    cfg.institutional.lawful_decline_call_end_dates = vec![(d(8), d(10))];
    cfg.institutional.call_notice_dates = vec![CbResolvedNoticeDates {
        announcement: d(8),
        last_trade: d(8),
        last_conversion: d(8),
        registration: d(8),
        payment: d(8),
    }];
    let r = solve_cb_coupled_institutional_game(&c, &market(5.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    assert_eq!(r.aggregate_holder_wealth, 150.0);
}
#[test]
fn w9_f02_total_equity_loss_wipes_scalar_equity() {
    let mut s = spec(1);
    s.default_terms.default_date = Some(d(8));
    assert_eq!(s.default_terms.equity_loss, 1.0);
    let c = resolve(s);
    let mut cfg = w7_institutional_config(&c, &[5.0; 2]);
    cfg.initial_state.existing_shares = 10.0;
    cfg.initial_state.firm_assets = 300.0;
    let r = solve_cb_institutional_governance_game(&c, &market(5.0, 0.0, 0.0, 0.0), &cfg).unwrap();
    assert_eq!(r.holder_price_per_unit, 40.0);
    assert_eq!(r.shareholder_utility_per_share, 0.0);
}
fn w9_replay(orders: Vec<CbHedgeOrder>) -> CbHedgeReplayReport {
    let initial = CbHedgeInventoryState {
        cb_units: 0.0,
        sellable_shares: 0.0,
        locked_today_shares: 0.0,
        pending_conversion_shares: 0.0,
        short_borrowed_shares: 0.0,
        locate_capacity_shares: 100.0,
        cash: 0.0,
        ..Default::default()
    };
    let bar = CbMarketSessionBar {
        date: d(8),
        stock_open: 10.0,
        stock_close: 10.0,
        cb_dirty_close: 100.0,
        cb_model_delta: 0.0,
        stock_dividend_per_share: 0.0,
        cb_coupon_per_unit: 0.0,
        limit_up_locked: false,
        limit_down_locked: false,
        borrow_recall_shares: 0.0,
    };
    replay_cb_t0_t1_hedge_book_with_orders(
        &initial,
        &[bar],
        &[CbHedgeSessionOrders {
            date: d(8),
            close_orders: orders,
        }],
        &CbHedgeExecutionConfig {
            stock_stamp_duty_sell_bps: 0.0,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn w9_f10_same_day_short_repayment() {
    let r = w9_replay(vec![
        CbHedgeOrder::TradeStock { shares: -100.0 },
        CbHedgeOrder::TradeStock { shares: 100.0 },
    ]);
    assert_eq!(r.final_state.short_borrowed_shares, 100.0);
    assert_eq!(r.final_state.locked_today_shares, 100.0);
    assert_eq!(r.blocked_trade_count, 0);
}

fn w9_lending_state() -> CbInstitutionalLendingState {
    CbInstitutionalLendingState {
        conversion_price_fen: 1000,
        active_bonds: 0,
        external_bonds: 0,
        owned_shares: Default::default(),
        borrow_lots: vec![],
        cash: CbLendingCashAccounts {
            free_cash_fen: 100_000,
            ..Default::default()
        },
        call_notice_deadline: None,
        call_cash_per_bond_fen: 0,
        legal_history_mask: 0,
        halted_reason: None,
        last_session: None,
        last_stock_price_fen: 1000,
        pending_reset: None,
        issuer_cash_fen: 100_000,
        issuer_assets_fen: 100_000,
        original_shares: 10,
        issued_conversion_shares: 0,
        issuer_defaulted: false,
    }
}
fn w9_lending_node(day: u8) -> CbInstitutionalLendingNode {
    CbInstitutionalLendingNode {
        date: d(day),
        stock_bid_fen: 1000,
        stock_ask_fen: 1000,
        cb_bid_fen: 10000,
        cb_ask_fen: 10000,
        session_locate_supply_shares: 100,
        session_ask_depth_shares: 100,
        session_bid_depth_shares: 100,
        cb_depth_bonds: 100,
        stock_trading_halted: false,
        cb_trading_halted: false,
        conversion_suspended: false,
        limit_up: false,
        limit_down: false,
        dividend_fen_per_share: 0,
        borrow_offers: vec![CbLendingBorrowOffer {
            offer_id: "broker".into(),
            lender_source: CbLenderSource::BrokerInventory,
            available_shares: 100,
            maturity_date: d(12),
            annual_fee_bps: 0,
        }],
        recalls: vec![],
        call_eligible: false,
        reset_eligible: false,
        put_eligible: false,
        other_attending_shares: 0,
        other_yes_shares: 0,
        legal_history_mask: 0,
        issuer_default: false,
        successors: vec![],
    }
}
fn w9_short() -> CbInstitutionalLendingAction {
    CbInstitutionalLendingAction {
        action_id: "short".into(),
        short_sell_new_shares: 10,
        borrow_offer_id: Some("broker".into()),
        ..Default::default()
    }
}
#[test]
fn w9_k3a_gross_loans_locks_segregation_and_credit_conserve_exactly() {
    let c = resolve(spec(4));
    let terms = CbInstitutionalLendingTerms::default();
    let mut a = w9_short();
    a.buy_stock_shares = 10;
    let t = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &w9_lending_state(),
        &w9_lending_node(8),
        &a,
    )
    .unwrap();
    assert_eq!(t.state.borrow_lots[0].shares, 10);
    assert_eq!(t.state.owned_shares.locked_today_shares, 10);
    assert_eq!(t.state.cash.free_cash_fen, 80_000);
    assert_eq!(t.state.cash.restricted_short_proceeds_fen, 10_000);
    assert_eq!(t.state.cash.margin_collateral_fen, 10_000);
    assert_eq!(
        (
            t.cash_conservation_residual_fen,
            t.share_conservation_residual,
            t.loan_conservation_residual
        ),
        (0, 0, 0)
    );
    let mut illegal = w9_short();
    illegal.return_shares_by_buy = 10;
    assert!(
        advance_cb_institutional_lending_state(
            &c,
            &terms,
            &w9_lending_state(),
            &w9_lending_node(8),
            &illegal
        )
        .is_err()
    );
    let returned = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &t.state,
        &w9_lending_node(9),
        &CbInstitutionalLendingAction {
            return_shares_from_inventory: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(returned.state.borrow_lots.is_empty());
    assert_eq!(returned.state.cash.free_cash_fen, 100_000);
    assert_eq!(returned.state.owned_shares.sellable_shares, 0);
    let mut empty = w9_lending_state();
    empty.cash.free_cash_fen = 0;
    empty.external_bonds = 1;
    let mut buy = w9_short();
    buy.buy_cb_bonds = 1;
    assert!(
        advance_cb_institutional_lending_state(&c, &terms, &empty, &w9_lending_node(8), &buy)
            .is_err()
    );
    empty.cash.credit_facility_limit_fen = 20_000;
    let funded =
        advance_cb_institutional_lending_state(&c, &terms, &empty, &w9_lending_node(8), &buy)
            .unwrap();
    assert_eq!(funded.state.cash.credit_facility_drawn_fen, 20_000);
    assert_eq!(funded.state.cash.restricted_short_proceeds_fen, 10_000);
}
#[test]
fn w9_k3a_source_pause_real_session_clock_and_recall_information_phase() {
    let mut s = spec(10);
    s.issuer_calls.push(call(d(18), None));
    let c = resolve(s);
    let terms = CbInstitutionalLendingTerms {
        csf_paused: true,
        ..Default::default()
    };
    let mut n = w9_lending_node(12);
    n.borrow_offers[0].maturity_date = d(18);
    n.call_eligible = true;
    let mut a = w9_short();
    a.board = CbLendingBoardAction::Call { deadline: d(17) };
    let t =
        advance_cb_institutional_lending_state(&c, &terms, &w9_lending_state(), &n, &a).unwrap();
    assert_eq!(t.state.borrow_lots[0].earliest_return_date, d(15));
    assert_eq!(t.state.borrow_lots[0].recall_deadline, Some(d(15)));
    assert_eq!(t.forced_buyin_shares, 0); // after-close call cannot buy at today's quote
    n.borrow_offers[0].lender_source = CbLenderSource::CsfTransfer;
    assert!(
        advance_cb_institutional_lending_state(&c, &terms, &w9_lending_state(), &n, &a).is_err()
    );
    let mut next = w9_lending_node(15);
    next.limit_up = true;
    let blocked =
        advance_cb_institutional_lending_state(&c, &terms, &t.state, &next, &Default::default())
            .unwrap();
    assert_eq!(blocked.missed_return_shares, 10);
    assert!(blocked.state.halted_reason.is_some());
    assert_eq!(blocked.state.borrow_lots[0].shares, 10);
    let mut next = w9_lending_node(16);
    next.stock_ask_fen = 1200;
    next.stock_bid_fen = 1200;
    let filled = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &blocked.state,
        &next,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(filled.forced_buyin_shares, 10);
    assert!(filled.state.borrow_lots.is_empty());
    assert_eq!(filled.state.cash.free_cash_fen, 98_000);
}
#[test]
fn w9_k3a_frozen_conversion_cohorts_and_registered_share_votes() {
    let c = resolve(spec(10));
    let terms = CbInstitutionalLendingTerms {
        conversion_settlement_lag_days: 2,
        ..Default::default()
    };
    let mut state = w9_lending_state();
    state.active_bonds = 2;
    let first = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &state,
        &w9_lending_node(8),
        &CbInstitutionalLendingAction {
            holder_convert_bonds: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        first.state.owned_shares.pending_cohorts[0].shares_deliverable,
        10
    );
    let mut n = w9_lending_node(9);
    n.reset_eligible = true;
    n.other_attending_shares = 3;
    n.other_yes_shares = 2;
    let reset = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &first.state,
        &n,
        &CbInstitutionalLendingAction {
            board: CbLendingBoardAction::Reset {
                conversion_price_fen: 500,
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(reset.state.conversion_price_fen, 500); // exact two-thirds
    assert_eq!(
        reset.state.owned_shares.pending_cohorts[0].shares_deliverable,
        10
    );
    let second = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &reset.state,
        &w9_lending_node(10),
        &CbInstitutionalLendingAction {
            holder_convert_bonds: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(second.state.owned_shares.sellable_shares, 10);
    assert_eq!(
        second.state.owned_shares.pending_cohorts[0].shares_deliverable,
        20
    );
    assert_eq!(
        second.state.owned_shares.pending_cohorts[0].available_date,
        d(12)
    );
    assert!(
        advance_cb_institutional_lending_state(
            &c,
            &terms,
            &second.state,
            &w9_lending_node(15),
            &Default::default()
        )
        .is_err()
    );
}
#[test]
fn w9_k3a_dividend_recall_is_future_and_cash_compensation_is_not_a_second_dividend() {
    let c = resolve(spec(4));
    let terms = CbInstitutionalLendingTerms {
        dividend_triggers_lender_recall: true,
        ..Default::default()
    };
    let borrowed = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &w9_lending_state(),
        &w9_lending_node(8),
        &w9_short(),
    )
    .unwrap();
    let mut n = w9_lending_node(9);
    n.dividend_fen_per_share = 10;
    let t = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &borrowed.state,
        &n,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(t.manufactured_dividends_fen, 100);
    assert_eq!(t.external_cash_received_fen, 0);
    assert_eq!(t.state.borrow_lots[0].recall_deadline, Some(d(10)));
    assert_eq!(t.forced_buyin_shares, 0);
    assert_eq!(t.state.cash.restricted_short_proceeds_fen, 9900);
}
#[test]
fn w9_f11_segregated_compatibility_rejects_short_proceeds_as_cb_funding() {
    let initial = CbSegregatedHedgeState {
        inventory: CbHedgeInventoryState {
            locate_capacity_shares: 100.0,
            ..Default::default()
        },
        cash: Default::default(),
    };
    let config = CbSegregatedHedgeConfig {
        execution: no_fees(),
        initial_short_margin_ratio: 0.0,
        maintenance_margin_ratio: 0.0,
    };
    let orders = vec![CbHedgeSessionOrders {
        date: d(8),
        close_orders: vec![
            CbHedgeOrder::TradeStock { shares: -100.0 },
            CbHedgeOrder::TradeCb { units: 10.0 },
        ],
    }];
    let r = replay_cb_t0_t1_hedge_book_segregated(
        &initial,
        &[bar(8, 10.0, 10.0, 0.0)],
        &orders,
        &config,
    )
    .unwrap();
    assert_eq!(r.final_state.inventory.cb_units, 0.0);
    assert_eq!(r.final_state.cash.restricted_short_proceeds_fen, 100_000);
    assert_eq!(r.blocked_trade_count, 1);
    let mut funded = initial;
    funded.cash.credit_facility_limit_fen = 100_000;
    let r = replay_cb_t0_t1_hedge_book_segregated(
        &funded,
        &[bar(8, 10.0, 10.0, 0.0)],
        &orders,
        &config,
    )
    .unwrap();
    assert_eq!(r.final_state.inventory.cb_units, 10.0);
    assert_eq!(r.final_state.cash.credit_facility_drawn_fen, 100_000);
    assert_eq!(r.final_state.cash.restricted_short_proceeds_fen, 100_000);
}
#[test]
fn w9_k3a_finite_game_matches_independent_short_profit_oracle_and_budget() {
    let c = resolve(spec(1));
    let mut nodes = vec![w9_lending_node(8), w9_lending_node(9)];
    nodes[0].successors = vec![(1, 1.0)];
    nodes[0].borrow_offers[0].maturity_date = d(9);
    nodes[1].stock_bid_fen = 900;
    nodes[1].stock_ask_fen = 900;
    let wait = CbInstitutionalLendingAction {
        action_id: "wait".into(),
        ..Default::default()
    };
    let mut cfg = CbInstitutionalLendingGameConfig {
        terms: Default::default(),
        initial: w9_lending_state(),
        holder_actions: vec![vec![wait.clone(), w9_short()], vec![wait]],
        board_actions: vec![vec![CbLendingBoardAction::Hold]; 2],
        max_actions_per_state: 10,
        max_depth: 8,
    };
    let r = solve_cb_institutional_game_with_securities_lending_and_t1_hedge(
        &c,
        &market(10.0, 0.0, 0.0, 0.0),
        &cfg,
        &nodes,
    )
    .unwrap();
    // Independent complete strategy enumeration: hold = 1000; short = 1000+10*(10-9).
    assert_eq!(r.holder_wealth, 1010.0);
    assert_eq!(r.initial_action.action_id, "short");
    assert_eq!(r.independent_deviation_residual, None);
    cfg.terms.max_explored_states = 1;
    assert!(matches!(
        solve_cb_institutional_game_with_securities_lending_and_t1_hedge(
            &c,
            &market(10.0, 0.0, 0.0, 0.0),
            &cfg,
            &nodes
        ),
        Err(CbPricingError::ResourceLimit(_))
    ));
}
#[test]
fn w9_f10_mixed_old_new_loans_return_only_the_old_vintage_and_preserve_policy_key() {
    let initial = CbHedgeInventoryState {
        short_borrowed_shares: 5.0,
        locate_capacity_shares: 20.0,
        ..Default::default()
    };
    let orders = [CbHedgeSessionOrders {
        date: d(8),
        close_orders: vec![
            CbHedgeOrder::TradeStock { shares: -5.0 },
            CbHedgeOrder::TradeStock { shares: 10.0 },
        ],
    }];
    let t = replay_cb_t0_t1_hedge_book_with_orders(
        &initial,
        &[bar(8, 10.0, 10.0, 0.0)],
        &orders,
        &no_fees(),
    )
    .unwrap();
    assert_eq!(t.final_state.short_borrowed_shares, 5.0);
    assert_eq!(t.final_state.same_day_borrowed_shares, 5.0);
    assert_eq!(t.final_state.locked_today_shares, 5.0);
    let mut old = t.final_state;
    old.same_day_borrowed_shares = 0.0;
    assert_ne!(
        T0T1PolicyStateKey::new(0, 0, &old).unwrap(),
        T0T1PolicyStateKey::new(0, 0, &t.final_state).unwrap()
    );
}

#[test]
fn w9_k3a_default_precedes_election_without_confiscating_broker_cash() {
    let c = resolve(spec(1));
    let terms = CbInstitutionalLendingTerms::default();
    let mut initial = w9_lending_state();
    initial.active_bonds = 1;
    let mut n = w9_lending_node(8);
    n.issuer_default = true;
    n.stock_bid_fen = 0;
    n.stock_ask_fen = 0;
    let t = advance_cb_institutional_lending_state(&c, &terms, &initial, &n, &Default::default())
        .unwrap();
    assert_eq!(t.state.active_bonds, 0);
    assert!(t.state.issuer_defaulted);
    assert_eq!(t.state.cash.free_cash_fen, 104000);
    assert_eq!(t.cash_conservation_residual_fen, 0);
    assert!(
        advance_cb_institutional_lending_state(
            &c,
            &terms,
            &initial,
            &n,
            &CbInstitutionalLendingAction {
                holder_convert_bonds: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
}
#[test]
fn w9_k3a_no_lending_cash_exit_reduces_to_repaired_coupled_game() {
    let c = resolve(spec(1));
    let mut coupled = w8_coupled(&c, &[1], 300.0);
    coupled.holder_blocks[0].conversion_choices.clear();
    let market = market(5.0, 0.0, 0.0, 0.0);
    let base = solve_cb_coupled_institutional_game(&c, &market, &coupled).unwrap();
    let mut initial = w9_lending_state();
    initial.active_bonds = 1;
    initial.cash.free_cash_fen = 0;
    initial.issuer_assets_fen = 30000;
    initial.issuer_cash_fen = 30000;
    let mut nodes = vec![w9_lending_node(8), w9_lending_node(9)];
    nodes[0].successors = vec![(1, 1.0)];
    let cfg = CbInstitutionalLendingGameConfig {
        terms: Default::default(),
        initial,
        holder_actions: vec![
            vec![CbInstitutionalLendingAction {
                action_id: "hold".into(),
                ..Default::default()
            }];
            2
        ],
        board_actions: vec![vec![CbLendingBoardAction::Hold]; 2],
        max_actions_per_state: 1,
        max_depth: 4,
    };
    let actual =
        solve_cb_institutional_game_with_securities_lending_and_t1_hedge(&c, &market, &cfg, &nodes)
            .unwrap();
    assert_eq!(actual.holder_wealth, base.aggregate_holder_wealth);
    assert_eq!(actual.issuer_wealth, 194.0); // a successful cash exit does not destroy equity
}

#[test]
fn w9_coupled_call_seniority_and_inactive_put_are_not_promoted_by_the_fix() {
    let mut s = spec(1);
    s.issuer_calls.push(call(d(9), None));
    let mut p = put(d(9), None);
    p.price = 150.0;
    s.holder_puts.push(p);
    let mut c = resolve(s);
    let mut cfg = w8_coupled(&c, &[1], 300.0);
    cfg.holder_blocks[0].conversion_choices.clear();
    cfg.institutional.initial_state.annual_put = AnnualPutState::DeclarationOpen {
        first: d(8),
        last: d(9),
    };
    cfg.institutional.lawful_decline_call_end_dates = vec![(d(8), d(10))];
    cfg.institutional.call_notice_dates = vec![CbResolvedNoticeDates {
        announcement: d(8),
        last_trade: d(8),
        last_conversion: d(8),
        registration: d(8),
        payment: d(8),
    }];
    let m = market(5.0, 0.0, 0.0, 0.0);
    assert_eq!(
        solve_cb_coupled_institutional_game(&c, &m, &cfg)
            .unwrap()
            .aggregate_holder_wealth,
        100.0
    );
    let mut policy = c.event_book.conflict_policy.clone();
    policy.priority.swap(1, 2);
    c.event_book = ResolvedEventBook::new(c.event_book.events.clone(), policy).unwrap();
    cfg.institutional.initial_state.annual_put = AnnualPutState::Used;
    assert_eq!(
        solve_cb_coupled_institutional_game(&c, &m, &cfg)
            .unwrap()
            .aggregate_holder_wealth,
        100.0
    );
}

#[test]
fn w9_k3a_outside_cb_sales_keep_issuer_principal_and_partial_buyins_keep_loan_debt() {
    let c = resolve(spec(1));
    let mut initial = w9_lending_state();
    initial.active_bonds = 1;
    let terms = CbInstitutionalLendingTerms::default();
    let sold = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &initial,
        &w9_lending_node(8),
        &CbInstitutionalLendingAction {
            sell_cb_bonds: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sold.state.active_bonds, 0);
    assert_eq!(sold.state.external_bonds, 1);
    assert_eq!(sold.cb_bond_conservation_residual, 0);
    let matured = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &sold.state,
        &w9_lending_node(9),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(matured.external_cash_paid_fen, 10600);
    assert_eq!(matured.state.issuer_assets_fen, 89400);
    assert_eq!(matured.cb_bond_conservation_residual, 0);
    let terms = CbInstitutionalLendingTerms {
        initial_short_margin_ratio: 0.0,
        maintenance_margin_ratio: 0.0,
        ..Default::default()
    };
    let mut initial = w9_lending_state();
    initial.cash.free_cash_fen = 0;
    let short = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &initial,
        &w9_lending_node(8),
        &w9_short(),
    )
    .unwrap();
    let mut n = w9_lending_node(9);
    n.stock_bid_fen = 1200;
    n.stock_ask_fen = 1200;
    n.recalls = vec![(short.state.borrow_lots[0].lot_id.clone(), d(9))];
    let t =
        advance_cb_institutional_lending_state(&c, &terms, &short.state, &n, &Default::default())
            .unwrap();
    assert_eq!(t.forced_buyin_shares, 8);
    assert_eq!(t.missed_return_shares, 2);
    assert_eq!(t.state.borrow_lots[0].shares, 2);
    assert_eq!(t.external_cash_paid_fen, 9600);
    assert_eq!(t.cash_conservation_residual_fen, 0);
    assert_eq!(t.loan_conservation_residual, 0);
}

#[test]
fn w9_k3a_contract_minimum_conversion_and_delivery_lag_are_not_overridden() {
    let mut s = spec(4);
    s.conversion.minimum_units = 2.0;
    s.conversion.settlement_lag_days = 2;
    let c = resolve(s);
    let mut initial = w9_lending_state();
    initial.active_bonds = 2;
    let terms = CbInstitutionalLendingTerms {
        conversion_settlement_lag_days: 1,
        ..Default::default()
    };
    assert!(
        advance_cb_institutional_lending_state(
            &c,
            &terms,
            &initial,
            &w9_lending_node(8),
            &CbInstitutionalLendingAction {
                holder_convert_bonds: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
    let t = advance_cb_institutional_lending_state(
        &c,
        &terms,
        &initial,
        &w9_lending_node(8),
        &CbInstitutionalLendingAction {
            holder_convert_bonds: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        t.state.owned_shares.pending_cohorts[0].available_date,
        d(10)
    );
    assert_eq!(
        t.state.owned_shares.pending_cohorts[0].shares_deliverable,
        20
    );
}

fn w10_coupon(end: u8, pay: u8) -> CouponPeriod {
    CouponPeriod {
        start_date: d(2),
        end_date: d(end),
        payment_date: d(pay),
        kind: CouponKind::Fixed { rate: 3.65 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    }
}
#[test]
fn w10_r2_f01_f02_resolved_final_coupon_and_weekend_maturity() {
    let mut sp = spec(2);
    sp.coupons = vec![w10_coupon(10, 10)];
    sp.final_coupon_included_in_redemption = true;
    let c = resolve(sp);
    for outside in [false, true] {
        let mut s = w9_lending_state();
        s.active_bonds = u64::from(!outside);
        s.external_bonds = u64::from(outside);
        s.cash.free_cash_fen = 0;
        let t = advance_cb_institutional_lending_state(
            &c,
            &Default::default(),
            &s,
            &w9_lending_node(10),
            &Default::default(),
        )
        .unwrap();
        assert_eq!(t.state.issuer_cash_fen, 89400);
        assert_eq!(t.state.cash.free_cash_fen, if outside { 0 } else { 10600 });
        assert_eq!(t.cash_conservation_residual_fen, 0);
    }
    let c = resolve(spec(5));
    let mut s = w9_lending_state();
    s.external_bonds = 1;
    s.last_session = Some(d(12));
    let t = advance_cb_institutional_lending_state(
        &c,
        &Default::default(),
        &s,
        &w9_lending_node(15),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(t.state.issuer_cash_fen, 89400);
    assert_eq!(t.state.external_bonds, 0);
}
#[test]
fn w10_r2_f03_f04_sparse_coupon_default_and_due_coupon_recovery() {
    let mut sp = spec(4);
    sp.coupons = vec![w10_coupon(9, 9)];
    let c = resolve(sp.clone());
    let mut s = w9_lending_state();
    s.external_bonds = 1;
    s.last_session = Some(d(8));
    assert!(
        advance_cb_institutional_lending_state(
            &c,
            &Default::default(),
            &s,
            &w9_lending_node(10),
            &Default::default()
        )
        .is_err()
    );
    sp.coupons.clear();
    sp.default_terms.default_date = Some(d(9));
    let c = resolve(sp);
    assert!(
        advance_cb_institutional_lending_state(
            &c,
            &Default::default(),
            &s,
            &w9_lending_node(10),
            &Default::default()
        )
        .is_err()
    );
    let mut sp = spec(4);
    sp.coupons = vec![w10_coupon(8, 8)];
    sp.default_terms.accrued_coupon = true;
    sp.default_terms.default_date = Some(d(8));
    let c = resolve(sp);
    let mut s = w9_lending_state();
    s.active_bonds = 1;
    s.cash.free_cash_fen = 0;
    let mut n = w9_lending_node(8);
    n.stock_bid_fen = 0;
    n.stock_ask_fen = 0;
    let t = advance_cb_institutional_lending_state(
        &c,
        &Default::default(),
        &s,
        &n,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(t.state.cash.free_cash_fen, 4600);
    assert_eq!(t.state.issuer_cash_fen, 95400);
    assert_eq!(t.cash_conservation_residual_fen, 0);
}
#[test]
fn w10_r2_f05_due_vintages_are_sorted_after_current_recalls() {
    let c = resolve(spec(4));
    let mut s = w9_lending_state();
    s.last_session = Some(d(8));
    for (id, mat, rec) in [("overdue", d(9), Some(d(12))), ("later", d(10), None)] {
        s.borrow_lots.push(CbBorrowLot {
            lot_id: id.into(),
            lender_source: CbLenderSource::BrokerInventory,
            shares: 1,
            open_date: d(5),
            earliest_return_date: d(8),
            maturity_date: mat,
            recall_deadline: rec,
            annual_fee_bps: 0,
            restricted_proceeds_fen: 1000,
            margin_collateral_fen: 1000,
        });
    }
    s.cash.restricted_short_proceeds_fen = 2000;
    s.cash.margin_collateral_fen = 2000;
    let mut n = w9_lending_node(9);
    n.session_ask_depth_shares = 1;
    let t = advance_cb_institutional_lending_state(
        &c,
        &Default::default(),
        &s,
        &n,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(t.state.borrow_lots[0].lot_id, "later");
    assert_eq!(
        (
            t.forced_buyin_shares,
            t.missed_return_shares,
            t.loan_conservation_residual
        ),
        (1, 0, 0)
    );
    n.recalls = vec![("later".into(), d(9))];
    let t = advance_cb_institutional_lending_state(
        &c,
        &Default::default(),
        &s,
        &n,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(t.missed_return_shares, 1);
    assert!(t.state.halted_reason.is_some());
}
#[test]
fn w10_r2_f12_f13_external_dividend_and_call_at_maturity() {
    let mut sp = spec(2);
    sp.issuer_calls.push(call(d(10), None));
    let c = resolve(sp);
    let mut s = w9_lending_state();
    s.active_bonds = 1;
    s.cash.free_cash_fen = 0;
    s.owned_shares.sellable_shares = 10;
    let mut n = w9_lending_node(8);
    n.dividend_fen_per_share = 10;
    n.call_eligible = true;
    let mut a = CbInstitutionalLendingAction {
        board: CbLendingBoardAction::Call { deadline: d(11) },
        ..Default::default()
    };
    assert!(advance_cb_institutional_lending_state(&c, &Default::default(), &s, &n, &a).is_err());
    a.board = CbLendingBoardAction::Hold;
    let t = advance_cb_institutional_lending_state(&c, &Default::default(), &s, &n, &a).unwrap();
    assert_eq!(t.state.issuer_cash_fen, 100000);
    assert_eq!(t.external_cash_received_fen, 100);
    s.call_notice_deadline = Some(d(11));
    assert!(
        advance_cb_institutional_lending_state(
            &c,
            &Default::default(),
            &s,
            &w9_lending_node(10),
            &a
        )
        .is_err()
    );
    s.call_notice_deadline = Some(d(10));
    s.call_cash_per_bond_fen = 10000;
    let t = advance_cb_institutional_lending_state(
        &c,
        &Default::default(),
        &s,
        &w9_lending_node(10),
        &a,
    )
    .unwrap();
    assert_eq!(t.state.cash.free_cash_fen, 10000);
}

fn w10_at(day: u8, phase: u16) -> InstitutionalInstant {
    InstitutionalInstant {
        date: d(day),
        phase,
        sequence: 0,
    }
}
fn w10_ratio(n: u128, d: u128) -> ExactRatio {
    ExactRatio {
        numerator: n,
        denominator: d,
    }
}
fn w10_cb_config() -> CbMultiBlockLendingGameConfig {
    let history = CbResetHistoryPolicy {
        call: CounterRestart::PreserveContemporaneousComparisons,
        put: CounterRestart::PreserveContemporaneousComparisons,
        reset: CounterRestart::PreserveContemporaneousComparisons,
    };
    CbMultiBlockLendingGameConfig {
        lending: CbInstitutionalLendingTerms::default(),
        legal: CbLendingLegalTermsV10 {
            issuance_regime: CbIssuanceRegime::Public,
            conversion_eligible_from: d(8),
            converted_stock_transferable_from: d(8),
            history_policy: history,
            adjustment_history_policy: history,
            call_notice_schedules: vec![],
            application_order: CbSameDayApplicationOrderV10::TradeConvertPut,
            reset_meeting_schedules: vec![],
            put_declaration_windows: vec![],
            par_floor_fen: None,
        },
        initial: CbMultiBlockLendingState {
            bonus_entitlements: vec![],
            issuer: CbIssuerLedgerV10 {
                cash_fen: 100000,
                assets_including_cash_fen: 100000,
                original_equity_shares: 10,
                issued_conversion_shares: 0,
                external_registered_shares: 10,
                external_bonds: 0,
                issued_bonds: 0,
                retired_bonds: 0,
                principal_per_live_bond_fen: 10000,
                conversion_price_fen: 1000,
                defaulted: false,
            },
            holders: vec![CbLendingHolderBlockV10 {
                block_id: "H".into(),
                registry_account_id: "account-H".into(),
                beneficial_owner_id: "owner-H".into(),
                active_bonds: 0,
                cash: CbLendingCashAccounts {
                    free_cash_fen: 100000,
                    ..Default::default()
                },
                registered_lots: vec![],
                loans: vec![],
                annual_put: AnnualPutState::NotTriggered,
            }],
            conversions: vec![],
            cash_claims: vec![],
            rights: vec![],
            legal: CbLendingLegalStateV10 {
                histories: Default::default(),
                averages: vec![],
                audited_bps_fen: None,
                noncall_through: None,
                nonreset_through: None,
                call_decision_due: false,
                reset_decision_due: false,
                call_notice: None,
                call_cash_per_bond_fen: None,
                pending_meeting: None,
                processed_event_ids: vec![],
            },
            last_exchange_session: None,
            last_processed: None,
        },
        corporate_actions: vec![],
        coupon_records: vec![],
        loan_corporate_rules: vec![],
        max_actions_per_stage: 16,
        max_depth: 64,
    }
}
fn w10_cb_node(day: u8) -> CbMultiBlockLendingNode {
    CbMultiBlockLendingNode {
        execution: w9_lending_node(day),
        observation: None,
        audited_bps_update_fen: None,
        cash_account_gross_growth: w10_ratio(1, 1),
        issuer_noncash_asset_gross_growth: w10_ratio(1, 1),
        stages: vec![],
    }
}
fn w10_trade(id: &str, order: CbInstitutionalLendingAction) -> CbMultiBlockLendingAction {
    CbMultiBlockLendingAction::Trade {
        block_id: id.into(),
        order,
        repay_credit_fen: 0,
    }
}
fn w10_zero(t: &CbMultiBlockLendingTransition) {
    assert_eq!(
        (
            t.cash_residual_fen,
            t.title_residual.numerator,
            t.loan_residual.numerator,
            t.bond_residual
        ),
        (0, 0, 0, 0)
    );
}
fn w10_registered(q: u64) -> CbRegisteredShareLotV10 {
    CbRegisteredShareLotV10 {
        lot_id: "initial-stock".into(),
        shares: q,
        registered_at: w10_at(5, 0),
        sale_eligible_date: d(8),
        return_eligible_date: d(8),
    }
}
fn w10_corporate(action: CorporateAction, day: u8) -> CbCorporateActionScheduleV10 {
    CbCorporateActionScheduleV10 {
        source_id: action.source_id().into(),
        action,
        record_at: w10_at(day, 0),
        effective_at: w10_at(day, 0),
        cash_payment_at: w10_at(day, 0),
        stock_registration_at: w10_at(day, 0),
        rights_election_deadline: None,
        pending_entitlement: CbPendingCorporateEntitlementV10::ContractualPendingOwnersIncluded,
        fractional_share_cash_price_fen: None,
    }
}
#[test]
fn lending_rejects_unrepresented_repayments_before_trading() {
    let mut state = w9_lending_state();
    state.active_bonds = 1;
    for fraction in [0.25, 1.] {
        let mut sp = spec(4);
        sp.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(10),
                fraction,
                source_id: "amortization".into(),
            });
        let c = resolve(sp);
        let mut cfg = w10_cb_config();
        cfg.initial.issuer.issued_bonds = 1;
        cfg.initial.holders[0].active_bonds = 1;
        for day in [8, 10, 12] {
            assert!(
                advance_cb_multi_block_lending_state(
                    &c,
                    &cfg,
                    &cfg.initial,
                    &w10_cb_node(day),
                    &[],
                )
                .is_err()
            );
            assert!(matches!(
                advance_cb_institutional_lending_state(
                    &c,
                    &cfg.lending,
                    &state,
                    &w9_lending_node(day),
                    &Default::default(),
                ),
                Err(CbPricingError::UnsupportedClause(_))
            ));
        }
        cfg.corporate_actions
            .push(w10_corporate(c.spec.spec.corporate_actions[0].clone(), 10));
        let paid =
            advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(10), &[])
                .unwrap();
        w10_zero(&paid);
        assert_eq!(
            paid.state.holders[0].cash.free_cash_fen,
            if fraction == 1. { 110000 } else { 102500 }
        );
        assert_eq!(paid.state.holders[0].active_bonds, u64::from(fraction < 1.));
        let settled =
            advance_cb_multi_block_lending_state(&c, &cfg, &paid.state, &w10_cb_node(12), &[])
                .unwrap();
        w10_zero(&settled);
        assert_eq!(
            settled.state.holders[0].cash.free_cash_fen,
            if fraction == 1. { 110000 } else { 110450 }
        );
    }
}

#[test]
fn lending_exercise_cash_tracks_previously_repaid_principal() {
    for (fraction, principal, quote, call_fen, put_fen) in [
        (0.25, 7500, 80., 6000, 9000),
        (0.30, 7000, 90., 6300, 8400),
        (0.80, 2000, 80., 1600, 2400),
    ] {
        let mut sp = spec(4);
        sp.corporate_actions
            .push(CorporateAction::PartialRedemption {
                effective_date: d(9),
                fraction,
                source_id: "amortization".into(),
            });
        sp.issuer_calls
            .push(common::issuer_call(d(11), d(11), quote, false, None));
        sp.holder_puts
            .push(common::holder_put(d(11), d(11), 120., false, None));
        let c = try_roll_cb_lifecycle(&resolve(sp), 2, None)
            .unwrap()
            .contract;
        let mut state = w9_lending_state();
        state.active_bonds = 1;
        state.cash.free_cash_fen = 0;
        let mut node = w9_lending_node(11);
        node.call_eligible = true;
        node.put_eligible = true;
        let advance = |action| {
            advance_cb_institutional_lending_state(&c, &Default::default(), &state, &node, &action)
                .unwrap()
                .state
        };
        let maturity = advance_cb_institutional_lending_state(
            &c,
            &Default::default(),
            &state,
            &w9_lending_node(12),
            &Default::default(),
        )
        .unwrap();
        assert_eq!(maturity.state.cash.free_cash_fen, principal * 106 / 100);
        let call = advance(CbInstitutionalLendingAction {
            board: CbLendingBoardAction::Call { deadline: d(12) },
            ..Default::default()
        });
        let put = advance(CbInstitutionalLendingAction {
            holder_put_bonds: 1,
            ..Default::default()
        });
        assert_eq!(
            (call.call_cash_per_bond_fen, put.cash.free_cash_fen),
            (call_fen, put_fen)
        );
        let mut cfg = w10_cb_config();
        cfg.initial.issuer.issued_bonds = 1;
        cfg.initial.issuer.principal_per_live_bond_fen = principal;
        cfg.initial.holders[0].active_bonds = 1;
        cfg.initial.holders[0].cash.free_cash_fen = 0;
        cfg.legal.call_notice_schedules.push(CbCallScheduleV10 {
            dates: CbResolvedNoticeDates {
                announcement: d(11),
                last_trade: d(11),
                last_conversion: d(11),
                registration: d(11),
                payment: d(12),
            },
            redemption_date: d(12),
        });
        let mut full_node = w10_cb_node(11);
        full_node.execution = node;
        let full = |action| {
            advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &full_node, &[action])
                .unwrap()
                .state
        };
        let call = full(CbMultiBlockLendingAction::Board(
            CbInstitutionalBoardAction::AnnounceCall { schedule_index: 0 },
        ));
        let put = full(CbMultiBlockLendingAction::Exercise {
            block_id: "H".into(),
            convert_bonds: 0,
            put_bonds: 1,
        });
        assert_eq!(
            (
                call.legal.call_cash_per_bond_fen,
                put.holders[0].cash.free_cash_fen
            ),
            (Some(call_fen), put_fen)
        );
    }
}

#[test]
fn lending_coupon_rounding_agrees_per_account_in_both_ledgers() {
    let mut sp = spec(4);
    let mut coupon = w10_coupon(8, 8);
    // At 0.6 fen per bond, one bond and two bonds each pay one fen.
    coupon.kind = CouponKind::Fixed {
        rate: 0.006 * 365. / 600.,
    };
    sp.coupons.push(coupon);
    for default in [false, true] {
        sp.default_terms.accrued_coupon = true;
        sp.default_terms.default_date = default.then_some(d(8));
        let c = resolve(sp.clone());
        let mut node = w10_cb_node(8);
        if default {
            node.execution.stock_bid_fen = 0;
            node.execution.stock_ask_fen = 0;
        }
        let recovery = if default { 4000 } else { 0 };
        for outside in [1, 2] {
            let mut cfg = w10_cb_config();
            cfg.initial.issuer.issued_bonds = 1 + outside;
            cfg.initial.issuer.external_bonds = outside;
            cfg.initial.holders[0].active_bonds = 1;
            let full =
                advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &node, &[]).unwrap();
            w10_zero(&full);
            assert_eq!(full.state.holders[0].cash.free_cash_fen, 100001 + recovery);
            assert_eq!(
                full.state.issuer.cash_fen,
                99998 - recovery * u128::from(1 + outside)
            );
            let mut state = w9_lending_state();
            state.active_bonds = 1;
            state.external_bonds = outside;
            let tx = advance_cb_institutional_lending_state(
                &c,
                &cfg.lending,
                &state,
                &node.execution,
                &Default::default(),
            )
            .unwrap();
            assert_eq!(tx.state.cash, full.state.holders[0].cash);
            assert_eq!(tx.state.issuer_cash_fen, full.state.issuer.cash_fen);
            assert_eq!(tx.cash_conservation_residual_fen, 0);
        }
    }
}

#[test]
fn lending_call_requires_a_resolved_right_even_with_an_eligible_node() {
    let mut sp = spec(4);
    let mut window = call(d(11), None);
    window.hard_protection_until = Some(d(9));
    sp.issuer_calls.push(window);
    let c = resolve(sp);
    for day in [9, 10] {
        let mut cfg = w10_cb_config();
        cfg.legal.call_notice_schedules.push(CbCallScheduleV10 {
            dates: CbResolvedNoticeDates {
                announcement: d(day),
                last_trade: d(10),
                last_conversion: d(10),
                registration: d(10),
                payment: d(11),
            },
            redemption_date: d(11),
        });
        let mut n = w10_cb_node(day);
        n.execution.call_eligible = true;
        let expected = c
            .events_on(d(day))
            .iter()
            .any(|e| matches!(e.kind, EventKind::IssuerCall { .. }));
        assert_eq!(expected, day == 10);
        let action = CbInstitutionalLendingAction {
            board: CbLendingBoardAction::Call { deadline: d(11) },
            ..Default::default()
        };
        let single = advance_cb_institutional_lending_state(
            &c,
            &cfg.lending,
            &w9_lending_state(),
            &n.execution,
            &action,
        );
        let full = advance_cb_multi_block_lending_state(
            &c,
            &cfg,
            &cfg.initial,
            &n,
            &[CbMultiBlockLendingAction::Board(
                CbInstitutionalBoardAction::AnnounceCall { schedule_index: 0 },
            )],
        );
        assert_eq!((single.is_ok(), full.is_ok()), (expected, expected));
    }
}

#[test]
fn w10_k3a_one_block_reduction_and_immutable_input() {
    let c = resolve(spec(4));
    let cfg = w10_cb_config();
    let a = w9_short();
    let old = advance_cb_institutional_lending_state(
        &c,
        &cfg.lending,
        &w9_lending_state(),
        &w9_lending_node(8),
        &a,
    )
    .unwrap();
    let t = advance_cb_multi_block_lending_state(
        &c,
        &cfg,
        &cfg.initial,
        &w10_cb_node(8),
        &[w10_trade("H", a)],
    )
    .unwrap();
    w10_zero(&t);
    assert_eq!(t.state.holders[0].cash, old.state.cash);
    assert_eq!(t.state.issuer.cash_fen, old.state.issuer_cash_fen);
    assert_eq!(t.state.holders[0].loans[0].shares_due.numerator, 10);
    assert!(cfg.initial.holders[0].loans.is_empty());
}
#[test]
fn w10_k3a_shared_locates_depth_and_outside_bond_inventory() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    let mut h = cfg.initial.holders[0].clone();
    h.block_id = "J".into();
    h.registry_account_id = "J".into();
    h.beneficial_owner_id = "J".into();
    cfg.initial.holders.push(h);
    let mut n = w10_cb_node(8);
    n.execution.session_locate_supply_shares = 10;
    let short = |q| CbInstitutionalLendingAction {
        short_sell_new_shares: q,
        ..w9_short()
    };
    let bad = [w10_trade("H", short(6)), w10_trade("J", short(6))];
    assert!(advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &bad).is_err());
    let actions = [w10_trade("H", short(6)), w10_trade("J", short(4))];
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &actions).unwrap();
    w10_zero(&t);
    assert_eq!(
        t.state
            .holders
            .iter()
            .flat_map(|h| &h.loans)
            .map(|l| l.shares_due.numerator)
            .sum::<u128>(),
        10
    );
    cfg.initial.holders.reverse();
    let perm = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &actions).unwrap();
    assert_eq!(format!("{:?}", t.state), format!("{:?}", perm.state));
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.issuer.external_bonds = 1;
    let buy = CbInstitutionalLendingAction {
        buy_cb_bonds: 1,
        ..Default::default()
    };
    assert!(
        advance_cb_multi_block_lending_state(
            &c,
            &cfg,
            &cfg.initial,
            &n,
            &[w10_trade("H", buy.clone()), w10_trade("J", buy)]
        )
        .is_err()
    );
}
#[test]
fn w10_k3a_issuer_dividend_and_manufactured_payment_are_separate() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.external_registered_shares = 0;
    cfg.initial.holders[0]
        .registered_lots
        .push(w10_registered(10));
    cfg.initial.holders[0].cash.free_cash_fen = 0;
    cfg.corporate_actions.push(w10_corporate(
        CorporateAction::Dividend {
            ex_date: d(8),
            amount_per_share: 0.1,
            source_id: "D".into(),
        },
        8,
    ));
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    w10_zero(&t);
    assert_eq!(
        (
            t.state.issuer.cash_fen,
            t.state.holders[0].cash.free_cash_fen
        ),
        (99900, 100)
    );
    assert_eq!(t.state.issuer.assets_including_cash_fen, 99900);
    let h = &mut cfg.initial.holders[0];
    h.cash.restricted_short_proceeds_fen = 4000;
    h.loans.push(CbStockLoanV10 {
        lot_id: "old".into(),
        lender_source: CbLenderSource::BrokerInventory,
        shares_due: w10_ratio(4, 1),
        open_date: d(4),
        earliest_return_date: d(5),
        maturity_date: d(12),
        recall_deadline: None,
        annual_fee_bps: 0,
        restricted_proceeds_fen: 4000,
        margin_collateral_fen: 0,
    });
    cfg.lending.maintenance_margin_ratio = 0.0;
    cfg.loan_corporate_rules.push(CbLoanCorporateRuleV10 {
        event_id: "D".into(),
        lender_source: CbLenderSource::BrokerInventory,
        settlement: CbLoanCorporateSettlementV10::CashCompensation {
            per_old_share_fen: w10_ratio(10, 1),
            payment_at: w10_at(8, 0),
        },
    });
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    w10_zero(&t);
    assert_eq!(t.state.holders[0].cash.restricted_short_proceeds_fen, 3960);
    assert_eq!(t.state.issuer.cash_fen, 99900);
}
#[test]
fn w10_k3a_split_cohort_and_loan_units_are_not_re_elected() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.lending.conversion_settlement_lag_days = 2;
    cfg.initial.issuer.conversion_price_fen = 3000;
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    let t = advance_cb_multi_block_lending_state(
        &c,
        &cfg,
        &cfg.initial,
        &w10_cb_node(8),
        &[CbMultiBlockLendingAction::Exercise {
            block_id: "H".into(),
            convert_bonds: 1,
            put_bonds: 0,
        }],
    )
    .unwrap();
    assert_eq!(t.state.conversions[0].shares_entitled.numerator, 3);
    assert_eq!(t.state.cash_claims[0].amount_fen, 1000);
    cfg.corporate_actions.push(w10_corporate(
        CorporateAction::BonusOrSplit {
            effective_date: d(9),
            factor: 2.0,
            source_id: "split".into(),
        },
        9,
    ));
    let u = advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(9), &[]).unwrap();
    w10_zero(&u);
    assert_eq!(u.state.conversions[0].shares_entitled.numerator, 6);
    assert_eq!(u.state.conversions[0].election_strike_fen, 1500);
    assert_eq!(u.state.cash_claims[0].amount_fen, 1000);
    let mut state = u.state;
    state.issuer.conversion_price_fen = 1000;
    let v = advance_cb_multi_block_lending_state(&c, &cfg, &state, &w10_cb_node(10), &[]).unwrap();
    assert_eq!(v.state.holders[0].registered_lots[0].shares, 6);
    assert_eq!(v.state.holders[0].cash.free_cash_fen, 101000);
    w10_zero(&v);
}
#[test]
fn w10_k3a_split_borrow_and_fractional_cash_boundaries() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.lending.maintenance_margin_ratio = 0.0;
    let mut short = w9_short();
    short.short_sell_new_shares = 4;
    let first = advance_cb_multi_block_lending_state(
        &c,
        &cfg,
        &cfg.initial,
        &w10_cb_node(8),
        &[w10_trade("H", short)],
    )
    .unwrap();
    cfg.corporate_actions.push(w10_corporate(
        CorporateAction::BonusOrSplit {
            effective_date: d(9),
            factor: 2.0,
            source_id: "s".into(),
        },
        9,
    ));
    cfg.loan_corporate_rules.push(CbLoanCorporateRuleV10 {
        event_id: "s".into(),
        lender_source: CbLenderSource::BrokerInventory,
        settlement: CbLoanCorporateSettlementV10::AdjustStockObligation,
    });
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &first.state, &w10_cb_node(9), &[]).unwrap();
    assert_eq!(t.state.holders[0].loans[0].shares_due.numerator, 8);
    assert_eq!(t.state.holders[0].loans[0].margin_collateral_fen, 4000);
    w10_zero(&t);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.conversion_price_fen = 900;
    cfg.initial.issuer.external_registered_shares = 7;
    cfg.initial.holders[0]
        .registered_lots
        .push(w10_registered(3));
    let mut action = w10_corporate(
        CorporateAction::BonusOrSplit {
            effective_date: d(8),
            factor: 1.5,
            source_id: "odd".into(),
        },
        8,
    );
    cfg.corporate_actions.push(action.clone());
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).is_err()
    );
    action.fractional_share_cash_price_fen = Some(1000);
    cfg.corporate_actions[0] = action;
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    assert_eq!(t.state.holders[0].registered_lots[0].shares, 4);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 100500);
    w10_zero(&t);
}
fn w10_verify_config() -> InstitutionalDeviationConfig {
    InstitutionalDeviationConfig {
        scope: DeviationScope::RootAndAllFeasibleSubgames,
        epsilon_cny: 1e-8,
        max_histories: 10000,
        max_action_evaluations: 10000,
        max_depth: 64,
    }
}
#[test]
fn w10_k3a_solver_and_frozen_policy_verifier_find_full_strategy_gain() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.original_equity_shares = 100;
    cfg.initial.issuer.external_registered_shares = 100;
    let mut root = w10_cb_node(8);
    root.execution.stock_bid_fen = 100;
    root.execution.stock_ask_fen = 100;
    root.execution.successors = vec![(1, 1.0)];
    root.stages = vec![CbLendingStageV10 {
        actor: InstitutionalActor::CbHolder("H".into()),
        actions: vec![
            ("stay".into(), w10_trade("H", Default::default())),
            (
                "enter".into(),
                w10_trade(
                    "H",
                    CbInstitutionalLendingAction {
                        buy_stock_shares: 1,
                        ..Default::default()
                    },
                ),
            ),
        ],
    }];
    let mut tail = w10_cb_node(9);
    tail.execution.stock_bid_fen = 500;
    tail.execution.stock_ask_fen = 500;
    tail.stages = vec![CbLendingStageV10 {
        actor: InstitutionalActor::CbHolder("H".into()),
        actions: vec![
            ("keep".into(), w10_trade("H", Default::default())),
            (
                "sell".into(),
                w10_trade(
                    "H",
                    CbInstitutionalLendingAction {
                        sell_owned_shares: 1,
                        ..Default::default()
                    },
                ),
            ),
        ],
    }];
    let nodes = [root, tail];
    let m = market(1.0, 0.0, 0.0, 0.0);
    let report =
        solve_cb_multi_block_lending_and_corporate_action_game(&c, &m, &cfg, &nodes).unwrap();
    assert!(report.independent_deviation_residual.is_none());
    assert!(
        (report.actor_values_cny[&InstitutionalActor::CbHolder("H".into())] - 1004.0).abs() < 1e-8
    );
    let verify = |policy: &FrozenInstitutionalPolicy, budget: &InstitutionalDeviationConfig| {
        verify_cb_institutional_lending_equilibrium_deviation(
            &c,
            &m,
            CbLendingDeviationProblem::MultiBlock {
                config: &cfg,
                nodes: &nodes,
                policy,
            },
            budget,
        )
        .unwrap()
    };
    assert_eq!(
        verify(&report.policy, &w10_verify_config()).epsilon_equilibrium,
        Some(true)
    );
    let mut corrupt = report.policy.clone();
    corrupt
        .decisions
        .iter_mut()
        .find(|d| d.node == 0)
        .unwrap()
        .action_id = "stay".into();
    let v = verify(&corrupt, &w10_verify_config());
    let gain = v
        .actors
        .iter()
        .find(|a| a.actor == InstitutionalActor::CbHolder("H".into()))
        .unwrap()
        .root_gain
        .as_ref()
        .unwrap();
    assert!(gain.lower_cny <= 4.0 && gain.upper_cny >= 4.0);
    assert_eq!(v.epsilon_equilibrium, Some(false));
    corrupt.decisions.pop();
    assert!(matches!(
        verify(&corrupt, &w10_verify_config()).coverage,
        DeviationCoverage::Incomplete { .. }
    ));
    let mut tiny = w10_verify_config();
    tiny.max_histories = 1;
    assert!(matches!(
        verify(&report.policy, &tiny).coverage,
        DeviationCoverage::Incomplete { .. }
    ));
}
#[test]
fn w10_k3a_exact_boundaries_and_incomplete_tails() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    let mut n = w10_cb_node(8);
    n.cash_account_gross_growth = w10_ratio(1, 0);
    assert!(advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[]).is_err());
    n.cash_account_gross_growth = w10_ratio(1, 1);
    cfg.initial.issuer.original_equity_shares = (1u64 << 53) + 3;
    cfg.initial.issuer.external_registered_shares = cfg.initial.issuer.original_equity_shares;
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[]).unwrap();
    w10_zero(&t);
    assert_eq!(t.state.issuer.original_equity_shares, (1u64 << 53) + 3);
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    let m = market(10.0, 0.0, 0.0, 0.0);
    assert!(
        solve_cb_multi_block_lending_and_corporate_action_game(&c, &m, &cfg, &[n.clone()]).is_err()
    );
    let v = verify_cb_institutional_lending_equilibrium_deviation(
        &c,
        &m,
        CbLendingDeviationProblem::MultiBlock {
            config: &cfg,
            nodes: &[n],
            policy: &FrozenInstitutionalPolicy { decisions: vec![] },
        },
        &w10_verify_config(),
    )
    .unwrap();
    assert!(matches!(v.coverage, DeviationCoverage::Incomplete { .. }));
    assert_eq!(v.epsilon_equilibrium, None);
}

#[test]
fn w10_k3a_frozen_opponents_root_two_offpath_issuer_one() {
    let mut sp = spec(4);
    sp.face_per_unit = 3.0;
    sp.conversion.initial_price = 3.0;
    sp.conversion.initial_ratio = 1.0;
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.original_equity_shares = 1;
    cfg.initial.issuer.external_registered_shares = 1;
    cfg.initial.issuer.cash_fen = 400;
    cfg.initial.issuer.assets_including_cash_fen = 400;
    cfg.initial.issuer.principal_per_live_bond_fen = 300;
    cfg.initial.issuer.conversion_price_fen = 300;
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.initial.holders[0].cash.free_cash_fen = 0;
    cfg.legal.reset_meeting_schedules = vec![CbResetMeetingScheduleV10 {
        proposal_date: d(8),
        record_at: w10_at(8, 3),
        recusal_at: w10_at(8, 3),
        meeting_at: w10_at(9, 3),
    }];
    let exercise = |q| CbMultiBlockLendingAction::Exercise {
        block_id: "H".into(),
        convert_bonds: q,
        put_bonds: 0,
    };
    let mut root = w10_cb_node(8);
    root.execution.stock_bid_fen = 100;
    root.execution.stock_ask_fen = 100;
    root.execution.reset_eligible = true;
    root.execution.other_attending_shares = 1;
    root.execution.other_yes_shares = 1;
    root.execution.successors = vec![(1, 1.0)];
    root.stages = vec![
        CbLendingStageV10 {
            actor: InstitutionalActor::CbHolder("H".into()),
            actions: vec![("stay".into(), exercise(1)), ("enter".into(), exercise(0))],
        },
        CbLendingStageV10 {
            actor: InstitutionalActor::CbIssuer,
            actions: vec![
                (
                    "punish".into(),
                    CbMultiBlockLendingAction::Board(CbInstitutionalBoardAction::Continue),
                ),
                (
                    "accept".into(),
                    CbMultiBlockLendingAction::Board(
                        CbInstitutionalBoardAction::ProposeFixedReset {
                            meeting: d(9),
                            strike_ticks: 10u64
                                .pow(u32::from(c.spec.spec.conversion_settlement.price_decimals)),
                        },
                    ),
                ),
            ],
        },
    ];
    let mut middle = w10_cb_node(9);
    middle.execution.stock_bid_fen = 100;
    middle.execution.stock_ask_fen = 100;
    middle.execution.successors = vec![(2, 1.0)];
    let mut election = w10_cb_node(10);
    election.execution.stock_bid_fen = 100;
    election.execution.stock_ask_fen = 100;
    election.execution.successors = vec![(3, 1.0)];
    election.stages = vec![CbLendingStageV10 {
        actor: InstitutionalActor::CbHolder("H".into()),
        actions: vec![
            ("convert".into(), exercise(1)),
            ("already-converted".into(), exercise(0)),
        ],
    }];
    let mut tail = w10_cb_node(11);
    tail.execution.stock_bid_fen = 100;
    tail.execution.stock_ask_fen = 100;
    let nodes = [root, middle, election, tail];
    let m = market(1.0, 0.0, 0.0, 0.0);
    // Explicitly eliminate the voluntary unvalued tail by mandatory final election.
    // A separate close makes registration and payoff tails branch complete.
    let mut c = c;
    let mut events = c.event_book.events.clone();
    let mut mandatory = events
        .iter()
        .find(|e| matches!(e.kind, EventKind::Redemption))
        .unwrap()
        .clone();
    mandatory.date = d(10);
    mandatory.kind = EventKind::MandatoryConversion;
    mandatory.cash_amount = 0.0;
    events.push(mandatory);
    c.event_book = ResolvedEventBook::new(events, c.event_book.conflict_policy.clone()).unwrap();
    let report =
        solve_cb_multi_block_lending_and_corporate_action_game(&c, &m, &cfg, &nodes).unwrap();
    let mut policy = report.policy;
    for decision in &mut policy.decisions {
        if decision.node == 0 && decision.stage == 0 {
            decision.action_id = "stay".into();
        }
        if decision.node == 0 && decision.stage == 1 {
            decision.action_id = "accept".into();
        }
    }
    let v = verify_cb_institutional_lending_equilibrium_deviation(
        &c,
        &m,
        CbLendingDeviationProblem::MultiBlock {
            config: &cfg,
            nodes: &nodes,
            policy: &policy,
        },
        &w10_verify_config(),
    )
    .unwrap();
    assert!(matches!(v.coverage, DeviationCoverage::Complete));
    let holder = v
        .actors
        .iter()
        .find(|x| x.actor == InstitutionalActor::CbHolder("H".into()))
        .unwrap();
    let issuer = v
        .actors
        .iter()
        .find(|x| x.actor == InstitutionalActor::CbIssuer)
        .unwrap();
    let h = holder.root_gain.as_ref().unwrap();
    let i = issuer.maximum_subgame_gain.as_ref().unwrap();
    assert!(h.lower_cny <= 2.0 && h.upper_cny >= 2.0, "{h:?}");
    assert!(i.lower_cny <= 1.0 && i.upper_cny >= 1.0, "{i:?}");
    assert!(issuer.root_gain.as_ref().unwrap().upper_cny < 1e-8);
    assert_eq!(v.epsilon_equilibrium, Some(false));
}
#[test]
fn w10_k3a_deviation_changes_whole_remaining_strategy_not_one_action() {
    let c = resolve(spec(4));
    let cfg = w10_cb_config();
    let mut root = w10_cb_node(8);
    root.execution.stock_bid_fen = 100;
    root.execution.stock_ask_fen = 100;
    root.execution.successors = vec![(1, 1.0)];
    root.stages = vec![CbLendingStageV10 {
        actor: InstitutionalActor::CbHolder("H".into()),
        actions: vec![
            ("stay".into(), w10_trade("H", Default::default())),
            (
                "enter".into(),
                w10_trade(
                    "H",
                    CbInstitutionalLendingAction {
                        buy_stock_shares: 1,
                        ..Default::default()
                    },
                ),
            ),
        ],
    }];
    let mut middle = w10_cb_node(9);
    middle.execution.stock_bid_fen = 500;
    middle.execution.stock_ask_fen = 500;
    middle.execution.successors = vec![(2, 1.0)];
    middle.stages = vec![CbLendingStageV10 {
        actor: InstitutionalActor::CbHolder("H".into()),
        actions: vec![
            ("exit".into(), w10_trade("H", Default::default())),
            (
                "collect".into(),
                w10_trade(
                    "H",
                    CbInstitutionalLendingAction {
                        sell_owned_shares: 1,
                        ..Default::default()
                    },
                ),
            ),
        ],
    }];
    let mut tail = w10_cb_node(10);
    tail.execution.stock_bid_fen = 0;
    tail.execution.stock_ask_fen = 0;
    let nodes = [root, middle, tail];
    let m = market(1.0, 0.0, 0.0, 0.0);
    let mut p = solve_cb_multi_block_lending_and_corporate_action_game(&c, &m, &cfg, &nodes)
        .unwrap()
        .policy;
    for x in &mut p.decisions {
        x.action_id = if x.node == 0 { "stay" } else { "exit" }.into();
    }
    let mut budget = w10_verify_config();
    budget.scope = DeviationScope::RootOnly;
    let v = verify_cb_institutional_lending_equilibrium_deviation(
        &c,
        &m,
        CbLendingDeviationProblem::MultiBlock {
            config: &cfg,
            nodes: &nodes,
            policy: &p,
        },
        &budget,
    )
    .unwrap();
    let h = v
        .actors
        .iter()
        .find(|h| h.actor == InstitutionalActor::CbHolder("H".into()))
        .unwrap();
    let gain = h.root_gain.as_ref().unwrap();
    assert!(gain.lower_cny <= 4.0 && gain.upper_cny >= 4.0);
    assert_eq!(h.witness.as_ref().unwrap().changed_decisions.len(), 2);
}
#[test]
fn w10_k3a_wave9_history_adapter_verifies_without_resolving_opponents() {
    let c = resolve(spec(4));
    let cfg = CbInstitutionalLendingGameConfig {
        terms: Default::default(),
        initial: w9_lending_state(),
        holder_actions: vec![vec![CbInstitutionalLendingAction {
            action_id: "hold".into(),
            ..Default::default()
        }]],
        board_actions: vec![vec![CbLendingBoardAction::Hold]],
        max_actions_per_state: 2,
        max_depth: 8,
    };
    let nodes = [w9_lending_node(8)];
    let m = market(10.0, 0.0, 0.0, 0.0);
    let p = solve_cb_institutional_game_with_securities_lending_and_t1_hedge(&c, &m, &cfg, &nodes)
        .unwrap();
    let v = verify_cb_institutional_lending_equilibrium_deviation(
        &c,
        &m,
        CbLendingDeviationProblem::Wave9 {
            config: &cfg,
            nodes: &nodes,
            policy: &p.policy,
        },
        &w10_verify_config(),
    )
    .unwrap();
    assert_eq!(v.epsilon_equilibrium, Some(true));
    let v = verify_cb_institutional_lending_equilibrium_deviation(
        &c,
        &m,
        CbLendingDeviationProblem::Wave9 {
            config: &cfg,
            nodes: &nodes,
            policy: &[],
        },
        &w10_verify_config(),
    )
    .unwrap();
    assert!(matches!(v.coverage, DeviationCoverage::Incomplete { .. }));
}

#[test]
fn lending_locks_election_principal_and_only_links_earned_cash() {
    // Two conversions settle after a half repayment. The third bond is put today.
    for (strike, recorded, remainder, interest, put_cash) in [
        (1000, false, 0, 1200, 10600),
        (1600, false, 800, 1200, 10600),
        (1000, true, 0, 0, 10000),
    ] {
        let mut s = spec(4);
        s.conversion.initial_price = strike as f64 / 100.;
        s.conversion.initial_ratio = 100. / s.conversion.initial_price;
        s.conversion_settlement.accrued_interest_on_conversion = true;
        s.coupons.push(w10_coupon(12, 12));
        s.holder_puts
            .push(common::holder_put(d(8), d(8), 100., true, None));
        let repayment = CorporateAction::PartialRedemption {
            effective_date: d(9),
            fraction: 0.5,
            source_id: "half".into(),
        };
        s.corporate_actions.push(repayment.clone());
        let c = resolve(s);
        let mut cfg = w10_cb_config();
        cfg.initial.issuer.issued_bonds = 3;
        cfg.initial.issuer.conversion_price_fen = strike;
        cfg.initial.holders[0].active_bonds = 3;
        cfg.initial.holders[0].cash.free_cash_fen = 0;
        cfg.lending.conversion_settlement_lag_days = 1;
        cfg.corporate_actions.push(w10_corporate(repayment, 9));
        if recorded {
            cfg.coupon_records.push(CbCouponRecordV10 {
                coupon_index: 0,
                record_at: w10_at(8, 0),
            });
        }
        let mut node = w10_cb_node(8);
        node.execution.put_eligible = true;
        let actions = [CbMultiBlockLendingAction::Exercise {
            block_id: "H".into(),
            convert_bonds: 2,
            put_bonds: 1,
        }];
        let t =
            advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &node, &actions).unwrap();
        w10_zero(&t);
        assert_eq!(t.state.holders[0].cash.free_cash_fen, put_cash);
        let cohort = &t.state.conversions[0];
        assert_eq!(cohort.owner, "H");
        assert_eq!(cohort.election_principal_fen, 20000);
        assert_eq!(
            cohort.cash_claim_ids.len(),
            usize::from(remainder > 0) + usize::from(interest > 0)
        );
        for claim in &t.state.cash_claims {
            assert_eq!(claim.owner, CbClaimOwnerV10::Holder("H".into()));
            let amount = match claim.kind {
                CbCashClaimKindV10::ConversionRemainder => remainder,
                CbCashClaimKindV10::ConversionAccrued => interest,
                CbCashClaimKindV10::Coupon { coupon_index: 0 } if recorded => {
                    assert_eq!(claim.amount_fen, 1500);
                    assert_eq!(claim.payment_at.date, d(12));
                    assert!(!cohort.cash_claim_ids.contains(&claim.claim_id));
                    continue;
                }
                _ => panic!("unexpected claim {claim:?}"),
            };
            assert_eq!(claim.amount_fen, amount);
            assert!(cohort.cash_claim_ids.contains(&claim.claim_id));
            assert_eq!(claim.earned_at, cohort.elected_at);
            assert_eq!(claim.payment_at, cohort.registered_at);
        }
        let u =
            advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(9), &[]).unwrap();
        w10_zero(&u);
        assert_eq!(
            u.state.holders[0].cash.free_cash_fen,
            put_cash + interest + remainder
        );
        assert_eq!(u.state.cash_claims.len(), usize::from(recorded));
        if recorded {
            let v = advance_cb_multi_block_lending_state(&c, &cfg, &u.state, &w10_cb_node(12), &[])
                .unwrap();
            w10_zero(&v);
            assert_eq!(v.state.holders[0].cash.free_cash_fen, put_cash + 1500);
            assert!(v.state.cash_claims.is_empty());
        }
    }
}

#[test]
fn w10_k3a_clean_dirty_accrual_299_and_ex_coupon_no_double_payment() {
    let exercise = Date::from_ymd(2024, 4, 2).unwrap();
    let maturity = Date::from_ymd(2025, 1, 1).unwrap();
    let mut sp = spec(4);
    sp.maturity_date = maturity;
    sp.conversion.window_end = maturity;
    sp.coupons = vec![CouponPeriod {
        start_date: d(2),
        end_date: maturity,
        payment_date: maturity,
        kind: CouponKind::Fixed { rate: 0.12 },
        day_count: DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    }];
    let mut p = put(d(12), None);
    p.start_date = exercise;
    p.end_date = exercise;
    p.price = 101.0;
    p.notice_days = 0;
    p.clean_price = true;
    sp.holder_puts = vec![p];
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.initial.holders[0].cash.free_cash_fen = 0;
    let mut n = w10_cb_node(8);
    n.execution.date = exercise;
    n.execution.put_eligible = true;
    let a = [CbMultiBlockLendingAction::Exercise {
        block_id: "H".into(),
        convert_bonds: 0,
        put_bonds: 1,
    }];
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &a).unwrap();
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 10399);
    w10_zero(&t);
    let mut dirty = c.clone();
    dirty.spec.spec.holder_puts[0].clean_price = false;
    let t = advance_cb_multi_block_lending_state(&dirty, &cfg, &cfg.initial, &n, &a).unwrap();
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 10100);
    let mut ex = c;
    ex.coupons[0].ex_coupon_date = Some(exercise);
    let t = advance_cb_multi_block_lending_state(&ex, &cfg, &cfg.initial, &n, &a).unwrap();
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 10100);
}
#[test]
fn w10_k3a_delayed_put_coupon_record_and_cash_registration_clocks() {
    let mut sp = spec(4);
    let mut p = put(d(11), None);
    p.notice_days = 1;
    p.price = 101.0;
    sp.holder_puts.push(p);
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.initial.holders[0].cash.free_cash_fen = 0;
    let mut n = w10_cb_node(8);
    n.execution.put_eligible = true;
    let t = advance_cb_multi_block_lending_state(
        &c,
        &cfg,
        &cfg.initial,
        &n,
        &[CbMultiBlockLendingAction::Exercise {
            block_id: "H".into(),
            convert_bonds: 0,
            put_bonds: 1,
        }],
    )
    .unwrap();
    assert_eq!(t.state.cash_claims[0].payment_at.date, d(9));
    assert_eq!(t.state.holders[0].active_bonds, 0);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 0);
    let u = advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(9), &[]).unwrap();
    assert_eq!(u.state.holders[0].cash.free_cash_fen, 10100);
    w10_zero(&u);
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(10), &[]).is_err()
    );
}
#[test]
fn w10_k3a_rights_subscriptions_additional_issuance_and_principal_reduction() {
    let c = resolve(spec(4));
    for additional in [false, true] {
        let mut cfg = w10_cb_config();
        cfg.initial.issuer.external_registered_shares = 0;
        cfg.initial.holders[0]
            .registered_lots
            .push(w10_registered(10));
        let action = if additional {
            CorporateAction::AdditionalIssue {
                effective_date: d(8),
                issue_price: 10.0,
                additional_ratio: 0.5,
                source_id: "rights".into(),
            }
        } else {
            CorporateAction::RightsIssue {
                effective_date: d(8),
                subscription_price: 10.0,
                rights_ratio: 0.5,
                source_id: "rights".into(),
            }
        };
        let mut e = w10_corporate(action, 8);
        e.rights_election_deadline = Some(w10_at(9, 2));
        e.stock_registration_at = w10_at(10, 0);
        cfg.corporate_actions.push(e);
        let a = [CbMultiBlockLendingAction::SubscribeRights {
            block_id: "H".into(),
            event_id: "rights".into(),
            shares: 3,
        }];
        let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &a)
            .unwrap();
        assert_eq!(t.state.issuer.cash_fen, 103000);
        assert_eq!(t.state.holders[0].cash.free_cash_fen, 97000);
        let right = t
            .state
            .rights
            .iter()
            .find(|r| r.owner == CbClaimOwnerV10::Holder("H".into()))
            .unwrap();
        assert_eq!(right.available_rights.numerator, 2);
        assert_eq!(right.subscribed_shares, 3);
        w10_zero(&t);
        let u =
            advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(9), &[]).unwrap();
        let v = advance_cb_multi_block_lending_state(&c, &cfg, &u.state, &w10_cb_node(10), &[])
            .unwrap();
        assert_eq!(
            v.state.holders[0]
                .registered_lots
                .iter()
                .map(|l| l.shares)
                .sum::<u64>(),
            13
        );
        w10_zero(&v);
    }
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.corporate_actions.push(w10_corporate(
        CorporateAction::PartialRedemption {
            effective_date: d(8),
            fraction: 0.5,
            source_id: "capital".into(),
        },
        8,
    ));
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    assert_eq!(t.state.issuer.principal_per_live_bond_fen, 5000);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 105000);
    assert_eq!(t.state.issuer.cash_fen, 95000);
    w10_zero(&t);
}
#[test]
fn w10_k3a_vote_gross_registered_long_not_net_short_and_recusal_snapshot() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.original_equity_shares = 3;
    cfg.initial.issuer.external_registered_shares = 1;
    cfg.initial.holders[0]
        .registered_lots
        .push(w10_registered(2));
    cfg.initial.legal.pending_meeting = Some(CbMeetingSnapshotV10 {
        meeting_id: "M".into(),
        recusal_at: w10_at(8, 0),
        record_at: w10_at(8, 0),
        meeting_at: w10_at(8, 3),
        proposal_price_fen: 900,
        eligible_votes: Default::default(),
        outside_attending: 1,
        outside_yes: 0,
        ballots: Default::default(),
    });
    let a = [CbMultiBlockLendingAction::Vote {
        block_id: "H".into(),
        meeting_id: "M".into(),
        approve: true,
    }];
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &a).unwrap();
    assert_eq!(t.state.issuer.conversion_price_fen, 900);
    w10_zero(&t);
    cfg.initial.issuer.external_registered_shares = 2;
    cfg.initial.holders[0].registered_lots[0].shares = 1;
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &a).unwrap();
    assert_eq!(t.state.issuer.conversion_price_fen, 1000);
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    let mut actions = vec![CbMultiBlockLendingAction::Exercise {
        block_id: "H".into(),
        convert_bonds: 1,
        put_bonds: 0,
    }];
    actions.extend(a);
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &actions)
        .unwrap();
    assert_eq!(t.state.issuer.conversion_price_fen, 1000);
    assert_eq!(t.state.conversions.len(), 1);
}
#[test]
fn w10_k3a_prior_meeting_floor_and_duplicate_owner_and_postclose_trade_reject() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.external_registered_shares = 0;
    cfg.initial.holders[0]
        .registered_lots
        .push(w10_registered(10));
    cfg.initial.legal.pending_meeting = Some(CbMeetingSnapshotV10 {
        meeting_id: "M".into(),
        recusal_at: w10_at(9, 0),
        record_at: w10_at(9, 0),
        meeting_at: w10_at(9, 3),
        proposal_price_fen: 900,
        eligible_votes: Default::default(),
        outside_attending: 0,
        outside_yes: 0,
        ballots: Default::default(),
    });
    cfg.initial.legal.averages.push(TradingAverageObservation {
        date: d(8),
        close: 8.0,
        turnover_minor_units: 8000,
        volume_shares: 10,
    });
    let mut n = w10_cb_node(9);
    n.observation = Some(TradingAverageObservation {
        date: d(9),
        close: 100.0,
        turnover_minor_units: 100000,
        volume_shares: 10,
    });
    let vote = CbMultiBlockLendingAction::Vote {
        block_id: "H".into(),
        meeting_id: "M".into(),
        approve: true,
    };
    let t = advance_cb_multi_block_lending_state(
        &c,
        &cfg,
        &cfg.initial,
        &n,
        std::slice::from_ref(&vote),
    )
    .unwrap();
    assert_eq!(t.state.issuer.conversion_price_fen, 900);
    assert!(
        advance_cb_multi_block_lending_state(
            &c,
            &cfg,
            &cfg.initial,
            &n,
            &[vote, w10_trade("H", Default::default())]
        )
        .is_err()
    );
    let mut h = cfg.initial.holders[0].clone();
    h.block_id = "alias".into();
    h.registry_account_id = "second-account".into();
    cfg.initial.holders.push(h);
    assert!(advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[]).is_err());
}

#[test]
fn w10_k3a_manufactured_record_claim_survives_return_and_excludes_later_borrow() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    let h = &mut cfg.initial.holders[0];
    h.cash.restricted_short_proceeds_fen = 4000;
    h.cash.margin_collateral_fen = 4000;
    h.loans.push(CbStockLoanV10 {
        lot_id: "old".into(),
        lender_source: CbLenderSource::BrokerInventory,
        shares_due: w10_ratio(4, 1),
        open_date: d(4),
        earliest_return_date: d(5),
        maturity_date: d(12),
        recall_deadline: None,
        annual_fee_bps: 0,
        restricted_proceeds_fen: 4000,
        margin_collateral_fen: 4000,
    });
    let mut e = w10_corporate(
        CorporateAction::Dividend {
            ex_date: d(9),
            amount_per_share: 0.1,
            source_id: "D".into(),
        },
        8,
    );
    e.effective_at = w10_at(9, 0);
    e.cash_payment_at = w10_at(10, 0);
    cfg.corporate_actions.push(e);
    cfg.loan_corporate_rules.push(CbLoanCorporateRuleV10 {
        event_id: "D".into(),
        lender_source: CbLenderSource::BrokerInventory,
        settlement: CbLoanCorporateSettlementV10::CashCompensation {
            per_old_share_fen: w10_ratio(10, 1),
            payment_at: w10_at(10, 0),
        },
    });
    let mut short = w9_short();
    short.short_sell_new_shares = 2;
    let t = advance_cb_multi_block_lending_state(
        &c,
        &cfg,
        &cfg.initial,
        &w10_cb_node(8),
        &[w10_trade("H", short)],
    )
    .unwrap();
    let manufactured = |s: &CbMultiBlockLendingState| {
        s.cash_claims
            .iter()
            .filter(|c| {
                matches!(
                    c.payer,
                    InstitutionalCashParty::Actor(InstitutionalActor::CbHolder(_))
                )
            })
            .map(|c| c.amount_fen)
            .sum::<u128>()
    };
    assert_eq!(manufactured(&t.state), 40);
    let cover = CbInstitutionalLendingAction {
        return_shares_by_buy: 4,
        ..Default::default()
    };
    let u = advance_cb_multi_block_lending_state(
        &c,
        &cfg,
        &t.state,
        &w10_cb_node(9),
        &[w10_trade("H", cover)],
    )
    .unwrap();
    assert_eq!(manufactured(&u.state), 40);
    assert_eq!(u.state.holders[0].loans.len(), 1);
    let v =
        advance_cb_multi_block_lending_state(&c, &cfg, &u.state, &w10_cb_node(10), &[]).unwrap();
    assert_eq!(
        v.cash_transfers
            .iter()
            .filter(|t| t.source_id.starts_with("manufactured:"))
            .map(|t| t.amount_fen)
            .sum::<u128>(),
        40
    );
    w10_zero(&v);
}

#[test]
fn w10_k3a_final_coupon_default_and_amortized_maturity_reduce_to_resolved_cash() {
    let mut sp = spec(2);
    sp.coupons = vec![w10_coupon(10, 10)];
    sp.final_coupon_included_in_redemption = true;
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.initial.holders[0].cash.free_cash_fen = 0;
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(10), &[])
        .unwrap();
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 10600);
    assert_eq!(t.state.issuer.cash_fen, 89400);
    w10_zero(&t);
    let mut sp = spec(4);
    sp.coupons = vec![w10_coupon(8, 8)];
    sp.default_terms.default_date = Some(d(8));
    sp.default_terms.accrued_coupon = true;
    let c = resolve(sp);
    let mut n = w10_cb_node(8);
    n.execution.stock_bid_fen = 0;
    n.execution.stock_ask_fen = 0;
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[]).unwrap();
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 4600);
    w10_zero(&t);
    let c = resolve(spec(4));
    cfg.corporate_actions = vec![w10_corporate(
        CorporateAction::PartialRedemption {
            effective_date: d(8),
            fraction: 0.5,
            source_id: "half".into(),
        },
        8,
    )];
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    let u =
        advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(12), &[]).unwrap();
    assert_eq!(u.state.holders[0].cash.free_cash_fen, 10300);
    w10_zero(&u);
}
#[test]
fn w10_k3a_pending_dividend_record_ownership_is_not_changed_by_later_registration() {
    let c = resolve(spec(4));
    for include in [false, true] {
        let mut cfg = w10_cb_config();
        cfg.lending.conversion_settlement_lag_days = 2;
        cfg.initial.issuer.issued_bonds = 1;
        cfg.initial.issuer.conversion_price_fen = 3000;
        cfg.initial.holders[0].active_bonds = 1;
        cfg.initial.holders[0].cash.free_cash_fen = 0;
        let mut e = w10_corporate(
            CorporateAction::Dividend {
                ex_date: d(9),
                amount_per_share: 0.1,
                source_id: "div".into(),
            },
            9,
        );
        e.cash_payment_at = w10_at(11, 0);
        e.pending_entitlement = if include {
            CbPendingCorporateEntitlementV10::ContractualPendingOwnersIncluded
        } else {
            CbPendingCorporateEntitlementV10::RegisteredOwnersOnly
        };
        cfg.corporate_actions = vec![e];
        let t = advance_cb_multi_block_lending_state(
            &c,
            &cfg,
            &cfg.initial,
            &w10_cb_node(8),
            &[CbMultiBlockLendingAction::Exercise {
                block_id: "H".into(),
                convert_bonds: 1,
                put_bonds: 0,
            }],
        )
        .unwrap();
        let u =
            advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(9), &[]).unwrap();
        let v = advance_cb_multi_block_lending_state(&c, &cfg, &u.state, &w10_cb_node(10), &[])
            .unwrap();
        let end = advance_cb_multi_block_lending_state(&c, &cfg, &v.state, &w10_cb_node(11), &[])
            .unwrap();
        assert_eq!(
            end.state.holders[0].cash.free_cash_fen,
            if include { 1030 } else { 1000 }
        );
        w10_zero(&end);
    }
}
#[test]
fn w10_k3a_finite_numerical_ingress_rejects_overflow_and_malformed_chance() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.holders[0].cash.free_cash_fen = u128::MAX;
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).is_err()
    );
    let cfg = w10_cb_config();
    let mut root = w10_cb_node(8);
    root.execution.successors = vec![(1, 0.5), (1, 0.5)];
    assert!(
        solve_cb_multi_block_lending_and_corporate_action_game(
            &c,
            &market(10.0, 0.0, 0.0, 0.0),
            &cfg,
            &[root, w10_cb_node(9)]
        )
        .is_err()
    );
}

// Statutory calendar, recusal, and disposal-priority invariant regressions.
#[test]
fn w11_calendar_profiles() {
    let originals = [
        ChinaExchangeCalendar::sse_2026().unwrap(),
        ChinaExchangeCalendar::sse_2005_2026().unwrap(),
        ChinaExchangeCalendar::for_horizon(
            Venue::Sse,
            2024,
            2026,
            CalendarHorizonPolicy::StrictReleasedOnly,
        )
        .unwrap(),
    ];
    for c in originals {
        let r = ChinaExchangeCalendar::from_version(c.version.clone()).unwrap();
        let mut n = 0;
        let mut day = c.version.valid_from;
        while day <= c.version.valid_to {
            n += usize::from(c.is_business_day(day).unwrap() != r.is_business_day(day).unwrap());
            day = day.add_days(1);
        }
        println!(
            "CAL {} mismatched_days={} Jan2_2026={}/{}",
            c.version.id,
            n,
            c.is_business_day(Date::from_ymd(2026, 1, 2).unwrap())
                .unwrap(),
            r.is_business_day(Date::from_ymd(2026, 1, 2).unwrap())
                .unwrap()
        );
        assert_eq!(n, 0);
    }
}

#[test]
fn w11_split_registration() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.external_registered_shares = 0;
    cfg.initial.holders[0].registered_lots = vec![w10_registered(10)];
    let mut e = w10_corporate(
        CorporateAction::BonusOrSplit {
            effective_date: d(8),
            factor: 2.0,
            source_id: "split".into(),
        },
        8,
    );
    e.stock_registration_at = w10_at(10, 3);
    cfg.corporate_actions = vec![e];
    let a = w10_trade(
        "H",
        CbInstitutionalLendingAction {
            sell_owned_shares: 20,
            ..Default::default()
        },
    );
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[a])
            .is_err()
    );
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    assert_eq!(t.state.holders[0].registered_lots[0].shares, 10);
    assert_eq!(
        t.state
            .bonus_entitlements
            .iter()
            .map(|b| b.shares.numerator)
            .sum::<u128>(),
        10
    );
    w10_zero(&t);
    let u =
        advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(10), &[]).unwrap();
    assert!(u.state.bonus_entitlements.is_empty());
    assert_eq!(
        u.state.holders[0]
            .registered_lots
            .iter()
            .map(|l| l.shares)
            .sum::<u64>(),
        20
    );
    w10_zero(&u);
}

#[test]
fn w11_corporate_input_order() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    let a = w10_corporate(
        CorporateAction::BonusOrSplit {
            effective_date: d(8),
            factor: 2.0,
            source_id: "s".into(),
        },
        8,
    );
    let b = w10_corporate(
        CorporateAction::Dividend {
            ex_date: d(8),
            amount_per_share: 1.0,
            source_id: "d".into(),
        },
        8,
    );
    let mut values = vec![];
    for es in [vec![a.clone(), b.clone()], vec![b, a]] {
        cfg.corporate_actions = es;
        let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[])
            .unwrap();
        values.push((t.state.issuer.conversion_price_fen, t.state.issuer.cash_fen));
        w10_zero(&t);
    }
    println!("ORDER {:?}", values);
    assert_eq!(values, vec![(450, 99000); 2]);
}

#[test]
fn w11_reset_floor_and_upward_meeting() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.external_registered_shares = 0;
    cfg.initial.holders[0].registered_lots = vec![w10_registered(10)];
    cfg.initial.legal.pending_meeting = Some(CbMeetingSnapshotV10 {
        meeting_id: "M".into(),
        recusal_at: w10_at(8, 0),
        record_at: w10_at(8, 0),
        meeting_at: w10_at(8, 3),
        proposal_price_fen: 900,
        eligible_votes: Default::default(),
        outside_attending: 0,
        outside_yes: 0,
        ballots: Default::default(),
    });
    cfg.initial.legal.audited_bps_fen = Some(w10_ratio(1801, 2));
    let vote = CbMultiBlockLendingAction::Vote {
        block_id: "H".into(),
        meeting_id: "M".into(),
        approve: true,
    };
    assert!(
        advance_cb_multi_block_lending_state(
            &c,
            &cfg,
            &cfg.initial,
            &w10_cb_node(8),
            std::slice::from_ref(&vote)
        )
        .is_err()
    );
    cfg.initial.legal.audited_bps_fen = None;
    cfg.corporate_actions = vec![w10_corporate(
        CorporateAction::Dividend {
            ex_date: d(8),
            amount_per_share: 2.0,
            source_id: "div".into(),
        },
        8,
    )];
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[vote])
        .unwrap();
    println!(
        "UPWARD after_dividend=800 after_meeting={}",
        t.state.issuer.conversion_price_fen
    );
    assert_eq!(t.state.issuer.conversion_price_fen, 800);
}

#[test]
fn w11_conditional_put_external_flag() {
    let mut sp = spec(4);
    sp.holder_puts = vec![put(d(12), Some(rule(TriggerDirection::AtMost, 0.5)))];
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    let mut n = w10_cb_node(8);
    n.execution.put_eligible = true;
    n.observation = Some(TradingAverageObservation {
        date: d(8),
        close: 10.0,
        turnover_minor_units: 1000,
        volume_shares: 1,
    });
    let a = CbMultiBlockLendingAction::Exercise {
        block_id: "H".into(),
        convert_bonds: 0,
        put_bonds: 1,
    };
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[a]).unwrap();
    println!(
        "PUT paid={} history={:?}",
        t.state.holders[0].cash.free_cash_fen - 100000,
        t.state.legal.histories[2]
    );
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 111000);
}

#[test]
fn w11_distribution_deserialize() {
    let rule = TriggerRule {
        required_days: 1,
        window_days: 1,
        ..Default::default()
    };
    let x = TriggerStateDistribution::new(TriggerStateSpace::new(rule, 2).unwrap());
    let mut j = serde_json::to_value(x).unwrap();
    j["masses"] = serde_json::json!([-1.0, 2.0]);
    assert!(serde_json::from_value::<TriggerStateDistribution>(j).is_err());
}

#[test]
fn w11_late_root_live_debt() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(15), &[])
            .is_err()
    );
}

#[test]
fn w11_conversion_ratio_contract() {
    let mut sp = spec(4);
    sp.conversion.initial_ratio = 20.0;
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    let a = CbMultiBlockLendingAction::Exercise {
        block_id: "H".into(),
        convert_bonds: 1,
        put_bonds: 0,
    };
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[a])
            .is_err()
    );
}

#[test]
fn w11_solver_market_validation() {
    let c = resolve(spec(4));
    let cfg = w10_cb_config();
    let mut m = market(10.0, 0.0, 0.0, 0.0);
    m.spot = f64::NAN;
    let n = [w10_cb_node(8)];
    assert!(solve_cb_multi_block_lending_and_corporate_action_game(&c, &m, &cfg, &n).is_err());
}

#[test]
fn w11_conformance_overflow() {
    let c = resolve(spec(4));
    let m = market(10.0, 0.0, 0.0, 0.0);
    let mut r = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig::default(),
        &DiagnosticsRequest::default(),
    )
    .unwrap();
    r.total_price = f64::MAX;
    let case = ConformanceCase::new(
        "finite-overflow",
        Some(-f64::MAX),
        None,
        1.5,
        canonical_event_trace(&c),
    )
    .unwrap();
    let x = case.evaluate(&c, Some(&r), None);
    println!(
        "CONFORMANCE passed={} abs={:?} rel={:?}",
        x.passed,
        x.tf.as_ref().unwrap().absolute_error,
        x.tf.as_ref().unwrap().relative_error
    );
    assert!(!x.passed);
    assert_eq!(x.tf.unwrap().relative_error, Some(2.0));
}

fn v11_actor(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}
fn v11_edge(child: usize) -> ExactEdgeV11 {
    ExactEdgeV11 {
        child,
        probability: w10_ratio(1, 1),
        discount: w10_ratio(1, 1),
    }
}
fn v11_limits() -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: w10_ratio(0, 1),
        max_histories: 10000,
        max_action_evaluations: 10000,
        max_depth: 64,
    }
}
fn v11_joint_fixture(
    strike: u128,
) -> (
    ResolvedConvertibleBond,
    ResolvedConvertibleBond,
    DualCbEbConfigV11,
    Vec<DualCbEbNodeV11>,
) {
    let mut sp = spec(4);
    sp.maturity_redemption_pct = 100.0;
    let cb = resolve(sp.clone());
    sp.id = InstrumentId::new("joint-eb").unwrap();
    sp.instrument_class = InstrumentClass::Exchangeable;
    let eb = resolve(sp);
    let lot = |id: &str, owner: &str, shares, trust| JointShareLotV11 {
        lot_id: id.into(),
        registered_holder: v11_actor(if trust { "T" } else { owner }),
        residual_owner: v11_actor(owner),
        shares,
        registered_at: w10_at(5, 0),
        transferable_from: d(8),
        encumbrance: if trust {
            JointEncumbranceV11::EbTrust {
                trust_id: "trust".into(),
            }
        } else {
            JointEncumbranceV11::Free
        },
        judicially_blocked: false,
    };
    let cfg = DualCbEbConfigV11 {
        initial: DualCbEbStateV11 {
            last_processed: None,
            actor_cash_fen: [
                ("C", 0),
                ("H", 0),
                ("E", 0),
                ("O", 0),
                ("T", 0),
                ("L", 20000),
            ]
            .into_iter()
            .map(|(a, q)| (v11_actor(a), q))
            .collect(),
            issuer_cash_fen: 0,
            issuer_noncash_value_fen: 120000,
            trust_cash_fen: 0,
            cb_units: std::collections::BTreeMap::from([(v11_actor("H"), 2)]),
            eb_units: std::collections::BTreeMap::from([(v11_actor("E"), 1)]),
            retired_cb_units: 0,
            retired_eb_units: 0,
            issued_cb_conversion_shares: 0,
            cb_strike_fen: strike,
            share_lots: vec![
                lot("free30", "C", 30, false),
                lot("free10", "C", 10, false),
                lot("trust20", "C", 20, true),
                lot("others", "O", 40, false),
            ],
            pending_deliveries: vec![],
            requested_facilities: Default::default(),
            facilities: vec![],
            reset_proposal_fen: None,
            vote_snapshot: None,
        },
        controller: v11_actor("C"),
        eb_sponsor: v11_actor("C"),
        trustee: v11_actor("T"),
        trust_id: "trust".into(),
        initial_listed_shares: 100,
        issued_cb_units: 2,
        issued_eb_units: 1,
        cb_principal_per_unit_fen: 10000,
        eb_principal_per_unit_fen: 10000,
        eb_exchange_price_fen: 1000,
        vote_mandates: [
            ("free30", "C"),
            ("free10", "C"),
            ("trust20", "C"),
            ("others", "O"),
        ]
        .into_iter()
        .map(|(l, a)| ResolvedVoteMandateV11 {
            source_id: format!("authority:{l}"),
            lot_id: l.into(),
            voting_actor: v11_actor(a),
            recusal_owner: v11_actor(a),
        })
        .collect(),
        record_at: w10_at(8, 0),
        recusal_at: w10_at(8, 0),
        meeting_at: w10_at(8, 1),
        lawful_reset_floor_fen: w10_ratio(1, 1),
        quorum_shares: 1,
        facilities: vec![],
        control_vote_fraction: w10_ratio(1, 2),
        controller_control_value_fen: 0,
        max_histories: 10000,
        max_actions_per_stage: 16,
        max_depth: 64,
    };
    let mut nodes = [(8, 0), (8, 1), (8, 2), (9, 0)]
        .into_iter()
        .map(|(day, phase)| DualCbEbNodeV11 {
            at: w10_at(day, phase),
            cash_open: true,
            securities_open: true,
            issuer_noncash_value_fen: 120000,
            stages: vec![],
            successors: vec![],
        })
        .collect::<Vec<_>>();
    for (i, n) in nodes.iter_mut().enumerate().take(3) {
        n.successors = vec![v11_edge(i + 1)];
    }
    nodes[2].stages = vec![
        DualCbEbStageV11 {
            actor: v11_actor("H"),
            actions: vec![("convert".into(), DualCbEbActionV11::ConvertCb { units: 2 })],
        },
        DualCbEbStageV11 {
            actor: v11_actor("E"),
            actions: vec![(
                "exchange".into(),
                DualCbEbActionV11::ExchangeEb { units: 1 },
            )],
        },
    ];
    (cb, eb, cfg, nodes)
}
#[test]
fn w11_exact_checked_arithmetic_and_euclidean_extremes() {
    use std::cmp::Ordering::*;
    let m = i128::MAX;
    let a = ExactValueV11::new(m, m as u128 + 1).unwrap();
    let b = ExactValueV11::new(m - 1, m as u128).unwrap();
    assert_eq!(a.checked_cmp(&b).unwrap(), Greater);
    for (a, b, c, d, order) in [
        (0, 7, 0, 3, Equal),
        (1, 2, 2, 4, Equal),
        (3, 2, 1, 1, Greater),
        (1, 1, 3, 2, Less),
        (2, 3, 3, 5, Greater),
        (5, 8, 8, 13, Greater),
        (-2, 3, -3, 5, Less),
    ] {
        assert_eq!(
            ExactValueV11::new(a, b)
                .unwrap()
                .checked_cmp(&ExactValueV11::new(c, d).unwrap())
                .unwrap(),
            order
        );
    }
    assert_eq!(
        ExactValueV11::new(0, u128::MAX).unwrap(),
        ExactValueV11 {
            numerator: 0,
            denominator: 1
        }
    );
    let min = ExactValueV11::new(i128::MIN, 1).unwrap();
    assert_eq!(
        min.checked_div(&min).unwrap(),
        ExactValueV11::new(1, 1).unwrap()
    );
    assert!(
        min.checked_div(&ExactValueV11::new(-1, 1).unwrap())
            .is_err()
    );
    assert!(ExactValueV11::from_fen(u128::MAX).is_err());
    assert!(ExactValueV11::new(1, 0).is_err());
    let x = ExactValueV11::new(m, 2).unwrap();
    let inverse = ExactValueV11::new(2, m as u128).unwrap();
    assert_eq!(
        x.checked_mul(&inverse).unwrap(),
        ExactValueV11::new(1, 1).unwrap()
    );
    assert!(
        ExactValueV11::new(m, 1)
            .unwrap()
            .checked_add(&ExactValueV11::new(1, 1).unwrap())
            .is_err()
    );
    assert!(x.checked_mul(&x).is_err());
    assert!(x.checked_div(&ExactValueV11::new(0, 1).unwrap()).is_err());
    assert_eq!(
        ExactValueV11::new(-1, u128::MAX)
            .unwrap()
            .checked_cmp(&ExactValueV11::new(0, 1).unwrap())
            .unwrap(),
        Less
    );
}
#[test]
fn w11_joint_dilution_transfer_and_ltv_capacity_oracles() {
    for (strike, expected, capacity) in [
        (
            1000,
            ExactValueV11::new(50000, 1).unwrap(),
            w10_ratio(15000, 1),
        ),
        (
            500,
            ExactValueV11::new(300000, 7).unwrap(),
            w10_ratio(90000, 7),
        ),
    ] {
        let (cb, eb, mut cfg, nodes) = v11_joint_fixture(strike);
        let solved = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).unwrap();
        assert_eq!(solved.values_fen[&v11_actor("C")], expected);
        assert!(solved.certificate.is_none());
        let verified = verify_dual_cb_eb_control_deviation_v11(
            &cb,
            &eb,
            &cfg,
            &nodes,
            &solved.policy,
            &v11_limits(),
        )
        .unwrap();
        assert!(matches!(verified.coverage, ExactCoverageV11::Complete));
        assert_eq!(verified.epsilon_equilibrium, Some(true));
        let equity_per_share = ExactValueV11::new(120000, 100 + 20000 / strike).unwrap();
        assert_eq!(
            equity_per_share
                .checked_mul(&ExactValueV11::new(15, 1).unwrap())
                .unwrap(),
            ExactValueV11::new(capacity.numerator as i128, capacity.denominator).unwrap()
        );
        let mut state = cfg.initial.clone();
        for n in &nodes[..3] {
            let actions = n
                .stages
                .iter()
                .map(|s| (s.actor.clone(), s.actions[0].1.clone()))
                .collect::<Vec<_>>();
            let t =
                advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &state, n, &actions).unwrap();
            assert_eq!(
                (
                    t.cash_residual_fen,
                    t.listed_title_residual,
                    t.cb_unit_residual,
                    t.eb_unit_residual
                ),
                (0, 0, 0, 0)
            );
            state = t.state;
        }
        assert_eq!(
            state.share_lots.iter().map(|l| l.shares).sum::<u64>(),
            100 + (20000 / strike) as u64
        );
        cfg.facilities = vec![JointFacilityOfferV11 {
            facility_id: "f".into(),
            lender: v11_actor("L"),
            borrower: v11_actor("C"),
            advance_fen: 14000,
            repayment_fen: 14000,
            funding_at: w10_at(9, 0),
            repayment_at: w10_at(10, 0),
            collateral_lots: vec!["free30".into()],
            max_ltv: w10_ratio(1, 2),
        }];
        let actions = vec![
            (
                v11_actor("C"),
                DualCbEbActionV11::RequestFacility {
                    facility_id: "f".into(),
                },
            ),
            (
                v11_actor("L"),
                DualCbEbActionV11::ConsentFacility {
                    facility_id: "f".into(),
                    accept: true,
                },
            ),
        ];
        let funded =
            advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &state, &nodes[3], &actions);
        if strike == 1000 {
            let funded = funded.unwrap();
            assert_eq!(funded.state.actor_cash_fen[&v11_actor("L")], 6000);
            assert_eq!(funded.state.actor_cash_fen[&v11_actor("C")], 14000);
            let mut repayment = nodes[3].clone();
            repayment.at = w10_at(10, 0);
            let repay = |s: &DualCbEbStateV11| {
                advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, s, &repayment, &[])
            };
            assert_eq!(
                repay(&funded.state).unwrap().state.actor_cash_fen[&v11_actor("L")],
                20_000
            );
            let mut changed = funded.state;
            changed.facilities[0].offer.lender = v11_actor("O");
            assert!(repay(&changed).is_err());
        } else {
            assert!(funded.is_err());
        }
        let mut closed = nodes[3].clone();
        closed.cash_open = false;
        assert!(
            advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &state, &closed, &actions)
                .is_err()
        );
        cfg.facilities[0].collateral_lots = vec!["free30".into(), "free30".into()];
        assert!(
            advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &state, &nodes[3], &actions)
                .is_err()
        );
    }
}
#[test]
fn w11_joint_recusal_is_frozen_and_eb_only_is_not_recused() {
    let (cb, eb, mut cfg, nodes) = v11_joint_fixture(1000);
    cfg.initial.cb_units = std::collections::BTreeMap::from([(v11_actor("C"), 2)]);
    let recorded =
        advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &cfg.initial, &nodes[0], &[])
            .unwrap()
            .state;
    assert!(
        recorded
            .vote_snapshot
            .as_ref()
            .unwrap()
            .recused_owners
            .contains(&v11_actor("C"))
    );
    let actions = [
        (v11_actor("C"), DualCbEbActionV11::ConvertCb { units: 2 }),
        (
            v11_actor("C"),
            DualCbEbActionV11::VoteReset { approve: true },
        ),
    ];
    assert!(
        advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &recorded, &nodes[1], &actions)
            .is_err()
    );
    cfg.initial.cb_units = std::collections::BTreeMap::from([(v11_actor("H"), 2)]);
    cfg.initial.eb_units = std::collections::BTreeMap::from([(v11_actor("C"), 1)]);
    let recorded =
        advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &cfg.initial, &nodes[0], &[])
            .unwrap()
            .state;
    assert_eq!(
        recorded.vote_snapshot.unwrap().votes_by_actor[&v11_actor("C")],
        60
    );
}
#[test]
fn w11_exact_coverage_includes_losing_offpath_debt_and_missing_policies() {
    let (cb, eb, cfg, mut nodes) = v11_joint_fixture(1000);
    let good = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).unwrap();
    let missing = ExactProfileV11 {
        choices: Default::default(),
    };
    assert_eq!(
        verify_dual_cb_eb_control_deviation_v11(&cb, &eb, &cfg, &nodes, &missing, &v11_limits())
            .unwrap()
            .epsilon_equilibrium,
        None
    );
    let mut tiny = v11_limits();
    tiny.max_histories = 1;
    assert_eq!(
        verify_dual_cb_eb_control_deviation_v11(&cb, &eb, &cfg, &nodes, &good.policy, &tiny)
            .unwrap()
            .epsilon_equilibrium,
        None
    );
    nodes[2].stages[0]
        .actions
        .push(("never-convert".into(), DualCbEbActionV11::Wait));
    nodes[3].at = w10_at(12, 0);
    assert!(solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).is_err());
    let certificate = verify_dual_cb_eb_control_deviation_v11(
        &cb,
        &eb,
        &cfg,
        &nodes,
        &good.policy,
        &v11_limits(),
    )
    .unwrap();
    assert!(matches!(
        certificate.coverage,
        ExactCoverageV11::Incomplete { .. }
    ));
    assert_eq!(certificate.epsilon_equilibrium, None);
    nodes[2].stages[0].actions.pop();
    nodes[3].successors = vec![ExactEdgeV11 {
        child: usize::MAX,
        probability: w10_ratio(0, 1),
        discount: w10_ratio(1, 1),
    }];
    assert!(
        verify_dual_cb_eb_control_deviation_v11(
            &cb,
            &eb,
            &cfg,
            &nodes,
            &good.policy,
            &v11_limits()
        )
        .is_err()
    );
}
#[test]
fn w11_exact_ties_and_chance_discount_are_not_float_normalized() {
    let (cb, eb, cfg, mut nodes) = v11_joint_fixture(1000);
    nodes[0].stages = vec![DualCbEbStageV11 {
        actor: v11_actor("C"),
        actions: vec![
            ("z".into(), DualCbEbActionV11::Wait),
            ("a".into(), DualCbEbActionV11::Wait),
        ],
    }];
    nodes[0].successors[0].discount = w10_ratio(7, 3);
    let a = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).unwrap();
    nodes[0].stages[0].actions.reverse();
    let mut permuted = cfg.clone();
    permuted.initial.share_lots.reverse();
    let b = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &permuted, &nodes).unwrap();
    assert_eq!(a.values_fen, b.values_fen);
    assert_eq!(a.policy.choices, b.policy.choices);
    assert_eq!(
        a.values_fen[&v11_actor("C")],
        ExactValueV11::new(350000, 3).unwrap()
    );
    assert!(
        a.policy
            .choices
            .iter()
            .filter(|(k, _)| k.node == 0)
            .all(|(_, v)| v == "a")
    );
    nodes[0].stages[0].actions[0].0 = "z".into();
    assert!(solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).is_err());
}

#[test]
fn w11_joint_one_actor_combines_cb_eb_and_lender_cash() {
    let (cb, eb, mut cfg, mut nodes) = v11_joint_fixture(1000);
    cfg.initial.cb_units = std::collections::BTreeMap::from([(v11_actor("L"), 2)]);
    cfg.initial.eb_units = std::collections::BTreeMap::from([(v11_actor("L"), 1)]);
    for stage in &mut nodes[2].stages {
        stage.actor = v11_actor("L");
    }
    let result = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).unwrap();
    assert_eq!(
        result.values_fen[&v11_actor("L")],
        ExactValueV11::new(50000, 1).unwrap()
    );
    let certificate = verify_dual_cb_eb_control_deviation_v11(
        &cb,
        &eb,
        &cfg,
        &nodes,
        &result.policy,
        &v11_limits(),
    )
    .unwrap();
    assert_eq!(
        certificate
            .actors
            .iter()
            .filter(|a| a.actor == v11_actor("L"))
            .count(),
        1
    );
    assert_eq!(certificate.epsilon_equilibrium, Some(true));
}

#[test]
fn w11_corporate_payload_match_and_pending_bonus_votes_are_enforced() {
    let action = CorporateAction::Dividend {
        ex_date: d(8),
        amount_per_share: 1.0,
        source_id: "contractual".into(),
    };
    let mut sp = spec(4);
    sp.corporate_actions = vec![action.clone()];
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.corporate_actions = vec![w10_corporate(action, 8)];
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).is_ok()
    );
    cfg.corporate_actions[0].action = CorporateAction::Dividend {
        ex_date: d(8),
        amount_per_share: 2.0,
        source_id: "contractual".into(),
    };
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).is_err()
    );
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.external_registered_shares = 0;
    cfg.initial.holders[0].registered_lots = vec![w10_registered(10)];
    let mut split = w10_corporate(
        CorporateAction::BonusOrSplit {
            effective_date: d(8),
            factor: 2.0,
            source_id: "delayed".into(),
        },
        8,
    );
    split.stock_registration_at = w10_at(10, 3);
    cfg.corporate_actions = vec![split];
    cfg.initial.legal.pending_meeting = Some(CbMeetingSnapshotV10 {
        meeting_id: "snapshot".into(),
        record_at: w10_at(8, 1),
        recusal_at: w10_at(8, 1),
        meeting_at: w10_at(9, 3),
        proposal_price_fen: 400,
        eligible_votes: Default::default(),
        outside_attending: 0,
        outside_yes: 0,
        ballots: Default::default(),
    });
    let record =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    assert_eq!(
        record.state.legal.pending_meeting.unwrap().eligible_votes["H"],
        10
    );
    let sold = advance_cb_multi_block_lending_state(
        &c,
        &cfg,
        &cfg.initial,
        &w10_cb_node(8),
        &[w10_trade(
            "H",
            CbInstitutionalLendingAction {
                sell_owned_shares: 10,
                ..Default::default()
            },
        )],
    )
    .unwrap();
    assert_eq!(sold.state.holders[0].cash.free_cash_fen, 110000);
    assert_eq!(sold.state.bonus_entitlements[0].shares.numerator, 10);
    w10_zero(&sold);
}
#[test]
fn w11_reset_floor_projects_up_to_fen_or_coarser_contract_tick() {
    for (decimals, proposal, accepted) in [
        (4, 900, false),
        (4, 901, true),
        (1, 901, false),
        (1, 910, true),
        (0, 900, false),
    ] {
        let mut sp = spec(4);
        sp.conversion_settlement.price_decimals = decimals;
        let c = resolve(sp);
        let mut cfg = w10_cb_config();
        cfg.initial.issuer.external_registered_shares = 0;
        cfg.initial.holders[0].registered_lots = vec![w10_registered(10)];
        cfg.initial.legal.audited_bps_fen = Some(w10_ratio(1801, 2));
        cfg.initial.legal.pending_meeting = Some(CbMeetingSnapshotV10 {
            meeting_id: "floor".into(),
            record_at: w10_at(8, 0),
            recusal_at: w10_at(8, 0),
            meeting_at: w10_at(8, 3),
            proposal_price_fen: proposal,
            eligible_votes: Default::default(),
            outside_attending: 0,
            outside_yes: 0,
            ballots: Default::default(),
        });
        let r = advance_cb_multi_block_lending_state(
            &c,
            &cfg,
            &cfg.initial,
            &w10_cb_node(8),
            &[CbMultiBlockLendingAction::Vote {
                block_id: "H".into(),
                meeting_id: "floor".into(),
                approve: true,
            }],
        );
        assert_eq!(r.is_ok(), accepted);
        if let Ok(t) = r {
            assert_eq!(t.state.issuer.conversion_price_fen, proposal);
        }
    }
}
#[test]
fn w11_market_admission_matches_w9_adapter_and_v10_solver() {
    let c = resolve(spec(4));
    let cfg = w10_cb_config();
    let nodes = [w10_cb_node(8)];
    let wave9 = CbInstitutionalLendingGameConfig {
        initial: w9_lending_state(),
        terms: Default::default(),
        holder_actions: vec![vec![Default::default()]],
        board_actions: vec![vec![CbLendingBoardAction::Hold]],
        max_actions_per_state: 1,
        max_depth: 8,
    };
    for bad in 0..7 {
        let mut m = market(10.0, 0.0, 0.0, 0.0);
        match bad {
            0 => m.spot = f64::NAN,
            1 => m.spot = f64::INFINITY,
            2 => m.spot = f64::NEG_INFINITY,
            3 => m.valuation_date = d(9),
            4 => m.venue = Venue::Szse,
            5 => m.discount_curve.discounts[0] = f64::NAN,
            _ => m.currency = Currency::Usd,
        }
        assert!(
            solve_cb_multi_block_lending_and_corporate_action_game(&c, &m, &cfg, &nodes).is_err()
        );
        assert!(
            verify_cb_institutional_lending_equilibrium_deviation(
                &c,
                &m,
                CbLendingDeviationProblem::Wave9 {
                    config: &wave9,
                    nodes: &[w9_lending_node(8)],
                    policy: &[]
                },
                &w10_verify_config()
            )
            .is_err()
        );
    }
    let mut sp = spec(4);
    sp.conversion.initial_ratio = 20.0;
    assert!(
        advance_cb_institutional_lending_state(
            &resolve(sp),
            &wave9.terms,
            &wave9.initial,
            &w9_lending_node(8),
            &Default::default()
        )
        .is_err()
    );
}
#[test]
fn w11_conformance_keeps_ordinary_boundaries_and_meaningful_large_tolerances() {
    let c = resolve(spec(4));
    let m = market(10.0, 0.0, 0.0, 0.0);
    let mut r = price_tf_lattice(
        &c,
        &m,
        &TfLatticeConfig::default(),
        &DiagnosticsRequest::default(),
    )
    .unwrap();
    for (actual, expected, tolerance, passes) in [
        (f64::MAX, -f64::MAX, 1.5, false),
        (f64::MAX, -f64::MAX, 3.0, true),
        (f64::MAX, f64::MAX, 0.0, true),
        (11.0, 10.0, 1.0 / 11.0, true),
        (11.0, 10.0, 0.09, false),
    ] {
        r.total_price = actual;
        let case = ConformanceCase::new(
            "safe-compare",
            Some(expected),
            None,
            tolerance,
            canonical_event_trace(&c),
        )
        .unwrap();
        let report = case.evaluate(&c, Some(&r), None);
        assert_eq!(report.passed, passes);
        assert!(report.tf.unwrap().relative_error.unwrap().is_finite());
    }
}

#[test]
fn w11_joint_closed_registration_defers_title_and_actual_t1_availability() {
    let (_, eb, cfg, nodes) = v11_joint_fixture(1000);
    let mut sp = spec(4);
    sp.maturity_redemption_pct = 100.0;
    sp.conversion.settlement_lag_days = 1;
    let cb = resolve(sp);
    let mut state = cfg.initial.clone();
    for n in &nodes[..3] {
        let actions = n
            .stages
            .iter()
            .map(|s| (s.actor.clone(), s.actions[0].1.clone()))
            .collect::<Vec<_>>();
        state = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &state, n, &actions)
            .unwrap()
            .state;
    }
    assert_eq!(state.pending_deliveries.len(), 1);
    assert_eq!(state.share_lots.iter().map(|l| l.shares).sum::<u64>(), 100);
    let mut closed = nodes[3].clone();
    closed.at = w10_at(9, 2);
    closed.cash_open = false;
    closed.securities_open = false;
    state = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &state, &closed, &[])
        .unwrap()
        .state;
    assert_eq!(state.pending_deliveries.len(), 1);
    let mut open = nodes[3].clone();
    open.at = w10_at(10, 0);
    let registered =
        advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &state, &open, &[]).unwrap();
    assert!(registered.state.pending_deliveries.is_empty());
    let title = registered
        .state
        .share_lots
        .iter()
        .find(|l| l.residual_owner == v11_actor("H"))
        .unwrap();
    assert_eq!(title.registered_at, open.at);
    assert_eq!(title.transferable_from, d(11));
}
#[test]
fn w11_joint_resumed_overdue_debt_is_incomplete_but_retired_root_is_supported() {
    let (cb, eb, mut cfg, nodes) = v11_joint_fixture(1000);
    cfg.initial.last_processed = Some(w10_at(12, 1));
    let mut node = nodes[3].clone();
    node.at = w10_at(15, 0);
    let profile = ExactProfileV11 {
        choices: Default::default(),
    };
    let cert = verify_dual_cb_eb_control_deviation_v11(
        &cb,
        &eb,
        &cfg,
        &[node.clone()],
        &profile,
        &v11_limits(),
    )
    .unwrap();
    assert_eq!(cert.epsilon_equilibrium, None);
    assert!(
        solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &[node.clone()]).is_err()
    );
    cfg.initial.cb_units.clear();
    cfg.initial.eb_units.clear();
    cfg.initial.retired_cb_units = 2;
    cfg.initial.retired_eb_units = 1;
    let solved =
        solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &[node.clone()]).unwrap();
    assert_eq!(
        verify_dual_cb_eb_control_deviation_v11(
            &cb,
            &eb,
            &cfg,
            &[node],
            &solved.policy,
            &v11_limits()
        )
        .unwrap()
        .epsilon_equilibrium,
        Some(true)
    );
}

#[test]
fn w11_joint_rejects_unmodeled_default_and_respects_contractual_conversion_admission() {
    let (mut cb, eb, cfg, nodes) = v11_joint_fixture(1000);
    cb.spec.spec.default_terms.default_date = Some(d(9));
    assert!(solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).is_err());
    cb.spec.spec.default_terms.default_date = None;
    let mut state = cfg.initial.clone();
    for n in &nodes[..2] {
        state = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &state, n, &[])
            .unwrap()
            .state;
    }
    cb.spec.spec.conversion.minimum_units = 3.0;
    assert!(
        advance_dual_cb_eb_control_state_v11(
            &cb,
            &eb,
            &cfg,
            &state,
            &nodes[2],
            &[(v11_actor("H"), DualCbEbActionV11::ConvertCb { units: 2 })]
        )
        .is_err()
    );
    cb.spec.spec.conversion.minimum_units = 1.0;
    cb.spec.spec.transfer_restrictions.restricted = true;
    assert!(
        advance_dual_cb_eb_control_state_v11(
            &cb,
            &eb,
            &cfg,
            &state,
            &nodes[2],
            &[(v11_actor("H"), DualCbEbActionV11::ConvertCb { units: 2 })]
        )
        .is_err()
    );
}

#[test]
fn w12_repair_chance_subgame_false_certificate() {
    let (cb, eb, mut cfg, mut nodes) = v11_joint_fixture(1000);
    cfg.issued_eb_units = 0;
    cfg.initial.eb_units.clear();
    cfg.initial.issuer_cash_fen = 20000;
    cfg.initial.issuer_noncash_value_fen = 100006;
    for n in &mut nodes {
        n.issuer_noncash_value_fen = 100006;
    }
    nodes[0].successors[0].discount = w10_ratio(1, 100);
    nodes[1].successors[0].discount = w10_ratio(10, 1);
    nodes[2].stages = vec![DualCbEbStageV11 {
        actor: v11_actor("H"),
        actions: vec![
            ("convert".into(), DualCbEbActionV11::ConvertCb { units: 2 }),
            ("wait".into(), DualCbEbActionV11::Wait),
        ],
    }];
    nodes[3].at = w10_at(12, 0);
    let mut p = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes)
        .unwrap()
        .policy;
    for (k, v) in &mut p.choices {
        if k.actor == v11_actor("H") {
            *v = "wait".into();
        }
    }
    let mut limits = v11_limits();
    limits.epsilon_fen = w10_ratio(2, 1);
    let cert =
        verify_dual_cb_eb_control_deviation_v11(&cb, &eb, &cfg, &nodes, &p, &limits).unwrap();
    let dev = cert
        .actors
        .iter()
        .find(|a| a.actor == v11_actor("H"))
        .unwrap();

    assert_eq!(dev.root_gain_fen, w10_ratio(1, 10));
    assert_eq!(dev.max_subgame_gain_fen, w10_ratio(10, 1));
    assert_eq!(cert.epsilon_equilibrium, Some(false));
}
#[test]
fn w12_repair_pending_bonus_second_split() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.external_registered_shares = 0;
    cfg.initial.holders[0].registered_lots = vec![w10_registered(10)];
    let mut first = w10_corporate(
        CorporateAction::BonusOrSplit {
            effective_date: d(8),
            factor: 2.0,
            source_id: "first".into(),
        },
        8,
    );
    first.stock_registration_at = w10_at(10, 3);
    let second = w10_corporate(
        CorporateAction::BonusOrSplit {
            effective_date: d(9),
            factor: 2.0,
            source_id: "second".into(),
        },
        9,
    );
    cfg.corporate_actions = vec![first, second];
    let mut s = cfg.initial.clone();
    for day in [8, 9, 10] {
        let t = advance_cb_multi_block_lending_state(&c, &cfg, &s, &w10_cb_node(day), &[]).unwrap();
        w10_zero(&t);
        s = t.state;
    }
    let shares = s.holders[0]
        .registered_lots
        .iter()
        .map(|l| l.shares)
        .sum::<u64>();

    assert_eq!(shares, 40);
    assert_eq!(s.issuer.conversion_price_fen, 250);
}
#[test]
fn w12_repair_legacy_chance_subgame() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.external_registered_shares = 0;
    cfg.initial.holders[0].registered_lots = vec![w10_registered(10)];
    let mut nodes = [8, 9, 10, 11].map(w10_cb_node);
    for (i, n) in nodes.iter_mut().enumerate().take(3) {
        n.execution.successors = vec![(i + 1, 1.0)];
    }
    nodes[2].execution.stock_bid_fen = 1100;
    nodes[2].execution.stock_ask_fen = 1100;
    nodes[3].execution.stock_bid_fen = 1000;
    nodes[3].execution.stock_ask_fen = 1000;
    nodes[2].stages = vec![CbLendingStageV10 {
        actor: InstitutionalActor::CbHolder("H".into()),
        actions: vec![
            (
                "sell".into(),
                w10_trade(
                    "H",
                    CbInstitutionalLendingAction {
                        sell_owned_shares: 10,
                        ..Default::default()
                    },
                ),
            ),
            ("wait".into(), w10_trade("H", Default::default())),
        ],
    }];
    let mut wire = serde_json::to_value(market(10.0, 0.0, 0.0, 0.0)).unwrap();
    wire["discount_curve"][1] = serde_json::json!([1.0 / 365.0, 2.0 / 365.0, 3.0 / 365.0, 1.0]);
    wire["discount_curve"][2] = serde_json::json!([0.01, 0.1, 0.1, 0.1]);
    let m: ConvertibleMarketSnapshot = serde_json::from_value(wire).unwrap();
    let mut solved =
        solve_cb_multi_block_lending_and_corporate_action_game(&c, &m, &cfg, &nodes).unwrap();
    for d in &mut solved.policy.decisions {
        if d.actor == InstitutionalActor::CbHolder("H".into()) {
            d.action_id = "wait".into();
        }
    }
    let cert = verify_cb_institutional_lending_equilibrium_deviation(
        &c,
        &m,
        CbLendingDeviationProblem::MultiBlock {
            config: &cfg,
            nodes: &nodes,
            policy: &solved.policy,
        },
        &InstitutionalDeviationConfig {
            scope: DeviationScope::RootAndAllFeasibleSubgames,
            epsilon_cny: 20.0,
            max_histories: 10000,
            max_action_evaluations: 10000,
            max_depth: 64,
        },
    )
    .unwrap();

    assert_eq!(cert.epsilon_equilibrium, Some(false));
}
#[test]
fn w12_repair_maturity_conversion_preempted() {
    let (cb, eb, mut cfg, nodes) = v11_joint_fixture(1000);
    cfg.initial.issuer_cash_fen = 20000;
    cfg.initial.trust_cash_fen = 10000;
    let mut s = cfg.initial.clone();
    for n in &nodes[..2] {
        s = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &s, n, &[])
            .unwrap()
            .state;
    }
    let mut last = nodes[2].clone();
    last.at = w10_at(12, 0);
    last.successors.clear();
    assert!(cb.conversion_is_available(d(12)) && eb.conversion_is_available(d(12)));
    for (a, x) in [
        (v11_actor("H"), DualCbEbActionV11::ConvertCb { units: 2 }),
        (v11_actor("E"), DualCbEbActionV11::ExchangeEb { units: 1 }),
    ] {
        let r = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &s, &last, &[(a, x)]);

        assert!(r.is_ok(), "{r:?}");
    }
    let t = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &s, &last, &[]).unwrap();
    assert_eq!(t.state.actor_cash_fen[&v11_actor("H")], 20000);
    assert_eq!(t.state.actor_cash_fen[&v11_actor("E")], 10000);
}
#[test]
fn w12_repair_closed_pledge_registration() {
    let (cb, eb, mut cfg, mut nodes) = v11_joint_fixture(1000);
    cfg.facilities.push(JointFacilityOfferV11 {
        facility_id: "F".into(),
        lender: v11_actor("L"),
        borrower: v11_actor("C"),
        advance_fen: 100,
        repayment_fen: 100,
        funding_at: nodes[2].at.clone(),
        repayment_at: w10_at(9, 0),
        collateral_lots: vec!["free30".into()],
        max_ltv: w10_ratio(1, 2),
    });
    let mut s = cfg.initial.clone();
    for n in &nodes[..2] {
        s = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &s, n, &[])
            .unwrap()
            .state;
    }
    nodes[2].securities_open = false;
    let result = advance_dual_cb_eb_control_state_v11(
        &cb,
        &eb,
        &cfg,
        &s,
        &nodes[2],
        &[
            (
                v11_actor("C"),
                DualCbEbActionV11::RequestFacility {
                    facility_id: "F".into(),
                },
            ),
            (
                v11_actor("L"),
                DualCbEbActionV11::ConsentFacility {
                    facility_id: "F".into(),
                    accept: true,
                },
            ),
        ],
    );
    assert!(result.is_err());
}
#[test]
fn w12_repair_reset_tick_grid() {
    let (_, eb, cfg, nodes) = v11_joint_fixture(1000);
    let mut sp = spec(4);
    sp.maturity_redemption_pct = 100.0;
    sp.conversion_settlement.price_decimals = 1;
    let cb = resolve(sp);
    let s = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &cfg.initial, &nodes[0], &[])
        .unwrap()
        .state;
    let result = advance_dual_cb_eb_control_state_v11(
        &cb,
        &eb,
        &cfg,
        &s,
        &nodes[1],
        &[
            (
                v11_actor("C"),
                DualCbEbActionV11::ProposeReset { strike_fen: 505 },
            ),
            (
                v11_actor("C"),
                DualCbEbActionV11::VoteReset { approve: true },
            ),
            (
                v11_actor("O"),
                DualCbEbActionV11::VoteReset { approve: true },
            ),
        ],
    );
    assert!(result.is_err());
}
#[test]
fn w12_repair_resumed_cb_frozen_basis() {
    let (_, eb, cfg, nodes) = v11_joint_fixture(1000);
    let mut sp = spec(4);
    sp.maturity_redemption_pct = 100.0;
    sp.conversion.settlement_lag_days = 1;
    let cb = resolve(sp);
    let mut s = cfg.initial.clone();
    for n in &nodes[..2] {
        s = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &s, n, &[])
            .unwrap()
            .state;
    }
    s = advance_dual_cb_eb_control_state_v11(
        &cb,
        &eb,
        &cfg,
        &s,
        &nodes[2],
        &[(v11_actor("H"), DualCbEbActionV11::ConvertCb { units: 1 })],
    )
    .unwrap()
    .state;
    assert_eq!(s.pending_deliveries[0].shares, 10);
    s.pending_deliveries[0].shares = 20;
    s.issued_cb_conversion_shares = 20;
    let mut n = nodes[3].clone();
    n.at = w10_at(9, 2);
    assert!(advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &s, &n, &[]).is_err());
}

fn c12_at(day: u8, minute: u16) -> CbCliffInstantV12 {
    CbCliffInstantV12 {
        date: d(day),
        minute,
        phase_order: 0,
        sequence: 0,
    }
}
fn c12_cash(free: u128) -> CbCliffCashAccountV12 {
    CbCliffCashAccountV12 {
        free: ExactRatio::integer(free),
        ..Default::default()
    }
}
fn c12_rules() -> CbCliffTradingRulesV12 {
    CbCliffTradingRulesV12 {
        regime: CbCliffRegimeV12::SsePublic2025,
        listing_date: d(3),
        issue_price_fen: ExactRatio::integer(10000),
        reference_price_fen: ExactRatio::integer(12500),
        cb_tick_fen: ExactRatio::new(1, 10).unwrap(),
        stock_tick_fen: ExactRatio::integer(1),
        bond_buy_lot: 10,
        odd_lot_sale: true,
        conversion_lot: 1,
        allow_broker_inventory: true,
        allow_historical_csf: false,
        deterministic_halts: true,
    }
}
fn c12_node(day: u8, minute: u16) -> CbCliffNodeV12 {
    CbCliffNodeV12 {
        at: c12_at(day, minute),
        phase: CbCliffPhaseV12::Continuous,
        bond_trading: true,
        stock_trading: true,
        conversion_open: true,
        securities_open: true,
        cash_open: true,
        reference_price_fen: None,
        announced_resume_at: None,
        quotes: vec![],
        buyin_quote_id: None,
        stock_mark_fen: ExactRatio::integer(1300),
        stages: vec![],
        successors: vec![],
    }
}
fn c12_quote(
    id: &str,
    bond: bool,
    ask: bool,
    price: ExactRatio,
    at: CbCliffInstantV12,
) -> CbCliffQuoteV12 {
    CbCliffQuoteV12 {
        quote_id: id.into(),
        counterparty: v11_actor("M"),
        bond,
        ask,
        price_fen: price,
        depth: 1000,
        from: at.clone(),
        through: at,
    }
}
fn c12_fixture() -> (
    ResolvedConvertibleBond,
    CbCliffConfigV12,
    Vec<CbCliffNodeV12>,
) {
    let mut sp = spec(8);
    sp.maturity_redemption_pct = 100.0;
    let c = resolve(sp);
    let rules = c12_rules();
    let schedule = build_cb_redemption_cliff_schedule_v12(
        &c.calendar,
        &rules,
        c12_at(12, 900),
        c12_at(15, 900),
        c12_at(15, 900),
    )
    .unwrap();
    let mut cash = std::collections::BTreeMap::from([
        (v11_actor("H"), c12_cash(5000)),
        (v11_actor("L"), c12_cash(3000)),
        (v11_actor("M"), c12_cash(1000000)),
        (v11_actor("issuer"), c12_cash(1000000)),
        (v11_actor("service"), c12_cash(0)),
        (v11_actor("R"), c12_cash(0)),
    ]);
    cash.get_mut(&v11_actor("H")).unwrap().restricted = ExactRatio::integer(130000);
    let loan = CbCliffLoanV12 {
        loan_id: "loan".into(),
        borrower: v11_actor("H"),
        lender: v11_actor("L"),
        source: CbLenderSource::BrokerInventory,
        shares: 100,
        returned: 0,
        restricted_proceeds_fen: ExactRatio::integer(130000),
        margin_fen: ExactRatio::integer(0),
        earliest_return: c12_at(11, 900),
        maturity_at: c12_at(15, 900),
        decision_at: c12_at(10, 790),
        recall_due: c12_at(11, 900),
        extension_due: c12_at(15, 900),
        extension_fee_fen: ExactRatio::integer(1000),
        service_actor: v11_actor("service"),
        extension_service_fee_fen: ExactRatio::integer(3000),
        buyin_charge_fen: ExactRatio::integer(5000),
        recalled: false,
        extended: false,
        forced_buyin: false,
        defaulted: false,
    };
    let initial = CbCliffStateV12 {
        last_at: None,
        issued_bond_units: 11,
        active_units: std::collections::BTreeMap::from([(v11_actor("H"), 10), (v11_actor("R"), 1)]),
        conversions: vec![],
        redemptions: vec![],
        retired_converted: 0,
        retired_redeemed: 0,
        original_shares: 100,
        committed_new_shares: 0,
        share_lots: vec![CbCliffShareLotV12 {
            lot_id: "market100".into(),
            owner: v11_actor("M"),
            beneficial_owner: v11_actor("M"),
            shares: 100,
            source: "short-sale".into(),
            registered_at: c12_at(8, 900),
            sale_eligible_at: c12_at(9, 0),
            return_eligible_at: c12_at(9, 0),
            encumbered: false,
        }],
        loans: vec![loan],
        orders: vec![],
        quote_filled: Default::default(),
        halt: CbCliffHaltStateV12 {
            session_date: d(9),
            up20: false,
            down20: false,
            up30: false,
            down30: false,
            reason: None,
            stopped_at: None,
            resume_at: None,
            phase: CbCliffPhaseV12::Continuous,
            last_matched_price_fen: None,
        },
        cash,
        processed_events: Default::default(),
        passive_loss_fen: Default::default(),
        unresolved: Default::default(),
    };
    let clocks = std::collections::BTreeMap::from([
        (
            c12_at(10, 790),
            (c12_at(11, 0), c12_at(11, 0), c12_at(11, 0)),
        ),
        (
            c12_at(12, 900),
            (c12_at(15, 0), c12_at(15, 0), c12_at(15, 0)),
        ),
    ]);
    let cfg = CbCliffConfigV12 {
        initial,
        rules,
        schedule,
        issuer: v11_actor("issuer"),
        fee_recipient: v11_actor("service"),
        actors: vec![v11_actor("H"), v11_actor("L")],
        passive_blocks: vec![CbCliffPassiveBlockV12 {
            owner: v11_actor("R"),
            units: 1,
            election_at: None,
        }],
        principal_per_unit_fen: ExactRatio::integer(10000),
        strike_fen: ExactRatio::integer(1000),
        redemption_per_unit_fen: ExactRatio::integer(10000),
        redemption_tax_fee_per_unit_fen: ExactRatio::integer(0),
        conversion_clocks: clocks,
        loan_offers: vec![],
        credit_lines: Default::default(),
        max_histories: 100000,
        max_actions_per_stage: 8,
        max_depth: 128,
    };
    let mut nodes = vec![
        c12_node(9, 790),
        c12_node(10, 790),
        c12_node(11, 900),
        c12_node(12, 900),
        c12_node(15, 900),
        c12_node(15, 901),
    ];
    for i in 0..nodes.len() - 1 {
        nodes[i].successors = vec![ExactEdgeV11 {
            child: i + 1,
            probability: ExactRatio::integer(1),
            discount: ExactRatio::integer(1),
        }];
    }
    nodes[0].quotes = vec![
        c12_quote(
            "exit",
            true,
            false,
            ExactRatio::integer(12500),
            nodes[0].at.clone(),
        ),
        c12_quote(
            "early-cover",
            false,
            true,
            ExactRatio::integer(1300),
            nodes[0].at.clone(),
        ),
    ];
    nodes[0].stages = vec![
        CbCliffStageV12 {
            actor: v11_actor("H"),
            actions: vec![
                ("hold".into(), CbCliffActionV12::Wait),
                (
                    "sell".into(),
                    CbCliffActionV12::HitQuote {
                        quote_id: "exit".into(),
                        units: 10,
                    },
                ),
            ],
        },
        CbCliffStageV12 {
            actor: v11_actor("H"),
            actions: vec![
                (
                    "cover".into(),
                    CbCliffActionV12::HitQuote {
                        quote_id: "early-cover".into(),
                        units: 100,
                    },
                ),
                ("wait".into(), CbCliffActionV12::Wait),
            ],
        },
    ];
    nodes[1].stages = vec![
        CbCliffStageV12 {
            actor: v11_actor("L"),
            actions: vec![
                (
                    "recall".into(),
                    CbCliffActionV12::Recall {
                        loan_id: "loan".into(),
                    },
                ),
                (
                    "extend".into(),
                    CbCliffActionV12::Extend {
                        loan_id: "loan".into(),
                    },
                ),
            ],
        },
        CbCliffStageV12 {
            actor: v11_actor("H"),
            actions: vec![
                (
                    "early".into(),
                    CbCliffActionV12::Convert {
                        election_id: "early".into(),
                        units: 10,
                    },
                ),
                ("late".into(), CbCliffActionV12::Wait),
            ],
        },
    ];
    nodes[2].quotes = vec![c12_quote(
        "buyin",
        false,
        true,
        ExactRatio::integer(1300),
        nodes[2].at.clone(),
    )];
    nodes[2].buyin_quote_id = Some("buyin".into());
    nodes[3].stages = vec![CbCliffStageV12 {
        actor: v11_actor("H"),
        actions: vec![
            (
                "convert".into(),
                CbCliffActionV12::Convert {
                    election_id: "late".into(),
                    units: 10,
                },
            ),
            ("wait".into(), CbCliffActionV12::Wait),
        ],
    }];
    nodes[4].quotes = vec![c12_quote(
        "late-cover",
        false,
        true,
        ExactRatio::integer(1300),
        nodes[4].at.clone(),
    )];
    nodes[4].buyin_quote_id = Some("late-cover".into());
    nodes[5].quotes = vec![c12_quote(
        "sale",
        false,
        false,
        ExactRatio::integer(1300),
        nodes[5].at.clone(),
    )];
    nodes[5].stages = vec![CbCliffStageV12 {
        actor: v11_actor("H"),
        actions: vec![
            (
                "sell".into(),
                CbCliffActionV12::HitQuote {
                    quote_id: "sale".into(),
                    units: 100,
                },
            ),
            ("wait".into(), CbCliffActionV12::Wait),
        ],
    }];
    (c, cfg, nodes)
}
#[test]
fn w12_cliff_exact_forced_unwind_equilibrium_and_whole_strategy_deviation() {
    let (c, cfg, nodes) = c12_fixture();
    let result = solve_cb_redemption_cliff_unwind_game_v12(&c, &cfg, &nodes).unwrap();
    assert_eq!(
        result.values_fen[&v11_actor("H")],
        ExactValueV11::new(135000, 1).unwrap()
    );
    assert_eq!(
        result.values_fen[&v11_actor("L")],
        ExactValueV11::new(133000, 1).unwrap()
    );
    assert_eq!(
        result.values_fen[&v11_actor("R")],
        ExactValueV11::new(10000, 1).unwrap()
    );
    let mut limits = v11_limits();
    limits.max_histories = 100000;
    limits.max_action_evaluations = 100000;
    limits.max_depth = 128;
    let cert = verify_cb_redemption_cliff_deviation_v12(&c, &cfg, &nodes, &result.policy, &limits)
        .unwrap();
    assert_eq!(cert.epsilon_equilibrium, Some(true));
    let passive = cert
        .actors
        .iter()
        .find(|a| a.actor == v11_actor("R"))
        .expect("passive economic actor is accounted for");
    assert_eq!(passive.root_gain_fen, ExactRatio::integer(0));
    assert_eq!(passive.max_subgame_gain_fen, ExactRatio::integer(0));
    let mut bad = result.policy.clone();
    for (key, action) in &mut bad.choices {
        if key.node == 0 && key.stage == 0 {
            *action = "sell".into();
        }
    }
    limits.scope = CertificateScopeV11::Root;
    let deviation =
        verify_cb_redemption_cliff_deviation_v12(&c, &cfg, &nodes, &bad, &limits).unwrap();
    assert_eq!(
        deviation
            .actors
            .iter()
            .find(|a| a.actor == v11_actor("H"))
            .unwrap()
            .root_gain_fen,
        ExactRatio::integer(5000)
    );
    for (eps, expected) in [(4999, false), (5000, true)] {
        limits.epsilon_fen = ExactRatio::integer(eps);
        assert_eq!(
            verify_cb_redemption_cliff_deviation_v12(&c, &cfg, &nodes, &bad, &limits)
                .unwrap()
                .epsilon_equilibrium,
            Some(expected)
        );
    }
    let mut bad = result.policy.clone();
    for (key, action) in &mut bad.choices {
        if key.actor == v11_actor("L") {
            *action = "extend".into();
        }
    }
    limits.epsilon_fen = ExactRatio::integer(0);
    let cert = verify_cb_redemption_cliff_deviation_v12(&c, &cfg, &nodes, &bad, &limits).unwrap();
    assert_eq!(
        cert.actors
            .iter()
            .find(|a| a.actor == v11_actor("L"))
            .unwrap()
            .root_gain_fen,
        ExactRatio::integer(2000)
    );
    let key = bad
        .choices
        .keys()
        .find(|k| {
            k.history
                .iter()
                .any(|h| matches!(h,HistoryStepV11::Choose{action_id,..} if action_id=="extend"))
        })
        .unwrap()
        .clone();
    bad.choices.remove(&key);
    assert_eq!(
        verify_cb_redemption_cliff_deviation_v12(&c, &cfg, &nodes, &bad, &limits)
            .unwrap()
            .epsilon_equilibrium,
        None
    );
}
#[test]
fn w12_cliff_transition_conservation_retail_diagnostic_and_cutoff() {
    let (c, cfg, nodes) = c12_fixture();
    let mut s = cfg.initial.clone();
    let choices = [
        vec![],
        vec![
            (
                v11_actor("L"),
                CbCliffActionV12::Recall {
                    loan_id: "loan".into(),
                },
            ),
            (
                v11_actor("H"),
                CbCliffActionV12::Convert {
                    election_id: "early".into(),
                    units: 10,
                },
            ),
        ],
        vec![],
        vec![],
        vec![],
        vec![],
    ];
    for (n, acts) in nodes.iter().zip(choices) {
        let t = advance_cb_redemption_cliff_state_v12(&c, &cfg, &s, n, &acts).unwrap();
        assert_eq!(
            (
                t.cash_residual_fen.numerator,
                t.title_residual,
                t.bond_residual,
                t.loan_residual
            ),
            (0, 0, 0, 0)
        );
        s = t.state;
    }
    assert_eq!(
        s.passive_loss_fen[&v11_actor("R")],
        ExactRatio::integer(3000)
    );
    assert_eq!(s.cash[&v11_actor("H")].free, ExactRatio::integer(135000));
    let mut n = nodes[0].clone();
    n.at = c12_at(10, 790);
    n.quotes[0].from = n.at.clone();
    n.quotes[0].through = n.at.clone();
    assert!(
        advance_cb_redemption_cliff_state_v12(
            &c,
            &cfg,
            &cfg.initial,
            &n,
            &[(
                v11_actor("H"),
                CbCliffActionV12::HitQuote {
                    quote_id: "exit".into(),
                    units: 10
                }
            )]
        )
        .is_err()
    );
}
#[test]
fn w12_cliff_calendar_2022_tick_halves_and_price_admission() {
    let cal = ChinaExchangeCalendar::sse_2005_2026().unwrap();
    let at = |day, minute| CbCliffInstantV12 {
        date: Date::from_ymd(2022, 9, day).unwrap(),
        minute,
        phase_order: 0,
        sequence: 0,
    };
    let mut rules = c12_rules();
    rules.listing_date = Date::from_ymd(2022, 1, 4).unwrap();
    let s =
        build_cb_redemption_cliff_schedule_v12(&cal, &rules, at(22, 900), at(23, 900), at(23, 901))
            .unwrap();
    assert_eq!(s.last_trade_at.date, at(19, 0).date);
    assert_eq!(s.stop_trade_at.date, at(20, 0).date);
    let (c, mut cfg, mut nodes) = c12_fixture();
    cfg.initial.loans.clear();
    cfg.initial
        .cash
        .get_mut(&v11_actor("H"))
        .unwrap()
        .restricted = ExactRatio::integer(0);
    cfg.rules.reference_price_fen = ExactRatio::new(100001, 10).unwrap();
    // 1.2 * 10000.1 = 12000.12 rounds to 12000.1, not 12000.2.
    for (price, ok) in [
        (ExactRatio::new(120001, 10).unwrap(), true),
        (ExactRatio::new(120002, 10).unwrap(), false),
        (ExactRatio::new(1000001, 100).unwrap(), false),
    ] {
        nodes[0].quotes[0].price_fen = price;
        assert_eq!(
            advance_cb_redemption_cliff_state_v12(
                &c,
                &cfg,
                &cfg.initial,
                &nodes[0],
                &[(
                    v11_actor("H"),
                    CbCliffActionV12::HitQuote {
                        quote_id: "exit".into(),
                        units: 10
                    }
                )]
            )
            .is_ok(),
            ok
        );
    }
    let a = ExactRatio::new(u128::MAX - 1, u128::MAX).unwrap();
    let b = ExactRatio::new(u128::MAX - 2, u128::MAX - 1).unwrap();
    assert!(a.checked_cmp(&b).unwrap().is_gt());
    assert!(
        ExactValueV11::new(i128::MAX, u128::MAX)
            .unwrap()
            .checked_cmp(&ExactValueV11::new(i128::MAX - 1, u128::MAX - 1).unwrap())
            .unwrap()
            .is_gt()
    );
    assert!(
        ExactValueV11::new(i128::MAX, 1)
            .unwrap()
            .checked_add(&ExactValueV11::new(1, 1).unwrap())
            .is_err()
    );
}
#[test]
fn w12_cliff_first_day_single_fire_halts_and_szse_bounds() {
    let (c, mut cfg, mut nodes) = c12_fixture();
    cfg.initial.loans.clear();
    cfg.initial
        .cash
        .get_mut(&v11_actor("H"))
        .unwrap()
        .restricted = ExactRatio::integer(0);
    cfg.initial.active_units.insert(v11_actor("H"), 100);
    cfg.initial.issued_bond_units = 101;
    cfg.rules.listing_date = d(9);
    cfg.rules.reference_price_fen = ExactRatio::integer(10000);
    let action = |id: &str| {
        vec![(
            v11_actor("H"),
            CbCliffActionV12::HitQuote {
                quote_id: id.into(),
                units: 10,
            },
        )]
    };
    for (price, halt, thirty) in [
        (119999, false, false),
        (120000, true, false),
        (130000, true, true),
        (80000, true, false),
        (70000, true, true),
    ] {
        nodes[0].quotes = vec![c12_quote(
            "q",
            true,
            false,
            ExactRatio::new(price, 10).unwrap(),
            nodes[0].at.clone(),
        )];
        let t =
            advance_cb_redemption_cliff_state_v12(&c, &cfg, &cfg.initial, &nodes[0], &action("q"))
                .unwrap();
        assert_eq!(t.state.halt.resume_at.is_some(), halt);
        if halt {
            assert_eq!(
                t.state.halt.resume_at.as_ref().unwrap().minute,
                if thirty { 897 } else { 820 }
            );
        }
    }
    nodes[0].quotes = vec![c12_quote(
        "q",
        true,
        false,
        ExactRatio::integer(12000),
        nodes[0].at.clone(),
    )];
    let t = advance_cb_redemption_cliff_state_v12(&c, &cfg, &cfg.initial, &nodes[0], &action("q"))
        .unwrap();
    let mut next = nodes[0].clone();
    next.at = c12_at(9, 800);
    next.quotes = vec![c12_quote(
        "q2",
        true,
        false,
        ExactRatio::integer(12000),
        next.at.clone(),
    )];
    assert!(
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &t.state, &next, &action("q2")).is_err()
    );
    next.at = c12_at(9, 820);
    next.quotes[0].from = next.at.clone();
    next.quotes[0].through = next.at.clone();
    let t =
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &t.state, &next, &action("q2")).unwrap();
    assert!(t.state.halt.resume_at.is_none());
    assert!(t.state.halt.up20);
    cfg.rules.regime = CbCliffRegimeV12::SzsePublic2025;
    let mut sp = c.spec.spec.clone();
    sp.venue = Venue::Szse;
    let c = resolve(sp);
    assert!(
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &cfg.initial, &nodes[0], &action("q"))
            .is_err()
    );
    nodes[0].phase = CbCliffPhaseV12::OpeningAuction;
    nodes[0].at = c12_at(9, 560);
    nodes[0].quotes[0].from = nodes[0].at.clone();
    nodes[0].quotes[0].through = nodes[0].at.clone();
    assert!(
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &cfg.initial, &nodes[0], &action("q"))
            .is_ok()
    );
}

#[test]
fn w12_joint_same_day_successors_preserve_final_elections_without_cash() {
    let (cb, eb, mut cfg, mut nodes) = v11_joint_fixture(1000);
    cfg.initial.issuer_cash_fen = 0;
    cfg.initial.trust_cash_fen = 0;
    nodes[2].at = w10_at(12, 0);
    nodes[2].stages = vec![DualCbEbStageV11 {
        actor: v11_actor("H"),
        actions: vec![("convert".into(), DualCbEbActionV11::ConvertCb { units: 2 })],
    }];
    nodes[3].at = w10_at(12, 1);
    nodes[3].stages = vec![DualCbEbStageV11 {
        actor: v11_actor("E"),
        actions: vec![(
            "exchange".into(),
            DualCbEbActionV11::ExchangeEb { units: 1 },
        )],
    }];
    let mut terminal = nodes[3].clone();
    terminal.at = w10_at(15, 0);
    terminal.stages.clear();
    terminal.successors.clear();
    nodes[3].successors = vec![ExactEdgeV11 {
        child: 4,
        probability: ExactRatio::integer(1),
        discount: ExactRatio::integer(1),
    }];
    nodes.push(terminal);
    let solved = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).unwrap();
    assert_eq!(
        verify_dual_cb_eb_control_deviation_v11(
            &cb,
            &eb,
            &cfg,
            &nodes,
            &solved.policy,
            &v11_limits()
        )
        .unwrap()
        .epsilon_equilibrium,
        Some(true)
    );
    let mut s = cfg.initial.clone();
    for n in &nodes[..2] {
        s = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &s, n, &[])
            .unwrap()
            .state;
    }
    let mut last = nodes[2].clone();
    last.successors.clear();
    assert!(advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &s, &last, &[]).is_err());
    let t = advance_dual_cb_eb_control_state_v11(
        &cb,
        &eb,
        &cfg,
        &s,
        &last,
        &[
            (v11_actor("H"), DualCbEbActionV11::ConvertCb { units: 2 }),
            (v11_actor("E"), DualCbEbActionV11::ExchangeEb { units: 1 }),
        ],
    )
    .unwrap();
    assert_eq!(t.state.issued_cb_conversion_shares, 20);
}
#[test]
fn w12_cliff_t0_bonds_t1_shares_and_checkpoint_authentication() {
    let (c, mut cfg, mut nodes) = c12_fixture();
    cfg.initial.loans.clear();
    cfg.initial.cash.insert(v11_actor("H"), c12_cash(200000));
    cfg.initial.active_units.insert(v11_actor("H"), 0);
    cfg.initial.active_units.insert(v11_actor("M"), 10);
    nodes[0].quotes = vec![
        c12_quote(
            "buy",
            true,
            true,
            ExactRatio::integer(10000),
            nodes[0].at.clone(),
        ),
        c12_quote(
            "sell",
            true,
            false,
            ExactRatio::integer(10000),
            nodes[0].at.clone(),
        ),
    ];
    let t = advance_cb_redemption_cliff_state_v12(
        &c,
        &cfg,
        &cfg.initial,
        &nodes[0],
        &[
            (
                v11_actor("H"),
                CbCliffActionV12::HitQuote {
                    quote_id: "buy".into(),
                    units: 10,
                },
            ),
            (
                v11_actor("H"),
                CbCliffActionV12::HitQuote {
                    quote_id: "sell".into(),
                    units: 10,
                },
            ),
        ],
    )
    .unwrap();
    assert_eq!(t.state.active_units[&v11_actor("H")], 0);
    assert_eq!(
        t.state.cash[&v11_actor("H")].free,
        ExactRatio::integer(200000)
    );
    cfg.initial.active_units.insert(v11_actor("H"), 10);
    cfg.initial.active_units.insert(v11_actor("M"), 0);
    cfg.conversion_clocks.insert(
        nodes[0].at.clone(),
        (nodes[0].at.clone(), c12_at(10, 0), c12_at(10, 0)),
    );
    let t = advance_cb_redemption_cliff_state_v12(
        &c,
        &cfg,
        &cfg.initial,
        &nodes[0],
        &[(
            v11_actor("H"),
            CbCliffActionV12::Convert {
                election_id: "t0".into(),
                units: 10,
            },
        )],
    )
    .unwrap();
    let mut n = c12_node(9, 820);
    n.quotes = vec![c12_quote(
        "stock",
        false,
        false,
        ExactRatio::integer(1300),
        n.at.clone(),
    )];
    let sell = vec![(
        v11_actor("H"),
        CbCliffActionV12::HitQuote {
            quote_id: "stock".into(),
            units: 100,
        },
    )];
    assert!(advance_cb_redemption_cliff_state_v12(&c, &cfg, &t.state, &n, &sell).is_err());
    n.at = c12_at(10, 790);
    n.quotes[0].from = n.at.clone();
    n.quotes[0].through = n.at.clone();
    let sold = advance_cb_redemption_cliff_state_v12(&c, &cfg, &t.state, &n, &sell).unwrap();
    assert_eq!(
        sold.state.cash[&v11_actor("H")].free,
        ExactRatio::integer(330000)
    );
    let mut forged = t.state.clone();
    forged.conversions[0].shares += 1;
    assert!(advance_cb_redemption_cliff_state_v12(&c, &cfg, &forged, &n, &[]).is_err());
    let mut normal = t.state.clone();
    normal.cash.get_mut(&v11_actor("H")).unwrap().free = ExactRatio {
        numerator: 400000,
        denominator: 2,
    };
    let normal = advance_cb_redemption_cliff_state_v12(&c, &cfg, &normal, &n, &[]).unwrap();
    assert_eq!(normal.state.cash[&v11_actor("H")].free.denominator, 1);
}

#[test]
fn w12_cliff_exact_quarter_half_tick_rounding() {
    let rules = c12_rules();
    for (n, d, expected) in [
        (400001, 40, 100000),
        (200001, 20, 100001),
        (400003, 40, 100001),
    ] {
        assert_eq!(
            rules
                .round_derived_cb_bound_fen(&ExactRatio::new(n, d).unwrap())
                .unwrap(),
            ExactRatio::new(expected, 10).unwrap()
        );
    }
    assert!(
        rules
            .round_derived_cb_bound_fen(&ExactRatio {
                numerator: 1,
                denominator: 0
            })
            .is_err()
    );
}

#[test]
fn w13_cliff_ioc_partial_lots_and_specific_loan_cover() {
    let (c, mut cfg, mut nodes) = c12_fixture();
    cfg.initial.active_units.insert(v11_actor("H"), 20);
    cfg.initial.issued_bond_units = 21;
    for (depth, filled) in [(0, 0), (7, 0), (17, 10), (20, 20)] {
        nodes[0].quotes[0].depth = depth;
        let order = CbCliffOrderV12 {
            order_id: "ioc".into(),
            actor: v11_actor("H"),
            quote_id: "exit".into(),
            bond: true,
            buy: false,
            units: 20,
            limit_price_fen: ExactRatio::integer(12500),
            submitted_at: nodes[0].at.clone(),
            remaining: 20,
            cancelled: false,
        };
        let t = advance_cb_redemption_cliff_state_v12(
            &c,
            &cfg,
            &cfg.initial,
            &nodes[0],
            &[(v11_actor("H"), CbCliffActionV12::SubmitOrder(order))],
        )
        .unwrap();
        assert_eq!(t.state.active_units[&v11_actor("H")], 20 - filled);
        assert_eq!(t.state.orders[0].remaining, 20 - filled);
        assert_eq!(t.state.orders[0].cancelled, filled < 20);
        assert_eq!(
            (
                t.cash_residual_fen.numerator,
                t.title_residual,
                t.bond_residual
            ),
            (0, 0, 0)
        );
    }
    nodes[0].quotes[0].depth = 10;
    assert!(
        advance_cb_redemption_cliff_state_v12(
            &c,
            &cfg,
            &cfg.initial,
            &nodes[0],
            &[(
                v11_actor("H"),
                CbCliffActionV12::HitQuote {
                    quote_id: "exit".into(),
                    units: 20
                }
            )]
        )
        .is_err()
    );
    let mut other = cfg.initial.loans[0].clone();
    other.loan_id = "other".into();
    other.restricted_proceeds_fen = ExactRatio::integer(70000);
    cfg.initial.loans.push(other);
    cfg.initial.cash.get_mut(&v11_actor("H")).unwrap().free = ExactRatio::integer(0);
    cfg.initial
        .cash
        .get_mut(&v11_actor("H"))
        .unwrap()
        .restricted = ExactRatio::integer(200000);
    let partial = advance_cb_redemption_cliff_state_v12(
        &c,
        &cfg,
        &cfg.initial,
        &nodes[2],
        &[(
            v11_actor("H"),
            CbCliffActionV12::BuyToReturnLoan {
                loan_id: "loan".into(),
                quote_id: "buyin".into(),
                shares: 50,
            },
        )],
    )
    .unwrap();
    assert_eq!(
        partial
            .state
            .loans
            .iter()
            .find(|l| l.loan_id == "loan")
            .unwrap()
            .restricted_proceeds_fen,
        ExactRatio::integer(65000)
    );
    assert_eq!(
        partial.state.cash[&v11_actor("H")].restricted,
        ExactRatio::integer(135000)
    );
    assert_eq!(
        partial.state.cash[&v11_actor("H")].free,
        ExactRatio::integer(0)
    );
    let t = advance_cb_redemption_cliff_state_v12(
        &c,
        &cfg,
        &cfg.initial,
        &nodes[2],
        &[(
            v11_actor("H"),
            CbCliffActionV12::BuyToReturnLoan {
                loan_id: "loan".into(),
                quote_id: "buyin".into(),
                shares: 100,
            },
        )],
    )
    .unwrap();
    assert_eq!(
        t.state
            .loans
            .iter()
            .find(|l| l.loan_id == "loan")
            .unwrap()
            .returned,
        100
    );
    assert_eq!(
        t.state
            .loans
            .iter()
            .find(|l| l.loan_id == "other")
            .unwrap()
            .restricted_proceeds_fen,
        ExactRatio::integer(70000)
    );
    assert_eq!(
        t.state.cash[&v11_actor("H")].restricted,
        ExactRatio::integer(70000)
    );
    assert_eq!(t.cash_residual_fen.numerator, 0);
}
#[test]
fn w13_cliff_checkpoint_clock_and_lunch_boundaries() {
    let (c, mut cfg, mut nodes) = c12_fixture();
    let pending = advance_cb_redemption_cliff_state_v12(
        &c,
        &cfg,
        &cfg.initial,
        &nodes[1],
        &[(
            v11_actor("H"),
            CbCliffActionV12::Convert {
                election_id: "pending".into(),
                units: 10,
            },
        )],
    )
    .unwrap()
    .state;
    for field in 0..4 {
        let mut bad = pending.clone();
        let p = &mut bad.conversions[0];
        match field {
            0 => p.accepted_at = c12_at(10, 791),
            1 => p.registration_at = c12_at(10, 791),
            2 => p.sale_eligible_at = c12_at(10, 791),
            _ => p.return_eligible_at = c12_at(10, 791),
        }
        assert!(advance_cb_redemption_cliff_state_v12(&c, &cfg, &bad, &nodes[2], &[]).is_err());
    }
    cfg.initial.loans.clear();
    cfg.initial
        .cash
        .get_mut(&v11_actor("H"))
        .unwrap()
        .restricted = ExactRatio::integer(0);
    cfg.rules.listing_date = d(9);
    cfg.rules.reference_price_fen = ExactRatio::integer(10000);
    nodes[0].at = c12_at(9, 680);
    nodes[0].quotes = vec![c12_quote(
        "halt",
        true,
        false,
        ExactRatio::integer(12000),
        nodes[0].at.clone(),
    )];
    for (minute, ok) in [
        (690, false),
        (720, false),
        (780, true),
        (897, true),
        (898, false),
    ] {
        nodes[0].announced_resume_at = Some(c12_at(9, minute));
        let out = advance_cb_redemption_cliff_state_v12(
            &c,
            &cfg,
            &cfg.initial,
            &nodes[0],
            &[(
                v11_actor("H"),
                CbCliffActionV12::HitQuote {
                    quote_id: "halt".into(),
                    units: 10,
                },
            )],
        );
        assert_eq!(out.is_ok(), ok, "resume {minute}");
    }
    cfg.rules.listing_date = d(8);
    for (minute, ok) in [(690, false), (720, false), (780, true), (897, true)] {
        let mut n = c12_node(9, minute);
        n.phase = CbCliffPhaseV12::ResumptionAuction;
        n.quotes = vec![c12_quote(
            "match",
            true,
            false,
            ExactRatio::integer(10000),
            n.at.clone(),
        )];
        assert_eq!(
            advance_cb_redemption_cliff_state_v12(
                &c,
                &cfg,
                &cfg.initial,
                &n,
                &[(
                    v11_actor("H"),
                    CbCliffActionV12::HitQuote {
                        quote_id: "match".into(),
                        units: 10
                    }
                )]
            )
            .is_ok(),
            ok,
            "match {minute}"
        );
    }
}

#[test]
fn w16_mna_exact_fractional_claim_requires_conversion_provenance() {
    let mut c = mna_fixture(MnaCbAssetKindV13::Bond, 1, false, false);
    c.consideration[0].principal_per_unit_fen = ExactRatio::new(1, 3).unwrap();
    let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    let context =
        initialize_mna_cb_context_v16(&c, &s, vec![], BTreeMap::from([("v".into(), 0)])).unwrap();
    let mut fabricated = s.clone();
    fabricated
        .fractional_payables
        .insert(ActorIdV11("vendor".into()), ExactRatio::integer(100));
    let n = mna_node(mna_at(Date::from_ymd(2024, 7, 2).unwrap()), false);
    assert!(advance_mna_cb_with_context_v16(&c, &fabricated, &context, &n, &[]).is_err());
    let (t, context) = advance_mna_cb_with_context_v16(
        &c,
        &s,
        &context,
        &n,
        &[(
            ActorIdV11("vendor".into()),
            MnaCbActionV13::Convert {
                lot_id: "eligible".into(),
                units: 1,
                new_lot_id: "delivered".into(),
            },
        )],
    )
    .unwrap();
    assert_eq!(
        context.conversions()[0].residual_fen,
        ExactRatio::new(1, 3).unwrap()
    );
    let n = mna_node(mna_at(Date::from_ymd(2024, 7, 3).unwrap()), false);
    let (t, _) = advance_mna_cb_with_context_v16(
        &c,
        &t.state,
        &context,
        &n,
        &[(ActorIdV11("vendor".into()), MnaCbActionV13::SettleFraction)],
    )
    .unwrap();
    assert_eq!(
        t.state.fractional_payables[&ActorIdV11("vendor".into())],
        ExactRatio::new(1, 3).unwrap()
    );
}
#[test]
fn w16_mna_locked_compensation_requires_specific_release_not_market_unlock() {
    let mut c = mna_fixture(MnaCbAssetKindV13::Share, 1, true, false);
    c.rule_date = Date::from_ymd(2024, 1, 2).unwrap();
    let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    assert!(
        initialize_mna_cb_context_v16(&c, &s, vec![], BTreeMap::from([("v".into(), 0)])).is_err()
    );
    let authority = MnaCbCompensationAuthorityV16 {
        batch_id: "v:audit".into(),
        lot_id: "eligible".into(),
        maximum_units: 1,
        from: mna_at(Date::from_ymd(2024, 1, 2).unwrap()),
        through: mna_at(Date::from_ymd(2024, 12, 31).unwrap()),
        authority_source: "resolved compensation-only release".into(),
    };
    let context =
        initialize_mna_cb_context_v16(&c, &s, vec![authority], BTreeMap::from([("v".into(), 0)]))
            .unwrap();
    let n = mna_node(mna_at(Date::from_ymd(2024, 1, 2).unwrap()), true);
    let (t, _) = advance_mna_cb_with_context_v16(
        &c,
        &s,
        &context,
        &n,
        &[
            (
                ActorIdV11("vendor".into()),
                MnaCbActionV13::TenderLots {
                    batch_id: "v:audit".into(),
                    lots: vec![("eligible".into(), 1)],
                },
            ),
            (
                ActorIdV11("decision".into()),
                MnaCbActionV13::Vote {
                    batch_id: "v:audit".into(),
                    approve: true,
                },
            ),
            (
                ActorIdV11("decision".into()),
                MnaCbActionV13::ExecuteBatch {
                    batch_id: "v:audit".into(),
                    mode: MnaCbCompensationModeV13::RepurchaseAndCancel,
                },
            ),
        ],
    )
    .unwrap();
    assert!(t.state.batches["v:audit"].completed);
    assert!(!t.state.released_tiers.contains("tier"));
}

fn mna_quantity_tier_fixture() -> (MnaCbConfigV13, MnaCbStateV13, MnaCbContextV16) {
    let mut c = mna_fixture(MnaCbAssetKindV13::Share, 10, true, false);
    c.rule_date = Date::from_ymd(2024, 1, 2).unwrap();
    c.calendar = ChinaExchangeCalendar::sse_2005_2035().unwrap();
    c.audits[0].effective_at = mna_at(Date::from_ymd(2025, 1, 2).unwrap());
    c.audits[0].cumulative_actual = ExactValueV11::new(2, 5).unwrap();
    c.tiers[0].tier_id = "tier_1".into();
    c.tiers[0].original_fraction = ExactRatio::new(2, 5).unwrap();
    c.tiers[0].required_batches.clear();
    let mut second = c.tiers[0].clone();
    second.tier_id = "tier_2".into();
    second.original_fraction = ExactRatio::new(3, 5).unwrap();
    second.statutory_not_before = Date::from_ymd(2025, 1, 6).unwrap();
    second.registry_release_at = mna_at(second.statutory_not_before);
    c.tiers.push(second);
    c.opening_lots[0].tiers = BTreeSet::from(["tier_1".into(), "tier_2".into()]);
    let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    let authority = MnaCbCompensationAuthorityV16 {
        batch_id: "v:audit".into(),
        lot_id: "eligible".into(),
        maximum_units: 6,
        from: c.audits[0].effective_at.clone(),
        through: mna_at(Date::from_ymd(2025, 12, 31).unwrap()),
        authority_source: "resolved compensation-only release".into(),
    };
    let context =
        initialize_mna_cb_context_v16(&c, &s, vec![authority], BTreeMap::from([("v".into(), 0)]))
            .unwrap();
    (c, s, context)
}

fn mna_share_transfer(lot: &str, units: u64, new_lot: &str, recipient: &str) -> MnaCbActionV16 {
    MnaCbActionV16::TransferShares {
        lot_id: lot.into(),
        units,
        new_lot_id: new_lot.into(),
        recipient: v11_actor(recipient),
        consideration_fen: u128::from(units) * 2,
    }
}

#[test]
fn w16_mna_partial_tier_unlock_releases_only_its_quantity_for_market_transfer() {
    let (c, s, base_context) = mna_quantity_tier_fixture();
    // Also cover a two-share unallocated slice, which is not bound to either tier.
    for first_quantity in [2, 4] {
        let context = base_context
            .clone()
            .with_lot_tier_quantities(vec![
                ("eligible".into(), "tier_1".into(), first_quantity),
                ("eligible".into(), "tier_2".into(), 6),
            ])
            .unwrap();
        let first = mna_node(c.audits[0].effective_at.clone(), true);
        assert!(
            advance_mna_cb_actions_with_context_v16(
                &c,
                &s,
                &context,
                &first,
                &[(
                    v11_actor("vendor"),
                    mna_share_transfer("eligible", 5 - first_quantity, "bought", "a")
                )],
            )
            .is_err()
        );
        if first_quantity == 2 {
            let (free, free_context) = advance_mna_cb_actions_with_context_v16(
                &c,
                &s,
                &context,
                &first,
                &[(
                    v11_actor("vendor"),
                    mna_share_transfer("eligible", 2, "free", "a"),
                )],
            )
            .unwrap();
            assert_eq!(free.state.lots[0].quantity, 8);
            assert_eq!(
                free_context.lot_tier_quantities()[&("eligible".into(), "tier_1".into())],
                2
            );
            assert_eq!(
                free_context.lot_tier_quantities()[&("free".into(), "tier_2".into())],
                0
            );
        }
        let (unlocked, context) = advance_mna_cb_with_context_v16(
            &c,
            &s,
            &context,
            &first,
            &[(
                v11_actor("vendor"),
                MnaCbActionV13::Unlock {
                    tier_id: "tier_1".into(),
                },
            )],
        )
        .unwrap();
        assert_eq!(
            unlocked.state.released_tiers,
            BTreeSet::from(["tier_1".into()])
        );
        let mut market = mna_node(mna_at(Date::from_ymd(2025, 1, 3).unwrap()), false);
        let sell = |units| {
            [(
                v11_actor("vendor"),
                mna_share_transfer("eligible", units, "bought", "a"),
            )]
        };
        assert!(
            advance_mna_cb_actions_with_context_v16(
                &c,
                &unlocked.state,
                &context,
                &market,
                &sell(5)
            )
            .is_err()
        );
        let legacy_context = initialize_mna_cb_context_v16(
            &c,
            &unlocked.state,
            vec![],
            BTreeMap::from([("v".into(), 0)]),
        )
        .unwrap();
        assert!(
            advance_mna_cb_actions_with_context_v16(
                &c,
                &unlocked.state,
                &legacy_context,
                &market,
                &sell(4)
            )
            .is_err()
        );
        assert!(
            advance_mna_cb_with_context_v16(
                &c,
                &unlocked.state,
                &context,
                &market,
                &[(
                    v11_actor("vendor"),
                    MnaCbActionV13::TenderCash {
                        batch_id: "v:audit".into(),
                        amount_fen: 1
                    }
                )],
            )
            .unwrap_err()
            .to_string()
            .contains("cash bypasses contractual security compensation priority")
        );
        let (sold, context) = advance_mna_cb_actions_with_context_v16(
            &c,
            &unlocked.state,
            &context,
            &market,
            &sell(4),
        )
        .unwrap();
        assert_eq!(sold.state.lots[0].quantity, 6);
        assert_eq!(sold.state.lots[0].basis_fen, ExactRatio::integer(6));
        assert_eq!(sold.state.cash[&v11_actor("vendor")], 1_008);
        assert_eq!(sold.state.cash[&v11_actor("a")], 992);
        assert_eq!(
            context.lot_tier_quantities()[&("eligible".into(), "tier_1".into())],
            0
        );
        assert_eq!(
            context.lot_tier_quantities()[&("eligible".into(), "tier_2".into())],
            6
        );
        assert_eq!(
            context.lot_tier_quantities()[&("bought".into(), "tier_1".into())],
            first_quantity
        );
        assert_eq!(
            context.lot_tier_quantities()[&("bought".into(), "tier_2".into())],
            0
        );
        market.at.sequence += 1;
        assert!(
            advance_mna_cb_actions_with_context_v16(&c, &sold.state, &context, &market, &sell(1))
                .is_err()
        );
        assert!(
            advance_mna_cb_with_context_v16(
                &c,
                &sold.state,
                &context,
                &market,
                &[(
                    v11_actor("vendor"),
                    MnaCbActionV13::Unlock {
                        tier_id: "tier_2".into()
                    }
                )],
            )
            .is_err()
        );
        // Transferred unlocked slices retain their exact tier provenance and remain saleable.
        let (resold, context) = advance_mna_cb_actions_with_context_v16(
            &c,
            &sold.state,
            &context,
            &market,
            &[(
                v11_actor("a"),
                mna_share_transfer("bought", 4, "resold", "b"),
            )],
        )
        .unwrap();
        let last = mna_node(mna_at(Date::from_ymd(2025, 1, 6).unwrap()), false);
        let (sold, context) = advance_mna_cb_actions_with_context_v16(
            &c,
            &resold.state,
            &context,
            &last,
            &[
                (
                    v11_actor("vendor"),
                    MnaCbActionV16::Legacy(MnaCbActionV13::Unlock {
                        tier_id: "tier_2".into(),
                    }),
                ),
                (
                    v11_actor("vendor"),
                    mna_share_transfer("eligible", 6, "last", "a"),
                ),
            ],
        )
        .unwrap();
        assert_eq!(sold.state.lots[0].quantity, 0);
        assert_eq!(
            context.lot_tier_quantities()[&("eligible".into(), "tier_2".into())],
            0
        );
        assert_eq!(sold.state.lots.iter().map(|l| l.quantity).sum::<u64>(), 10);
        assert_eq!(
            sold.state.cash.values().sum::<u128>(),
            c.opening_cash.values().sum::<u128>()
        );
    }
}

#[test]
fn w16_mna_authorized_compensation_consumes_locked_tier_at_execution() {
    let (c, s, base_context) = mna_quantity_tier_fixture();
    let allocations = vec![
        ("eligible".into(), "tier_1".into(), 4),
        ("eligible".into(), "tier_2".into(), 6),
    ];
    let context = base_context
        .with_lot_tier_quantities(allocations.clone())
        .unwrap();
    let first = mna_node(c.audits[0].effective_at.clone(), true);
    let (unlocked, context) = advance_mna_cb_with_context_v16(
        &c,
        &s,
        &context,
        &first,
        &[(
            v11_actor("vendor"),
            MnaCbActionV13::Unlock {
                tier_id: "tier_1".into(),
            },
        )],
    )
    .unwrap();
    let mut node = mna_node(mna_at(Date::from_ymd(2025, 1, 3).unwrap()), false);
    let tender = [(
        v11_actor("vendor"),
        MnaCbActionV13::TenderLots {
            batch_id: "v:audit".into(),
            lots: vec![("eligible".into(), 6)],
        },
    )];
    let no_authority = initialize_mna_cb_context_v16(
        &c,
        &unlocked.state,
        vec![],
        BTreeMap::from([("v".into(), 0)]),
    )
    .unwrap()
    .with_lot_tier_quantities(allocations)
    .unwrap();
    assert!(
        advance_mna_cb_with_context_v16(&c, &unlocked.state, &no_authority, &node, &tender)
            .is_err()
    );
    let (reserved, context) =
        advance_mna_cb_with_context_v16(&c, &unlocked.state, &context, &node, &tender).unwrap();
    assert_eq!(reserved.state.lots[0].quantity, 10);
    assert_eq!(
        context.lot_tier_quantities()[&("eligible".into(), "tier_2".into())],
        6
    );
    node.at.sequence += 1;
    for mode in [
        MnaCbCompensationModeV13::RepurchaseAndCancel,
        MnaCbCompensationModeV13::GratisEligibleShareTransfer,
    ] {
        let (executed, context) = advance_mna_cb_with_context_v16(
            &c,
            &reserved.state,
            &context,
            &node,
            &[
                (
                    v11_actor("decision"),
                    MnaCbActionV13::Vote {
                        batch_id: "v:audit".into(),
                        approve: mode == MnaCbCompensationModeV13::RepurchaseAndCancel,
                    },
                ),
                (
                    v11_actor("decision"),
                    MnaCbActionV13::ExecuteBatch {
                        batch_id: "v:audit".into(),
                        mode,
                    },
                ),
            ],
        )
        .unwrap();
        assert!(executed.state.batches["v:audit"].completed);
        assert!(!executed.state.released_tiers.contains("tier_2"));
        assert_eq!(executed.state.lots[0].quantity, 4);
        assert_eq!(
            context.lot_tier_quantities()[&("eligible".into(), "tier_1".into())],
            4
        );
        assert_eq!(
            context.lot_tier_quantities()[&("eligible".into(), "tier_2".into())],
            0
        );
        let mut market = node.clone();
        market.at.sequence += 1;
        if mode == MnaCbCompensationModeV13::GratisEligibleShareTransfer {
            for lot in executed
                .state
                .lots
                .iter()
                .filter(|l| l.lot_id.starts_with("gift:"))
            {
                assert_eq!(
                    context.lot_tier_quantities()[&(lot.lot_id.clone(), "tier_2".into())],
                    lot.quantity
                );
                assert!(
                    advance_mna_cb_actions_with_context_v16(
                        &c,
                        &executed.state,
                        &context,
                        &market,
                        &[(
                            lot.beneficial_owner.clone(),
                            mna_share_transfer(&lot.lot_id, 1, "resold", "board")
                        )],
                    )
                    .is_err()
                );
            }
        }
        let (sold, context) = advance_mna_cb_actions_with_context_v16(
            &c,
            &executed.state,
            &context,
            &market,
            &[(
                v11_actor("vendor"),
                mna_share_transfer("eligible", 4, "bought", "a"),
            )],
        )
        .unwrap();
        assert_eq!(sold.state.lots[0].quantity, 0);
        assert_eq!(
            context.lot_tier_quantities()[&("eligible".into(), "tier_1".into())],
            0
        );
        assert_eq!(
            sold.state.lots.iter().map(|l| l.quantity).sum::<u64>() + sold.state.cancelled_shares,
            10
        );
    }
}

#[test]
fn w16_mna_tier_quantity_allocations_validate_references_duplicates_and_totals() {
    let (c, s, context) = mna_quantity_tier_fixture();
    let node = mna_node(c.audits[0].effective_at.clone(), true);
    assert!(matches!(
        context.clone().with_lot_tier_quantities(vec![
            ("eligible".into(), "tier_1".into(), 1),
            ("eligible".into(), "tier_1".into(), 1),
        ]),
        Err(CbPricingError::InvalidInput(_))
    ));
    for allocations in [
        vec![
            ("eligible".into(), "tier_1".into(), 5),
            ("eligible".into(), "tier_2".into(), 6),
        ],
        vec![
            ("eligible".into(), "tier_1".into(), u64::MAX),
            ("eligible".into(), "tier_2".into(), 1),
        ],
        vec![("missing".into(), "tier_1".into(), 1)],
        vec![("eligible".into(), "missing".into(), 1)],
    ] {
        let invalid = context
            .clone()
            .with_lot_tier_quantities(allocations)
            .unwrap();
        assert!(matches!(
            advance_mna_cb_with_context_v16(&c, &s, &invalid, &node, &[]),
            Err(CbPricingError::InvalidInput(_))
        ));
    }
    let context = context
        .with_lot_tier_quantities(vec![("eligible".into(), "tier_1".into(), 4)])
        .unwrap();
    for fault in 0..3 {
        let mut bad = s.clone();
        let mut terms = c.clone();
        match fault {
            0 => bad.lots[0].kind = MnaCbAssetKindV13::Bond,
            1 => {
                bad.lots[0].tiers.remove("tier_1");
            }
            _ => terms.tiers[0].vendor_id = "another_vendor".into(),
        }
        assert!(matches!(
            advance_mna_cb_with_context_v16(&terms, &bad, &context, &node, &[]),
            Err(CbPricingError::InvalidInput(_))
        ));
    }
}

#[test]
fn joint_maturity_ignores_zero_probability_same_day_edges() {
    let (cb, eb, mut cfg, mut nodes) = v11_joint_fixture(1000);
    cfg.initial.issuer_cash_fen = 20_000;
    cfg.initial.trust_cash_fen = 10_000;
    nodes[2].stages.clear();
    nodes[2].at = w10_at(12, 0);
    nodes[3].at = w10_at(15, 0);
    let expected = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).unwrap();
    let mut unreachable = nodes[3].clone();
    unreachable.at = w10_at(12, 1);
    nodes.push(unreachable);
    nodes[2].successors.push(ExactEdgeV11 {
        probability: ExactRatio::integer(0),
        ..v11_edge(4)
    });
    let actual = solve_dual_cb_eb_control_refinancing_game_v11(&cb, &eb, &cfg, &nodes).unwrap();
    assert_eq!(actual.values_fen, expected.values_fen);
    assert_eq!(actual.policy, expected.policy);
}

#[test]
fn joint_record_cannot_substitute_for_later_recusal() {
    let (cb, eb, mut cfg, nodes) = v11_joint_fixture(1000);
    cfg.recusal_at = nodes[1].at.clone();
    cfg.meeting_at = nodes[2].at.clone();
    let mut recorded =
        advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &cfg.initial, &nodes[0], &[])
            .unwrap()
            .state;
    let recused = advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &recorded, &nodes[1], &[])
        .unwrap()
        .state;
    recorded.vote_snapshot.as_mut().unwrap().votes_by_actor =
        recused.vote_snapshot.unwrap().votes_by_actor;
    assert!(
        advance_dual_cb_eb_control_state_v11(&cb, &eb, &cfg, &recorded, &nodes[2], &[]).is_err()
    );
}

#[test]
fn joint_eb_remainder_cannot_replace_whole_trust_shares() {
    let (cb, eb, mut cfg, nodes) = v11_joint_fixture(1000);
    cfg.initial.eb_units.clear();
    cfg.initial.trust_cash_fen = 1000;
    cfg.initial.pending_deliveries.push(JointDeliveryV11 {
        delivery_id: "eb:pending".into(),
        owner: v11_actor("E"),
        kind: JointDeliveryKindV11::EbExistingTrust,
        shares: 10,
        source_lots: vec![("trust20".into(), 10)],
        elected_at: w10_at(8, 0),
        register_at: w10_at(8, 0),
        sale_from: d(9),
        remainder_fen: 0,
        bond_units: 1,
        principal_fen: 10_000,
    });
    let settle = |cfg: &DualCbEbConfigV11| {
        advance_dual_cb_eb_control_state_v11(&cb, &eb, cfg, &cfg.initial, &nodes[0], &[])
    };
    assert_eq!(settle(&cfg).unwrap().state.retired_eb_units, 1);
    let p = &mut cfg.initial.pending_deliveries[0];
    p.shares -= 1;
    p.source_lots[0].1 -= 1;
    p.remainder_fen = 1000;
    assert!(settle(&cfg).is_err());
}

#[test]
fn cliff_mandatory_buyin_covers_only_the_title_shortfall() {
    let (c, mut cfg, mut nodes) = c12_fixture();
    cfg.initial.loans[0].maturity_at = nodes[2].at.clone();
    let mut held = cfg.initial.share_lots[0].clone();
    held.lot_id = "held".into();
    held.owner = v11_actor("H");
    held.beneficial_owner = held.owner.clone();
    held.shares = 60;
    cfg.initial.share_lots[0].shares = 40;
    cfg.initial.share_lots.push(held);
    nodes[2].quotes[0].depth = 40;
    let covered =
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &cfg.initial, &nodes[2], &[]).unwrap();
    assert_eq!(covered.state.quote_filled["buyin"], 40);
    assert_eq!(covered.state.loans[0].returned, 100);
    assert!(covered.state.loans[0].forced_buyin);
    assert_eq!(
        covered.state.cash[&v11_actor("H")].free,
        ExactRatio::integer(78_000)
    );
    assert_eq!(
        covered.state.cash[&v11_actor("H")].restricted,
        ExactRatio::integer(0)
    );
    assert_eq!(
        (
            covered.loan_residual,
            covered.title_residual,
            covered.cash_residual_fen.numerator
        ),
        (0, 0, 0)
    );
    nodes[2].quotes[0].depth -= 1;
    assert!(advance_cb_redemption_cliff_state_v12(&c, &cfg, &cfg.initial, &nodes[2], &[]).is_err());
}

#[test]
fn cliff_sale_of_a_previously_borrowed_share_only_restricts_original_short_proceeds() {
    let (c, mut cfg, mut nodes) = c12_fixture();
    let mut offer = cfg.initial.loans.pop().unwrap();
    offer.lender = v11_actor("M");
    offer.restricted_proceeds_fen = ExactRatio::integer(0);
    cfg.loan_offers.push(offer);
    cfg.initial.cash.insert(v11_actor("H"), c12_cash(200_000));
    let trade = |id: &str| {
        (
            v11_actor("H"),
            CbCliffActionV12::HitQuote {
                quote_id: id.into(),
                units: 100,
            },
        )
    };
    nodes[0].quotes = vec![c12_quote(
        "short",
        false,
        false,
        ExactRatio::integer(1300),
        nodes[0].at.clone(),
    )];
    let sold = advance_cb_redemption_cliff_state_v12(
        &c,
        &cfg,
        &cfg.initial,
        &nodes[0],
        &[
            (
                v11_actor("H"),
                CbCliffActionV12::Borrow {
                    loan_id: "loan".into(),
                },
            ),
            trade("short"),
        ],
    )
    .unwrap()
    .state;
    assert_eq!(
        sold.loans[0].restricted_proceeds_fen,
        ExactRatio::integer(130_000)
    );
    let mut untagged = sold.clone();
    for lot in &mut untagged.share_lots {
        lot.source = "initial".into();
    }
    let err =
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &untagged, &nodes[1], &[]).unwrap_err();
    assert!(err.to_string().contains("conservation"));
    nodes[1].quotes = vec![c12_quote(
        "resale",
        false,
        true,
        ExactRatio::integer(1300),
        nodes[1].at.clone(),
    )];
    let bought =
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &sold, &nodes[1], &[trade("resale")])
            .unwrap()
            .state;
    assert_eq!(
        bought.cash[&v11_actor("M")].restricted,
        ExactRatio::integer(0)
    );
    let returned = advance_cb_redemption_cliff_state_v12(
        &c,
        &cfg,
        &bought,
        &nodes[2],
        &[(
            v11_actor("H"),
            CbCliffActionV12::Return {
                loan_id: "loan".into(),
                shares: 100,
            },
        )],
    )
    .unwrap()
    .state;
    assert_eq!(
        returned.cash[&v11_actor("H")].free,
        ExactRatio::integer(200_000)
    );
}

#[test]
fn cliff_loan_source_mismatches_cannot_offset_across_agreements() {
    let (c, mut cfg, nodes) = c12_fixture();
    cfg.initial.loans[0].shares = 50;
    let mut other = cfg.initial.loans[0].clone();
    other.loan_id = "other".into();
    other.restricted_proceeds_fen = ExactRatio::integer(0);
    cfg.initial.loans.push(other);
    let mut lot = cfg.initial.share_lots[0].clone();
    lot.lot_id = "other-lot".into();
    lot.source = "loan:other".into();
    lot.shares = 60;
    cfg.initial.share_lots[0].source = "loan:loan".into();
    cfg.initial.share_lots[0].shares = 40;
    cfg.initial.share_lots.push(lot);
    let err =
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &cfg.initial, &nodes[0], &[]).unwrap_err();
    assert!(err.to_string().contains("conservation"));
    cfg.initial.share_lots[0].shares = 50;
    cfg.initial.share_lots[1].shares = 50;
    let mut stripped = cfg.initial.clone();
    stripped.share_lots[1].source = "initial".into();
    let err =
        advance_cb_redemption_cliff_state_v12(&c, &cfg, &stripped, &nodes[0], &[]).unwrap_err();
    assert!(err.to_string().contains("conservation"));
}

#[test]
fn cliff_cash_conservation_compares_large_unsigned_ledgers_before_signed_conversion() {
    let (c, mut cfg, nodes) = c12_fixture();
    cfg.initial
        .cash
        .insert(v11_actor("issuer"), c12_cash(1u128 << 127));
    let t = advance_cb_redemption_cliff_state_v12(&c, &cfg, &cfg.initial, &nodes[0], &[]).unwrap();
    assert_eq!(t.cash_residual_fen, ExactValueV11::new(0, 1).unwrap());
}

fn mna_tender(units: u64) -> (ActorIdV11, MnaCbActionV13) {
    (
        v11_actor("vendor"),
        MnaCbActionV13::TenderLots {
            batch_id: "v:audit".into(),
            lots: vec![("eligible".into(), units)],
        },
    )
}

fn mna_decision(approve: bool) -> [(ActorIdV11, MnaCbActionV13); 2] {
    [
        (
            v11_actor("decision"),
            MnaCbActionV13::Vote {
                batch_id: "v:audit".into(),
                approve,
            },
        ),
        (
            v11_actor("decision"),
            MnaCbActionV13::ExecuteBatch {
                batch_id: "v:audit".into(),
                mode: if approve {
                    MnaCbCompensationModeV13::RepurchaseAndCancel
                } else {
                    MnaCbCompensationModeV13::GratisEligibleShareTransfer
                },
            },
        ),
    ]
}

#[test]
fn mna_gift_remainders_use_the_exact_common_denominator() {
    let mut c = mna_fixture(MnaCbAssetKindV13::Share, 1, true, false);
    for (actor, w) in &mut c.roles.eligible_gift_weights {
        *w = if actor.0 == "b" {
            u64::MAX
        } else {
            u64::MAX - 1
        };
    }
    let initial = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    let node = mna_node(c.audits[0].effective_at.clone(), true);
    let [vote, execute] = mna_decision(false);
    let t =
        advance_mna_cb_compensation_state_v13(&c, &initial, &node, &[mna_tender(1), vote, execute])
            .unwrap();
    let gift = t
        .state
        .lots
        .iter()
        .find(|l| l.lot_id.starts_with("gift:"))
        .unwrap();
    assert_eq!(gift.beneficial_owner, v11_actor("b"));
}

#[test]
fn mna_compensation_authority_is_consumed_once_across_installments() {
    let (c, s, _) = mna_quantity_tier_fixture();
    let at = c.audits[0].effective_at.clone();
    let authority = MnaCbCompensationAuthorityV16 {
        batch_id: "v:audit".into(),
        lot_id: "eligible".into(),
        maximum_units: 3,
        from: at.clone(),
        through: mna_at(Date::from_ymd(2025, 12, 31).unwrap()),
        authority_source: "limited release".into(),
    };
    let context =
        initialize_mna_cb_context_v16(&c, &s, vec![authority], BTreeMap::from([("v".into(), 0)]))
            .unwrap();
    let [vote, execute] = mna_decision(true);
    let (first, context) = advance_mna_cb_with_context_v16(
        &c,
        &s,
        &context,
        &mna_node(at, true),
        &[mna_tender(2), vote, execute.clone()],
    )
    .unwrap();
    let next = mna_node(mna_at(Date::from_ymd(2025, 1, 3).unwrap()), false);
    assert!(
        advance_mna_cb_with_context_v16(
            &c,
            &first.state,
            &context,
            &next,
            &[mna_tender(2), execute.clone()]
        )
        .is_err()
    );
    let (second, _) = advance_mna_cb_with_context_v16(
        &c,
        &first.state,
        &context,
        &next,
        &[mna_tender(1), execute],
    )
    .unwrap();
    assert_eq!(second.state.cancelled_shares, 3);
}

#[test]
fn mna_compensation_cannot_reserve_future_title_or_double_count_reserved_credit() {
    let mut c = mna_fixture(MnaCbAssetKindV13::Share, 2, true, false);
    let node = mna_node(c.audits[0].effective_at.clone(), true);
    let initial = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    let cash = (
        v11_actor("vendor"),
        MnaCbActionV13::TenderCash {
            batch_id: "v:audit".into(),
            amount_fen: 2,
        },
    );
    assert!(
        advance_mna_cb_compensation_state_v13(&c, &initial, &node, &[mna_tender(2), cash]).is_err()
    );
    c.opening_lots[0].registered_at = mna_at(Date::from_ymd(2024, 1, 3).unwrap());
    let initial = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    assert!(advance_mna_cb_compensation_state_v13(&c, &initial, &node, &[mna_tender(2)]).is_err());
}

#[test]
fn mna_treasury_conversion_requires_available_registered_stock() {
    let mut c = mna_fixture(MnaCbAssetKindV13::Bond, 1, false, false);
    c.opening_lots[1].registered_at = mna_at(Date::from_ymd(2024, 7, 3).unwrap());
    let initial = initialize_mna_cb_compensation_state_v13(&c).unwrap();
    let convert = [(
        v11_actor("vendor"),
        MnaCbActionV13::ConvertFromTreasury {
            lot_id: "eligible".into(),
            units: 1,
            new_lot_id: "delivered".into(),
            treasury_lot_id: "treasury".into(),
        },
    )];
    for (day, valid) in [(2, false), (3, true)] {
        let node = mna_node(mna_at(Date::from_ymd(2024, 7, day).unwrap()), false);
        assert_eq!(
            advance_mna_cb_compensation_state_v13(&c, &initial, &node, &convert).is_ok(),
            valid
        );
    }
}

#[test]
fn cliff_settled_loan_cannot_be_extended_or_recalled() {
    let (c, mut cfg, nodes) = c12_fixture();
    cfg.initial.loans[0].returned = 100;
    cfg.initial.loans[0].restricted_proceeds_fen = ExactRatio::integer(0);
    cfg.initial.cash.insert(v11_actor("H"), c12_cash(135_000));
    let advance = |action| {
        advance_cb_redemption_cliff_state_v12(
            &c,
            &cfg,
            &cfg.initial,
            &nodes[1],
            &[(v11_actor("L"), action)],
        )
    };
    assert!(advance(CbCliffActionV12::Wait).is_ok());
    assert!(
        advance(CbCliffActionV12::Extend {
            loan_id: "loan".into()
        })
        .is_err()
    );
    assert!(
        advance(CbCliffActionV12::Recall {
            loan_id: "loan".into()
        })
        .is_err()
    );
}

#[test]
fn cliff_credit_checkpoint_respects_the_funded_line() {
    let (c, mut cfg, nodes) = c12_fixture();
    let holder = v11_actor("H");
    cfg.credit_lines
        .insert(holder.clone(), (v11_actor("M"), ExactRatio::integer(100)));
    let mut drawn = advance_cb_redemption_cliff_state_v12(
        &c,
        &cfg,
        &cfg.initial,
        &nodes[0],
        &[(
            holder.clone(),
            CbCliffActionV12::DrawCredit {
                amount_fen: ExactRatio::integer(100),
            },
        )],
    )
    .unwrap()
    .state;
    assert!(advance_cb_redemption_cliff_state_v12(&c, &cfg, &drawn, &nodes[1], &[]).is_ok());
    drawn.cash.get_mut(&holder).unwrap().credit_principal = ExactRatio::integer(101);
    assert!(advance_cb_redemption_cliff_state_v12(&c, &cfg, &drawn, &nodes[1], &[]).is_err());
    cfg.credit_lines.clear();
    assert!(advance_cb_redemption_cliff_state_v12(&c, &cfg, &drawn, &nodes[1], &[]).is_err());
}

#[test]
fn hedge_equal_price_children_with_the_same_action_retain_reachable_paths() {
    let initial = CbHedgeInventoryState {
        cb_units: 1.0,
        ..Default::default()
    };
    let mut config = policy_config(
        CbConstrainedHedgeGridConfig {
            horizon_sessions: 2,
            periods_per_session: 1,
            trading_sessions_per_year: 1,
            annual_stock_volatility: 1e-18,
            stock_trade_sizes: vec![0.0],
            terminal_conversion_ratio: 0.0,
            ..Default::default()
        },
        0.0,
    );
    config.node_inputs[2][2].cb_coupon_per_unit = 2.0;
    let solved = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    assert_eq!(solved.constrained_expected_squared_error, 1.0);
    for path in 0..4 {
        let tape = policy_tape(&config, path).0;
        let replay =
            replay_cb_t0_t1_optimal_policy(&solved, &tape, T0T1ReplayMode::OnGridExact).unwrap();
        assert_eq!(
            replay.realized_squared_errors,
            [if path == 3 { 4.0 } else { 0.0 }; 3]
        );
    }

    let initial = CbHedgeInventoryState::default();
    config.grid.target_cash = 1.5;
    config.cb_trade_sizes.push(1.0);
    let ambiguous = solve_cb_t0_t1_constrained_hedge_with_policy(&initial, &config).unwrap();
    // Only the up parent can profitably buy the bond to collect the terminal coupon.
    let key = |node| T0T1PolicyStateKey::new(1, node, &initial).unwrap();
    assert_ne!(
        ambiguous.policy[&key(-1)].action_index,
        ambiguous.policy[&key(1)].action_index
    );
    assert!(matches!(
        replay_cb_t0_t1_optimal_policy(
            &ambiguous,
            &policy_tape(&config, 3).0,
            T0T1ReplayMode::OnGridExact
        ),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}

#[test]
fn w10_sale_after_record_does_not_duplicate_a_coupon_on_default() {
    let mut sp = spec(4);
    sp.default_terms.accrued_coupon = true;
    sp.coupons = vec![w10_coupon(9, 9)];
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.coupon_records = vec![CbCouponRecordV10 {
        coupon_index: 0,
        record_at: w10_at(8, 0),
    }];
    let trade = w10_trade(
        "H",
        CbInstitutionalLendingAction {
            sell_cb_bonds: 1,
            ..Default::default()
        },
    );
    let sold =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[trade])
            .unwrap();
    w10_zero(&sold);
    assert_eq!(sold.state.cash_claims[0].amount_fen, 700);
    let mut n = w10_cb_node(9);
    n.execution.issuer_default = true;
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &sold.state, &n, &[]).unwrap();
    w10_zero(&t);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 110700);
    // The seller keeps 700 fen. The buyer receives only 40% of par.
    assert_eq!(t.state.issuer.cash_fen, 100000 - 700 - 4000);
}

#[test]
fn w10_claim_text_cannot_exempt_a_cash_payment_from_recovery() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    let mut n = w10_cb_node(8);
    n.execution.issuer_default = true;
    for id in ["old", "default:old"] {
        cfg.initial.cash_claims = vec![CbDatedCashClaimV10 {
            claim_id: id.into(),
            owner: CbClaimOwnerV10::Holder("H".into()),
            payer: InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer),
            kind: CbCashClaimKindV10::Put,
            earned_at: w10_at(5, 0),
            payment_at: w10_at(9, 0),
            amount_fen: 100,
            default_recovery_applies: true,
        }];
        let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[]).unwrap();
        w10_zero(&t);
        assert!(t.state.cash_claims.is_empty());
        assert_eq!(t.state.issuer.cash_fen, 99960);
        assert_eq!(t.state.holders[0].cash.free_cash_fen, 100040);
        assert!(
            advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(9), &[])
                .unwrap()
                .cash_transfers
                .is_empty()
        );
    }
}

#[test]
fn w10_opening_state_skips_historical_coupons() {
    let mut sp = spec(4);
    sp.coupons = vec![w10_coupon(5, 5)];
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    w10_zero(&t);
    assert!(t.cash_transfers.is_empty());
    assert_eq!(t.state.issuer.cash_fen, 100000);
}

#[test]
fn w10_cash_growth_requires_only_the_settled_amount_to_fit() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    let mut n = w10_cb_node(8);
    n.cash_account_gross_growth = w10_ratio(3, 5);
    n.issuer_noncash_asset_gross_growth = w10_ratio(3, 5);
    let big = (1u128 << 127) + 1;
    let grown = big / 5 * 3 + big % 5 * 3 / 5;
    for (cash, asset, owner) in [(big, big, 0), (0, big, 0), (0, 0, big)] {
        cfg.initial.issuer.cash_fen = cash;
        cfg.initial.issuer.assets_including_cash_fen = asset;
        cfg.initial.holders[0].cash.free_cash_fen = owner;
        let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[]).unwrap();
        w10_zero(&t);
        assert_eq!(t.state.issuer.cash_fen, if cash > 0 { grown } else { 0 });
        assert_eq!(
            t.state.issuer.assets_including_cash_fen,
            if asset > 0 { grown } else { 0 }
        );
        assert_eq!(
            t.state.holders[0].cash.free_cash_fen,
            if owner > 0 { grown } else { 0 }
        );
    }
}

#[test]
fn w10_maturity_repayment_rounds_after_scaling_large_principal() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    let big = (1u128 << 127) + 1;
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.initial.issuer.cash_fen = big;
    cfg.initial.issuer.assets_including_cash_fen = big;
    cfg.initial.issuer.principal_per_live_bond_fen = big;
    cfg.initial.holders[0].cash.free_cash_fen = 0;
    cfg.corporate_actions = vec![w10_corporate(
        CorporateAction::PartialRedemption {
            effective_date: d(8),
            fraction: 0.9,
            source_id: "partial".into(),
        },
        8,
    )];
    let t =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).unwrap();
    w10_zero(&t);
    let paid = big / 10 * 9 + big % 10 * 9 / 10;
    assert_eq!(t.state.issuer.principal_per_live_bond_fen, big - paid);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, paid);
}

#[test]
fn w10_coupon_schedule_rejects_duplicate_unknown_and_late_record_dates() {
    let mut sp = spec(4);
    sp.coupons = vec![w10_coupon(9, 9)];
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    let record = |coupon_index, date| CbCouponRecordV10 {
        coupon_index,
        record_at: w10_at(date, 0),
    };
    for rows in [
        vec![record(0, 8), record(0, 9)],
        vec![record(1, 8)],
        vec![record(0, 10)],
    ] {
        cfg.coupon_records = rows;
        assert!(
            advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[])
                .is_err()
        );
    }
}

#[test]
fn w10_default_allocates_available_cash_if_claims_exceed_fen() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.cash_fen = 3;
    cfg.initial.issuer.assets_including_cash_fen = 3;
    cfg.initial.holders[0].cash.free_cash_fen = 0;
    cfg.initial.cash_claims = [
        ("z", CbClaimOwnerV10::PassiveOutside),
        ("a", CbClaimOwnerV10::Holder("H".into())),
    ]
    .map(|(id, owner)| CbDatedCashClaimV10 {
        claim_id: id.into(),
        owner,
        payer: InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer),
        kind: CbCashClaimKindV10::Put,
        earned_at: w10_at(5, 0),
        payment_at: w10_at(8, 0),
        amount_fen: u128::MAX,
        default_recovery_applies: false,
    })
    .to_vec();
    let mut n = w10_cb_node(8);
    n.execution.issuer_default = true;
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[]).unwrap();
    w10_zero(&t);
    assert_eq!(
        (
            t.state.issuer.cash_fen,
            t.state.holders[0].cash.free_cash_fen
        ),
        (0, 2)
    );
    assert!(t.state.cash_claims.is_empty());
}

#[test]
fn w10_claim_marked_paid_cannot_reenter_the_ledger() {
    let c = resolve(spec(4));
    let mut cfg = w10_cb_config();
    cfg.initial.cash_claims = vec![CbDatedCashClaimV10 {
        claim_id: "cash-1".into(),
        owner: CbClaimOwnerV10::Holder("H".into()),
        payer: InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer),
        kind: CbCashClaimKindV10::ConversionRemainder,
        earned_at: w10_at(5, 0),
        payment_at: w10_at(8, 0),
        amount_fen: 100,
        default_recovery_applies: true,
    }];
    cfg.initial
        .legal
        .processed_event_ids
        .push("paid:cash-1".into());
    assert!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[]).is_err()
    );
}

#[test]
fn w10_transfer_after_coupon_record_uses_ex_coupon_exercise_cash() {
    let mut sp = spec(4);
    sp.coupons = vec![w10_coupon(10, 10)];
    sp.holder_puts
        .push(common::holder_put(d(9), d(9), 100., true, None));
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.issuer.external_bonds = 1;
    cfg.coupon_records = vec![CbCouponRecordV10 {
        coupon_index: 0,
        record_at: w10_at(8, 0),
    }];
    let trade = w10_trade(
        "H",
        CbInstitutionalLendingAction {
            buy_cb_bonds: 1,
            ..Default::default()
        },
    );
    let bought =
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(8), &[trade])
            .unwrap();
    w10_zero(&bought);
    assert_eq!(bought.state.cash_claims[0].amount_fen, 800);
    let mut n = w10_cb_node(9);
    n.execution.put_eligible = true;
    let put = CbMultiBlockLendingAction::Exercise {
        block_id: "H".into(),
        convert_bonds: 0,
        put_bonds: 1,
    };
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &bought.state, &n, &[put]).unwrap();
    w10_zero(&t);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 100000);
    let final_state =
        advance_cb_multi_block_lending_state(&c, &cfg, &t.state, &w10_cb_node(10), &[]).unwrap();
    w10_zero(&final_state);
    assert_eq!(final_state.state.issuer.cash_fen, 100000 - 10000 - 800);
}

#[test]
fn w10_large_principal_clean_put_rebases_accrued_without_overflow() {
    let mut sp = spec(4);
    sp.coupons = vec![w10_coupon(10, 10)];
    sp.holder_puts
        .push(common::holder_put(d(8), d(8), 100., true, None));
    let c = resolve(sp);
    let mut cfg = w10_cb_config();
    let big = (1u128 << 127) + 1;
    let accrued = big / 100 * 6 + big % 100 * 6 / 100;
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.initial.holders[0].cash.free_cash_fen = 0;
    cfg.initial.issuer.principal_per_live_bond_fen = big;
    cfg.initial.issuer.cash_fen = big + accrued;
    cfg.initial.issuer.assets_including_cash_fen = big + accrued;
    let mut n = w10_cb_node(8);
    n.execution.put_eligible = true;
    let put = CbMultiBlockLendingAction::Exercise {
        block_id: "H".into(),
        convert_bonds: 0,
        put_bonds: 1,
    };
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[put]).unwrap();
    w10_zero(&t);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, big + accrued);
    assert_eq!(t.state.issuer.cash_fen, 0);
}

fn w10_seeded_coupon() -> (ResolvedConvertibleBond, CbMultiBlockLendingGameConfig) {
    let mut sp = spec(4);
    sp.default_terms.accrued_coupon = true;
    sp.coupons = vec![w10_coupon(10, 10)];
    sp.holder_puts
        .push(common::holder_put(d(9), d(9), 100., true, None));
    let mut cfg = w10_cb_config();
    cfg.initial.issuer.issued_bonds = 1;
    cfg.initial.holders[0].active_bonds = 1;
    cfg.initial.cash_claims.push(CbDatedCashClaimV10 {
        claim_id: "seed".into(),
        owner: CbClaimOwnerV10::Holder("H".into()),
        payer: InstitutionalCashParty::Actor(InstitutionalActor::CbIssuer),
        kind: CbCashClaimKindV10::Coupon { coupon_index: 0 },
        earned_at: w10_at(8, 3),
        payment_at: w10_at(10, 0),
        amount_fen: 800,
        default_recovery_applies: true,
    });
    (resolve(sp), cfg)
}

#[test]
fn w10_seeded_coupon_fixes_entitlement_once_even_without_an_event_marker() {
    let (c, mut cfg) = w10_seeded_coupon();
    for explicit_record in [false, true] {
        if explicit_record {
            cfg.coupon_records.push(CbCouponRecordV10 {
                coupon_index: 0,
                record_at: w10_at(8, 3),
            });
        }
        for (defaulted, cash) in [(true, 4800), (false, 800)] {
            let mut n = w10_cb_node(10);
            n.execution.issuer_default = defaulted;
            let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[]).unwrap();
            w10_zero(&t);
            assert_eq!(t.state.holders[0].cash.free_cash_fen, 100000 + cash);
            assert_eq!(t.state.issuer.cash_fen, 100000 - cash);
            assert!(t.state.cash_claims.is_empty());
        }
    }
}

#[test]
fn w10_seeded_coupon_excludes_clean_put_accrual_before_payment() {
    let (c, mut cfg) = w10_seeded_coupon();
    let mut n = w10_cb_node(9);
    n.execution.put_eligible = true;
    let put = CbMultiBlockLendingAction::Exercise {
        block_id: "H".into(),
        convert_bonds: 0,
        put_bonds: 1,
    };
    for owner in [
        CbClaimOwnerV10::Holder("H".into()),
        CbClaimOwnerV10::PassiveOutside,
    ] {
        cfg.initial.cash_claims[0].owner = owner;
        let t = advance_cb_multi_block_lending_state(
            &c,
            &cfg,
            &cfg.initial,
            &n,
            std::slice::from_ref(&put),
        )
        .unwrap();
        w10_zero(&t);
        assert_eq!(t.state.holders[0].cash.free_cash_fen, 110000);
        assert_eq!(t.state.cash_claims[0].amount_fen, 800);
    }
    cfg.initial.cash_claims.clear();
    cfg.initial
        .legal
        .processed_event_ids
        .push("coupon-record:0".into());
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &n, &[put]).unwrap();
    w10_zero(&t);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 110000);
}

#[test]
fn w10_rejects_malformed_seeded_coupon_records_before_exercise() {
    let (c, mut cfg) = w10_seeded_coupon();
    let seed = cfg.initial.cash_claims[0].clone();
    for bad in [
        CbDatedCashClaimV10 {
            kind: CbCashClaimKindV10::Coupon { coupon_index: 1 },
            ..seed.clone()
        },
        CbDatedCashClaimV10 {
            payment_at: w10_at(11, 0),
            ..seed.clone()
        },
        CbDatedCashClaimV10 {
            earned_at: w10_at(9, 3),
            ..seed.clone()
        },
    ] {
        cfg.initial.cash_claims[0] = bad;
        assert!(matches!(
            advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(9), &[]),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
    cfg.initial.cash_claims[0] = seed;
    cfg.initial
        .legal
        .processed_event_ids
        .push("paid:seed".into());
    assert!(matches!(
        advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(9), &[]),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn w10_external_coupon_cannot_suppress_an_issuer_payment() {
    let (c, mut cfg) = w10_seeded_coupon();
    cfg.initial.cash_claims[0].payer = InstitutionalCashParty::External("lender".into());
    let t = advance_cb_multi_block_lending_state(&c, &cfg, &cfg.initial, &w10_cb_node(10), &[])
        .unwrap();
    w10_zero(&t);
    assert_eq!(t.state.holders[0].cash.free_cash_fen, 101600);
    assert_eq!(t.state.issuer.cash_fen, 99200);
}
