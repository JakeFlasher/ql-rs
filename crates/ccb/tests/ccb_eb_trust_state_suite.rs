mod common;
use EbJudicialLegalEvent::{Issue, Release, ReleaseControlledCash};
use EbJudicialOrderKind::{EffectiveFreeze, JudicialMark, WaitingFreeze};
use ccb::*;
use std::collections::BTreeMap;
fn date(day: u8) -> Date {
    Date::from_ymd(2024, 1, day).unwrap()
}
fn at(day: u8) -> InstitutionalInstant {
    InstitutionalInstant {
        date: date(day),
        phase: 1,
        sequence: 0,
    }
}
fn actor(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}
fn q(v: u128) -> ExactRatio {
    ExactRatio::integer(v)
}
fn scope(a: i64, b: i64) -> EbPropertyIntervalV10 {
    EbPropertyIntervalV10 {
        lot_id: "x".into(),
        start: a,
        end: b,
    }
}
fn cal() -> ChinaExchangeCalendar {
    ChinaExchangeCalendar::sse_2024().unwrap()
}
fn tnode(day: u8) -> EbTrustNodeV13 {
    EbTrustNodeV13 {
        at: at(day),
        cash_open: true,
        securities_open: true,
        exchange_open: true,
        observe: false,
        mark_fen: q(100),
        authority_ids: vec![],
        stages: vec![],
        successors: vec![],
        require_closed: false,
        sponsor_going_concern_fen: q(0),
    }
}
fn tranche(id: &str, holder: &str) -> EbTrustTrancheV13 {
    EbTrustTrancheV13 {
        tranche_id: id.into(),
        principal_per_unit_fen: q(100),
        exchange_price_fen: q(50),
        issue_date: Date::from_ymd(2023, 1, 3).unwrap(),
        exchange_from: date(3),
        exchange_through: date(31),
        put_from: date(3),
        put_through: date(31),
        put_per_unit_fen: 110,
        holdings: BTreeMap::from([(actor(holder), 1)]),
    }
}
fn trust(cash: u128) -> EbTrustConfigV13 {
    let mut c = common::empty_eb_terms();
    c.tranches = vec![tranche("t", "h")];
    c.opening_lots = vec![EbTrustLotV13 {
        property: scope(0, 2),
        domain: EbTrustPropertyDomainV13::SegregatedTrust("trust".into()),
        registered_owner: actor("trustee"),
        residual_owner: actor("sponsor"),
        registered_at: at(2),
        sale_from: date(2),
        security_id: Some("trust".into()),
        perfected_at: Some(at(2)),
        eligible: true,
    }];
    c.opening_cash = [
        ("sponsor", 100),
        ("trust", cash),
        ("trustee", 0),
        ("payer", 1000),
        ("tax", 0),
        ("buyer", 1000),
        ("h", 0),
        ("h2", 0),
    ]
    .into_iter()
    .map(|(a, q)| (actor(a), q))
    .collect();
    c.maintenance.cure_business_days = 1;
    c
}
fn elect(
    id: &str,
    kind: EbTrustElectionKindV13,
    units: u64,
    day: u8,
) -> (ActorIdV11, EbTrustActionV13) {
    (
        actor("h"),
        EbTrustActionV13::Elect {
            election_id: id.into(),
            tranche_id: "t".into(),
            kind,
            units,
            settle_at: at(day),
        },
    )
}
fn jstate() -> (EbJudicialFreezeRolloverTerms, EbJudicialFreezeRolloverState) {
    let pool = EbPledgePoolConfig {
        tranches: vec![EbTrancheTerms {
            id: "t".into(),
            units: 1,
            principal_minor_units: 6000,
            exchange_price_minor_units: 1000,
            conversion_start: date(3),
            conversion_end: date(12),
            maturity_date: date(12),
            delivery_lag_sessions: 1,
            waterfall_rank: 0,
        }],
        initial: EbPledgePoolState {
            lots: vec![EbShareLot {
                id: "x".into(),
                pledged_shares: 10,
                reserved_shares: 0,
                unlock_date: None,
                judicially_frozen: false,
                freeze_release_date: None,
                covenant_weight: 1.,
            }],
            active_units: vec![1],
            collateral_cash_minor_units: 0,
            sponsor_free_shares: 0,
            sponsor_free_cash_minor_units: 0,
            cure_deadline: None,
            pending_deliveries: vec![],
            liquidation_started: false,
            underlying_defaulted: false,
            liquidation_claims_minor_units: vec![0],
            last_session: None,
        },
        legal_events: vec![],
        allocation: EbAllocationRule::SubmissionFifo,
        maintenance_ratio: 0.5,
        liquidation_ratio: 0.,
        topup_target_ratio: 1.5,
        cure_sessions: 2,
        topup_lot: 0,
        pending_exchange_rank: 0,
        include_reserved_in_coverage: true,
        pass_reserved_dividends_to_holders: true,
        max_joint_states: 10000,
    };
    let game = EbTopupDividendGameConfig {
        initial: EbGamePoolState::from_pool(&pool, vec![]).unwrap(),
        pool,
        settlement: EbGameSettlementConvention::AtomicAtDelivery,
        security: EbGameSecurityConvention::SharedCrossDefault,
        allow_strategic_default: true,
        sponsor_actions: vec![EbSponsorCureAction::Defer],
        holder_submission_choices: vec![],
        holder_move_order: vec![0],
        dividend_rules: vec![EbGameDividendRule::EscrowRetention],
        dividends: vec![],
        fund_dividend_shortfall_from_sponsor: false,
        breach_window_sessions: 1,
        breach_required_sessions: 1,
        max_joint_states: 10000,
    };
    let state = EbJudicialFreezeRolloverState::from_pool(&game).unwrap();
    (
        EbJudicialFreezeRolloverTerms {
            pool: game,
            max_slices: 32,
            max_rolls: 2,
            max_explored_states: 1000,
        },
        state,
    )
}
fn jnode(day: u8) -> EbJudicialFreezeRolloverNode {
    EbJudicialFreezeRolloverNode {
        pool_node: EbPoolScenarioNode {
            session: EbPoolSession {
                date: date(day),
                stock_price: 10.,
                max_sale_shares: 10,
                liquidation_haircut: 0.,
                impact_per_float: 0.,
                free_float_shares: 1000,
                dividend_minor_units_per_share: 0,
                unsecured_cash_minor_units: 0,
            },
            submissions: vec![],
            issuer_default: false,
            underlying_default: false,
            successors: vec![],
        },
        legal_events: vec![],
        auction_bids: vec![],
        auction_settlement_date: date(day),
        court_release_date: date(day),
        authorized_disposal_cost_fen: 0,
        rollover_market_open: true,
        facility_offers: vec![],
    }
}
fn auction(n: u64) -> EbJudicialFreezeRolloverAction {
    EbJudicialFreezeRolloverAction {
        action_id: "a".into(),
        cure: EbSponsorCureAction::Defer,
        disposal_slice_id: (n > 0).then(|| "x".into()),
        disposal_quantity: n,
        reserve_price_fen: 1000,
        facility_offer_id: None,
    }
}
fn order(id: &str, kind: EbJudicialOrderKind) -> EbJudicialOrder {
    EbJudicialOrder {
        order_id: id.into(),
        slice_id: "x".into(),
        share_range: (0, 10),
        creditor_id: id.into(),
        kind,
        claim_cap_fen: 3000,
        freezes_fruits: false,
        pledgee_priority_recognized: true,
        expiry: EbJudicialExpiryRule::Never,
    }
}
fn bid() -> EbJudicialAuctionBid {
    EbJudicialAuctionBid {
        bidder_id: "b".into(),
        quantity: 10,
        price_fen: 1000,
        funded_cash_fen: 10000,
        pays_on_settlement: true,
    }
}
fn rnode(day: u8, phase: ReorgPhaseV11) -> ReorgNodeV11 {
    ReorgNodeV11 {
        at: at(day),
        phase,
        cash_open: true,
        securities_open: true,
        realize_assets: vec![],
        court: None,
        stages: vec![],
        successors: vec![],
    }
}
fn reorg(cash: u128, demands: &[u128]) -> ReorgConfigV11 {
    let mut initial = common::empty_reorg_state();
    initial
        .domain_cash_fen
        .insert(PropertyDomainV11::DebtorEstate("estate".into()), cash);
    initial.actor_cash_fen = [("owner", 0), ("a", 0), ("b", 0), ("c", 0), ("i", 1000)]
        .into_iter()
        .map(|(a, q)| (actor(a), q))
        .collect();
    for (&amount, name) in demands.iter().zip(["a", "b", "c"]) {
        initial.claims.push(ReorgClaimV11 {
            claim_id: name.into(),
            creditor: actor(name),
            debtor_id: "estate".into(),
            class: ReorgClassV11::Ordinary,
            admitted_fen: amount,
            collateral_asset_ids: vec![],
            prior_recovered_fen: 0,
            deficiency_to_ordinary: false,
            voting_eligible: true,
        });
    }
    ReorgConfigV11 {
        initial,
        assets: vec![],
        plans: vec![],
        debtor_id: "estate".into(),
        proposer: actor("owner"),
        ballot_record_at: BTreeMap::new(),
        trust_residual_owner: BTreeMap::new(),
        old_equity_votes: BTreeMap::from([(actor("owner"), 1)]),
        equity_pass_fraction: ExactRatio::new(2, 3).unwrap(),
        liquidation_estate_cost_fen: 0,
        same_class_discrimination_authority: BTreeMap::new(),
        max_histories: 256,
        max_actions_per_stage: 8,
        max_depth: 8,
    }
}

#[test]
fn resumed_elections_bind_cash_whole_shares_and_holder_units() {
    use EbTrustElectionKindV13::{Exchange, Put};
    let c = trust(110);
    let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
    let run = |s: &EbTrustStateV13| advance_eb_trust_margin_state_v13(&c, s, &tnode(4), &[]);
    for kind in [Put, Exchange] {
        let reserved =
            advance_eb_trust_margin_state_v13(&c, &s, &tnode(3), &[elect("x", kind, 1, 4)])
                .unwrap()
                .state;
        let paid = run(&reserved).unwrap().state;
        assert!(paid.closed);
        let put = kind == Put;
        assert_eq!(
            (
                paid.cash[&actor("h")],
                paid.debts["t"].retired_cash,
                paid.debts["t"].retired_exchange
            ),
            if put { (110, 1, 0) } else { (0, 0, 1) }
        );
        let mut bad = reserved.clone();
        bad.elections[0].cash_fen = if put { 1 } else { 100 };
        bad.elections[0].reserved.clear();
        assert!(run(&bad).is_err());
        let mut bad = reserved.clone();
        bad.elections[0].holder = actor("h2");
        assert!(run(&bad).is_err());
        let mut bad = reserved.clone();
        bad.elections[0].elected_at = at(2);
        assert!(run(&bad).is_err());
        let mut bad = paid;
        bad.elections[0].cash_fen += 1;
        assert!(advance_eb_trust_margin_state_v13(&c, &bad, &tnode(5), &[]).is_err());
        assert!(advance_eb_trust_margin_state_v13(&c, &reserved, &tnode(5), &[]).is_err());
    }
    let mut bad = s;
    bad.closed = true;
    assert!(run(&bad).is_err());
}

#[test]
fn same_day_put_precedes_exchange_and_a_frozen_strike_keeps_its_cash_tail() {
    use EbTrustElectionKindV13::{Exchange, Put};
    let mut c = trust(110);
    c.tranches[0].exchange_price_fen = q(60);
    let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
    let exchange = elect("e", Exchange, 1, 3);
    let run = |choices: &[_]| {
        advance_eb_trust_margin_state_v13(&c, &s, &tnode(3), choices)
            .unwrap()
            .state
    };
    let x = run(std::slice::from_ref(&exchange));
    assert_eq!(
        (x.elections[0].reserved.as_slice(), x.cash[&actor("h")]),
        (&[scope(0, 1)][..], 40)
    );
    let put = elect("p", Put, 1, 3);
    for choices in [[exchange.clone(), put.clone()], [put, exchange]] {
        let x = run(&choices);
        assert_eq!((x.debts["t"].retired_cash, x.cash[&actor("h")]), (1, 110));
        assert_eq!(
            x.elections
                .iter()
                .find(|e| e.kind == Exchange)
                .unwrap()
                .status,
            EbTrustElectionStatusV13::Failed
        );
    }
}

#[test]
fn default_allocation_separates_colon_labels_and_requires_funded_title() {
    let mut c = trust(0);
    c.tranches = vec![tranche("t", "e:h"), tranche("t:e", "h")];
    c.opening_cash.insert(actor("e:h"), 0);
    c.default_trade_id = Some("sale".into());
    c.default_discharge_authority = Some("law".into());
    c.trades = vec![EbTrustTradeV13 {
        trade_id: "sale".into(),
        buyer: actor("buyer"),
        property: vec![scope(0, 2)],
        total_fen: 101,
        at: at(3),
    }];
    let mut n = tnode(3);
    n.require_closed = true;
    for _ in 0..2 {
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let x = advance_eb_trust_margin_state_v13(&c, &s, &n, &[])
            .unwrap()
            .state;
        assert!(x.defaulted && x.closed);
        assert_eq!(
            (
                x.cash[&actor("buyer")],
                x.cash[&actor("e:h")],
                x.cash[&actor("h")]
            ),
            (899, 51, 50)
        );
        assert_eq!(x.debts["t"].discharged_fen, q(49));
        assert_eq!(x.debts["t:e"].discharged_fen, q(50));
        c.tranches.reverse();
    }
    let mut empty = c.clone();
    empty.trades[0].property.clear();
    assert!(initialize_eb_trust_margin_state_v13(&empty).is_err());
    c.trades[0].buyer = actor("trust");
    assert!(initialize_eb_trust_margin_state_v13(&c).is_err());
}

#[test]
fn marked_title_holds_its_place_and_equal_queue_positions_are_unresolved() {
    let (cfg, s) = jstate();
    let mut n = jnode(3);
    let mark = order(
        "a",
        JudicialMark {
            disposal_authorized: true,
        },
    );
    let wait = order("b", WaitingFreeze { queue_order: 1 });
    n.legal_events = vec![Issue(mark.clone()), Issue(wait.clone())];
    let x = advance_eb_judicial_freeze_rollover_state(&cfg, &s, &n, &auction(0), &cal()).unwrap();
    assert_eq!(x.promoted_shares, 0);
    let mut next = jnode(4);
    next.legal_events = vec![Release {
        order_id: "a".into(),
        share_range: (2, 7),
    }];
    let y = advance_eb_judicial_freeze_rollover_state(&cfg, &x.state, &next, &auction(0), &cal())
        .unwrap();
    assert_eq!(y.promoted_shares, 5);
    assert_eq!(
        y.state
            .orders
            .iter()
            .filter(|o| o.kind == EffectiveFreeze)
            .count(),
        1
    );
    let tied = order("c", WaitingFreeze { queue_order: 1 });
    for mut events in [vec![], vec![Issue(mark)]] {
        events.extend([Issue(wait.clone()), Issue(tied.clone())]);
        n.legal_events = events;
        assert!(
            advance_eb_judicial_freeze_rollover_state(&cfg, &s, &n, &auction(0), &cal()).is_err()
        );
    }
}

#[test]
fn controlled_proceeds_survive_sale_and_release_once_at_the_court_clock() {
    let (cfg, s) = jstate();
    let mut n = jnode(3);
    n.legal_events = vec![Issue(order(
        "a",
        JudicialMark {
            disposal_authorized: true,
        },
    ))];
    n.auction_bids = vec![bid()];
    n.auction_settlement_date = date(4);
    n.court_release_date = date(5);
    n.authorized_disposal_cost_fen = 100;
    let sold = advance_eb_judicial_freeze_rollover_state(&cfg, &s, &n, &auction(10), &cal())
        .unwrap()
        .state;
    assert!(sold.court_cash.is_empty());
    assert_eq!(sold.pool.pool.lots[0].pledged_shares, 10);
    let settled =
        advance_eb_judicial_freeze_rollover_state(&cfg, &sold, &jnode(4), &auction(0), &cal())
            .unwrap();
    assert_eq!(
        (
            settled.settled_auction_fen,
            settled.auction_costs_fen,
            settled.state.pool.pool.lots[0].pledged_shares
        ),
        (10000, 100, 0)
    );
    let receipt = &settled.state.court_cash[0];
    assert_eq!(receipt.controlled_proceeds_fen, 9900);
    let mut next = jnode(4);
    next.legal_events = vec![ReleaseControlledCash {
        cash_id: receipt.cash_id.clone(),
    }];
    assert!(
        advance_eb_judicial_freeze_rollover_state(&cfg, &sold, &next, &auction(0), &cal()).is_err()
    );
    next.pool_node.session.date = date(5);
    let release =
        advance_eb_judicial_freeze_rollover_state(&cfg, &settled.state, &next, &auction(0), &cal())
            .unwrap();
    assert!(release.state.court_cash.is_empty());
    assert_eq!(release.state.competing_creditor_recoveries_fen["a"], 3000);
    assert_eq!(release.state.pool.pool.collateral_cash_minor_units, 6900);
    assert_eq!(
        (
            release.cash_conservation_residual_fen,
            release.share_conservation_residual,
            release.debt_conservation_residual_fen
        ),
        (0, 0, 0)
    );
    next.pool_node.session.date = date(8);
    assert!(
        advance_eb_judicial_freeze_rollover_state(&cfg, &release.state, &next, &auction(0), &cal())
            .is_err()
    );
}

#[test]
fn fruit_on_a_split_slice_can_be_released_against_its_order() {
    let (cfg, s) = jstate();
    let mut n = jnode(3);
    n.legal_events = vec![Issue(EbJudicialOrder {
        freezes_fruits: true,
        share_range: (2, 7),
        ..order(
            "a",
            JudicialMark {
                disposal_authorized: true,
            },
        )
    })];
    n.pool_node.session.dividend_minor_units_per_share = 10;
    let x = advance_eb_judicial_freeze_rollover_state(&cfg, &s, &n, &auction(0), &cal()).unwrap();
    let receipt = &x.state.court_cash[0];
    assert_eq!(receipt.controlled_proceeds_fen, 50);
    let mut next = jnode(4);
    next.legal_events = vec![ReleaseControlledCash {
        cash_id: receipt.cash_id.clone(),
    }];
    let release = |s: &EbJudicialFreezeRolloverState| {
        advance_eb_judicial_freeze_rollover_state(&cfg, s, &next, &auction(0), &cal())
    };
    let z = release(&x.state).unwrap();
    assert_eq!(z.state.pool.pool.collateral_cash_minor_units, 100);
    let mut bad = x.state.clone();
    bad.court_cash[0].claim_cap_fen = 1;
    assert!(release(&bad).is_err());
    let mut bad = x.state;
    bad.court_cash[0].creditor_id = "b".into();
    assert!(release(&bad).is_err());
}

#[test]
fn malformed_auction_rows_fail_before_cash_or_shares_move() {
    let (cfg, s) = jstate();
    let mut n = jnode(3);
    n.auction_settlement_date = date(4);
    n.court_release_date = date(5);
    n.auction_bids = vec![bid()];
    let sold = advance_eb_judicial_freeze_rollover_state(&cfg, &s, &n, &auction(2), &cal())
        .unwrap()
        .state;
    let settle = |s: &EbJudicialFreezeRolloverState| {
        advance_eb_judicial_freeze_rollover_state(&cfg, s, &jnode(4), &auction(0), &cal())
    };
    let mut bad = sold.clone();
    bad.auction_receivables[0].cost_fen = 2001;
    assert!(settle(&bad).is_err());
    let mut bad = sold.clone();
    bad.auction_receivables[0].quantity = 0;
    assert!(settle(&bad).is_err());
    let mut bad = sold.clone();
    bad.auction_receivables
        .push(bad.auction_receivables[0].clone());
    assert!(settle(&bad).is_err());
    let mut bad = sold.clone();
    bad.auction_receivables[0].court_release_date = date(3);
    assert!(settle(&bad).is_err());
    let settled = settle(&sold).unwrap();
    assert_eq!(settled.settled_auction_fen, 2000);
}

#[test]
fn equity_cash_surplus_follows_largest_fraction_then_stable_actor_id() {
    for (weights, expected) in [
        ([1u64, 9], (0, 1)),
        ([3, 7], (0, 1)),
        ([1, 1], (1, 0)),
        ([0, 5], (0, 1)),
    ] {
        let mut c = reorg(1, &[]);
        c.old_equity_votes = BTreeMap::from([(actor("a"), weights[0]), (actor("b"), weights[1])]);
        let x = advance_cb_eb_reorganization_state_v11(
            &c,
            &c.initial,
            &rnode(3, ReorgPhaseV11::Execution),
            &[],
            &cal(),
        )
        .unwrap();
        assert_eq!(
            (
                x.state.actor_cash_fen[&actor("a")],
                x.state.actor_cash_fen[&actor("b")]
            ),
            expected
        );
    }
}

#[test]
fn allocations_keep_signed_fractional_residuals_without_widening_fen() {
    let big = 1u128 << 100;
    let demands = BTreeMap::from([("a".into(), q(big)), ("b".into(), q(big + 1))]);
    let (paid, r) = allocate_w15_rank_v15(big + 1, &demands).unwrap();
    // Exact quotas have fractional parts (big/2)/(2 big + 1) and its complement.
    assert_eq!((paid["a"], paid["b"]), (big / 2, big / 2 + 1));
    let n = 1i128 << 99;
    assert_eq!(r["a"], ExactValueV11::new(n, 2 * big + 1).unwrap());
    assert_eq!(r["b"], ExactValueV11::new(-n, 2 * big + 1).unwrap());
    let c = reorg(big + 1, &[big, big + 1]);
    let x = liquidate_segregated_reorg_estate_v11(&c, &c.initial).unwrap();
    assert_eq!(x.paid_fen_by_claim, paid);
    let large = 1u128 << 127;
    let c = reorg(large, &[large]);
    assert_eq!(
        liquidate_segregated_reorg_estate_v11(&c, &c.initial)
            .unwrap()
            .paid_fen_by_claim["a"],
        large
    );
    let demands = BTreeMap::from([("a".into(), q(large)), ("b".into(), q(large - 1))]);
    let (paid, r) = allocate_w15_rank_v15(large + 1, &demands).unwrap();
    assert_eq!((paid["a"], paid["b"]), (large / 2 + 1, large / 2));
    assert_eq!(
        r["a"].checked_add(&r["b"]).unwrap(),
        ExactValueV11::from_fen(0).unwrap()
    );
}

#[test]
fn capped_rank_skips_sub_fen_claims_and_leaves_unpayable_tail() {
    let demands = BTreeMap::from([
        ("a".into(), ExactRatio::new(9, 10).unwrap()),
        ("b".into(), ExactRatio::new(19, 10).unwrap()),
        ("c".into(), ExactRatio::new(11, 5).unwrap()),
    ]);
    let (paid, r) = allocate_w15_rank_v15(5, &demands).unwrap();
    assert_eq!((paid["a"], paid["b"], paid["c"]), (0, 1, 2));
    assert_eq!(r["a"], ExactValueV11::new(9, 10).unwrap());
    assert_eq!(r["b"], ExactValueV11::new(9, 10).unwrap());
    assert_eq!(r["c"], ExactValueV11::new(1, 5).unwrap());
    let (paid, r) = allocate_w15_rank_v15(2, &demands).unwrap();
    assert_eq!((paid["a"], paid["b"], paid["c"]), (0, 1, 1));
    assert_eq!(r["a"], ExactValueV11::new(9, 25).unwrap());
    assert_eq!(r["b"], ExactValueV11::new(-6, 25).unwrap());
    assert_eq!(r["c"], ExactValueV11::new(-3, 25).unwrap());
}
fn plan_config(demands: &[u128]) -> ReorgConfigV11 {
    let mut c = reorg(0, demands);
    c.initial.selected_plan_id = Some("p".into());
    c.old_equity_votes.clear();
    c.plans = vec![ReorgPlanV11 {
        plan_id: "p".into(),
        debtor_id: "estate".into(),
        investor: actor("i"),
        new_money_fen: 0,
        investor_equity_units: 0,
        retained_equity_units: 0,
        post_plan_equity_value_fen: q(0),
        administrative_cost_fen: 0,
        distributions: c
            .initial
            .claims
            .iter()
            .map(|d| ReorgDistributionV11 {
                claim_id: d.claim_id.clone(),
                cash_fen: 0,
                new_equity_units: 0,
                debt_extinguished_fen: d.admitted_fen,
            })
            .collect(),
    }];
    c
}

#[test]
fn statutory_ballot_register_cannot_omit_inflate_or_reassign_creditor_debt() {
    use ReorgClassV11::Ordinary;
    let mut c = plan_config(&[6, 4]);
    c.ballot_record_at.insert(("p".into(), 1), at(3));
    let n = rnode(3, ReorgPhaseV11::FirstBallot);
    let s = advance_cb_eb_reorganization_state_v11(&c, &c.initial, &n, &[], &cal())
        .unwrap()
        .state;
    let vote = |s: &ReorgStateV11| {
        advance_cb_eb_reorganization_state_v11(
            &c,
            s,
            &rnode(4, ReorgPhaseV11::FirstBallot),
            &[(
                actor("a"),
                ReorgActionV11::Vote {
                    class: Ordinary,
                    attends: true,
                    yes: true,
                },
            )],
            &cal(),
        )
    };
    assert!(!vote(&s).unwrap().class_passes[&Ordinary]);
    let key = |a: &str| ("p".to_owned(), 1, Ordinary, actor(a));
    let mut bad = s.clone();
    bad.voting_claims_fen.remove(&key("b"));
    assert!(vote(&bad).is_err());
    let mut bad = s.clone();
    bad.voting_claims_fen.insert(key("a"), 8);
    assert!(vote(&bad).is_err());
    let mut bad = s.clone();
    bad.voting_claims_fen.insert(key("c"), 1);
    assert!(vote(&bad).is_err());
    let mut bad = s.clone();
    bad.ballots.push(ReorgBallotV11 {
        plan_id: "p".into(),
        round: 1,
        class: Ordinary,
        creditor: actor("c"),
        attends: true,
        yes: true,
    });
    assert!(vote(&bad).is_err());
    let mut bad = s;
    bad.last_processed = Some(at(2));
    assert!(vote(&bad).is_err());
}

#[test]
fn execution_is_bound_to_the_confirmed_version_and_surviving_claims() {
    let mut c = plan_config(&[50, 50]);
    c.initial.confirmed_plan_id = Some("p".into());
    c.initial.phase = ReorgPhaseV11::CourtDecision;
    c.initial.last_processed = Some(at(2));
    c.initial.claims[0].prior_recovered_fen = 50;
    c.plans[0].distributions[0].debt_extinguished_fen = 0;
    let run = |c: &ReorgConfigV11| {
        advance_cb_eb_reorganization_state_v11(
            c,
            &c.initial,
            &rnode(3, ReorgPhaseV11::Execution),
            &[],
            &cal(),
        )
    };
    assert!(run(&c).unwrap().state.issued_equity_units.is_empty());
    let mut bad = c.clone();
    bad.plans[0].distributions[0].new_equity_units = 10;
    assert!(run(&bad).is_err());
    let mut bad = c.clone();
    bad.initial.selected_plan_id = Some("wrong".into());
    assert!(run(&bad).is_err());
    let mut bad = c.initial.clone();
    bad.claims[0].prior_recovered_fen = 0;
    assert!(liquidate_segregated_reorg_estate_v11(&c, &bad).is_err());
}

#[test]
fn large_post_plan_value_is_apportioned_before_the_signed_wealth_conversion() {
    let mut c = plan_config(&[50]);
    c.initial.confirmed_plan_id = Some("p".into());
    c.initial.phase = ReorgPhaseV11::CourtDecision;
    c.initial.last_processed = Some(at(2));
    c.plans[0].post_plan_equity_value_fen = q(1u128 << 100);
    c.plans[0].distributions[0].new_equity_units = u64::MAX;
    let x = solve_cb_eb_reorganization_game_v11(&c, &[rnode(3, ReorgPhaseV11::Execution)], &cal())
        .unwrap();
    assert_eq!(
        x.values_fen[&actor("a")],
        ExactValueV11::from_fen(1u128 << 100).unwrap()
    );
}

#[test]
fn detached_dividend_slices_cannot_be_redirected_or_marked_partially_paid() {
    let mut c = trust(0);
    c.tranches[0].holdings.insert(actor("h2"), 1);
    c.dividends = vec![EbTrustDividendTermsV13 {
        event_id: "event".into(),
        record_at: at(3),
        ex_at: at(3),
        pay_at: at(5),
        gross_per_share_fen: 11,
        tax_per_share_fen: 1,
        record_beneficiaries: vec![(scope(0, 1), actor("h")), (scope(1, 2), actor("h2"))],
        rule: EbGameDividendRule::FullPassThrough,
    }];
    let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
    let x = advance_eb_trust_margin_state_v13(&c, &s, &tnode(3), &[])
        .unwrap()
        .state;
    let run = |s: &EbTrustStateV13| advance_eb_trust_margin_state_v13(&c, s, &tnode(5), &[]);
    let paid = run(&x).unwrap().state;
    assert_eq!(
        (
            paid.cash[&actor("tax")],
            paid.cash[&actor("h")],
            paid.cash[&actor("h2")]
        ),
        (2, 10, 10)
    );
    let mut bad = x.clone();
    bad.dividend_claims[0].recipient = actor("h2");
    assert!(run(&bad).is_err());
    let mut bad = x.clone();
    bad.dividend_claims[0].paid = true;
    assert!(run(&bad).is_err());
    let mut bad = x;
    bad.processed.insert("pay:event".into());
    bad.dividend_claims.iter_mut().for_each(|x| x.paid = true);
    assert!(run(&bad).is_err());
}

#[test]
fn sponsor_topup_and_margin_call_require_registered_title_and_exact_cure_clock() {
    let mut c = trust(0);
    let mut lot = c.opening_lots[0].clone();
    lot.property = scope(2, 10);
    lot.domain = EbTrustPropertyDomainV13::SponsorOwn;
    lot.registered_at = at(4);
    lot.registered_owner = actor("sponsor");
    lot.perfected_at = None;
    lot.security_id = None;
    c.opening_lots.push(lot);
    c.share_topups
        .insert("post".into(), (vec![scope(2, 10)], at(3)));
    let mut n = tnode(3);
    n.mark_fen = q(10);
    n.observe = true;
    let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
    let choice = [(
        actor("sponsor"),
        EbTrustActionV13::PostShares {
            topup_id: "post".into(),
        },
    )];
    assert!(advance_eb_trust_margin_state_v13(&c, &s, &n, &choice).is_err());
    let open = advance_eb_trust_margin_state_v13(&c, &s, &n, &[])
        .unwrap()
        .state;
    let mut bad = open.clone();
    bad.calls[0].due_at.phase += 1;
    assert!(advance_eb_trust_margin_state_v13(&c, &bad, &tnode(4), &[]).is_err());
    let mut bad = open.clone();
    bad.calls[0].status = EbTrustCallStatusV13::Cured;
    assert!(advance_eb_trust_margin_state_v13(&c, &bad, &tnode(4), &[]).is_err());
    c.share_topups
        .insert("post".into(), (vec![scope(2, 10)], at(4)));
    n.at = at(4);
    n.observe = false;
    let cured = advance_eb_trust_margin_state_v13(&c, &open, &n, &choice)
        .unwrap()
        .state;
    assert_eq!(cured.calls[0].cured_at, Some(at(4)));
    assert_eq!(cured.calls[0].status, EbTrustCallStatusV13::Cured);
}

#[test]
fn judicial_game_validates_the_resumed_register_before_indexing_the_holder_menu() {
    let (mut terms, initial) = jstate();
    terms.pool.holder_submission_choices = vec![vec![0]];
    let mut config = EbJudicialFreezeRolloverGameConfig {
        initial,
        terms,
        sponsor_actions: vec![vec![auction(0)]; 2],
        max_actions_per_state: 2,
        max_depth: 8,
    };
    config.initial.pool.pool.collateral_cash_minor_units = 6000;
    let mut spec = common::base_cb_spec("t", date(2), date(3), date(12), date(3), 10., 100.);
    spec.instrument_class = InstrumentClass::Exchangeable;
    spec.face_per_unit = 60.;
    spec.conversion.initial_ratio = 6.;
    spec.conversion.settlement_lag_days = 1;
    let contracts = [common::resolve_sse_2024(spec, date(3))];
    let market = common::flat_market(date(3), vec![0.25, 1.], 0., Some(0.), 10., 0., None);
    let mut root = jnode(3);
    root.pool_node.successors = vec![(1, 1.)];
    let mut last = jnode(12);
    last.pool_node.underlying_default = true;
    let nodes = [root, last];
    let run = |cfg: &EbJudicialFreezeRolloverGameConfig| {
        solve_eb_judicial_freeze_disposal_and_rollover_game(&contracts, &market, cfg, &nodes)
    };
    assert_eq!(run(&config).unwrap().value_by_tranche, vec![60.]);
    config.initial.pool.pool.active_units.clear();
    assert!(run(&config).is_err());
}
#[test]
fn registered_lots_keep_their_opening_transfer_date_and_residual_interest() {
    use EbTrustPropertyDomainV13::*;
    let mut c = trust(110);
    c.opening_lots[0].sale_from = date(4);
    let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
    let run = |s: &EbTrustStateV13| advance_eb_trust_margin_state_v13(&c, s, &tnode(3), &[]);
    assert_eq!(run(&s).unwrap().deliverable_shares, 0);
    for amend in [
        (|l: &mut EbTrustLotV13| l.sale_from = date(2)) as fn(&mut EbTrustLotV13),
        |l| l.residual_owner = actor("tax"),
        |l| l.eligible = false,
        |l| l.domain = SegregatedTrust("other".into()),
        |l| {
            l.domain = SponsorOwn;
            l.registered_owner = actor("sponsor");
            l.perfected_at = None;
            l.security_id = None;
        },
        |l| {
            l.domain = HolderDelivered(actor("h2"));
            l.registered_owner = actor("h2");
            l.perfected_at = None;
            l.security_id = None;
        },
        |l| {
            l.domain = BuyerDelivered(actor("buyer"));
            l.registered_owner = actor("buyer");
            l.perfected_at = None;
            l.security_id = None;
        },
    ] {
        let mut changed = s.clone();
        amend(&mut changed.lots[0]);
        assert!(run(&changed).is_err());
    }
    let next = advance_eb_trust_margin_state_v13(&c, &s, &tnode(4), &[]).unwrap();
    assert_eq!(next.deliverable_shares, 2);
}

#[test]
fn a_settled_sale_requires_the_corresponding_lot_and_buyer() {
    let mut c = trust(0);
    c.trades = vec![EbTrustTradeV13 {
        trade_id: "part".into(),
        buyer: actor("buyer"),
        property: vec![scope(1, 2)],
        total_fen: 85,
        at: at(3),
    }];
    let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
    let settled = advance_eb_trust_margin_state_v13(
        &c,
        &s,
        &tnode(3),
        &[(
            actor("sponsor"),
            EbTrustActionV13::Realize {
                trade_id: "part".into(),
            },
        )],
    )
    .unwrap()
    .state;
    let run = |s: &EbTrustStateV13| advance_eb_trust_margin_state_v13(&c, s, &tnode(4), &[]);
    assert_eq!(run(&settled).unwrap().deliverable_shares, 1);
    let mut missing = settled.clone();
    missing.processed.remove("trade:part");
    assert!(run(&missing).is_err());
    let mut wrong = settled.clone();
    let sold = wrong
        .lots
        .iter_mut()
        .find(|l| l.registered_owner == actor("buyer"))
        .unwrap();
    sold.domain = EbTrustPropertyDomainV13::BuyerDelivered(actor("h2"));
    sold.registered_owner = actor("h2");
    assert!(run(&wrong).is_err());
    let mut inconsistent = settled;
    inconsistent.lots = c.opening_lots.clone();
    assert!(run(&inconsistent).is_err());
}

#[test]
fn partial_auction_keeps_the_order_and_payment_priority_after_expiry() {
    let (cfg, s) = jstate();
    let mut n = jnode(3);
    let mut mark = order(
        "a",
        JudicialMark {
            disposal_authorized: true,
        },
    );
    mark.expiry = EbJudicialExpiryRule::Through(date(3));
    n.legal_events = vec![Issue(mark)];
    n.auction_bids = vec![bid()];
    n.court_release_date = date(5);
    let held = advance_eb_judicial_freeze_rollover_state(&cfg, &s, &n, &auction(1), &cal())
        .unwrap()
        .state;
    let next = |s: &EbJudicialFreezeRolloverState| {
        advance_eb_judicial_freeze_rollover_state(&cfg, s, &jnode(4), &auction(0), &cal())
    };
    let mut different = held.clone();
    different.court_cash[0].order_id = "wrong".into();
    assert!(next(&different).is_err());
    let mut different = held.clone();
    different.court_cash[0].pledgee_priority_recognized = false;
    assert!(next(&different).is_err());
    let expired = next(&held).unwrap().state;
    assert!(expired.orders.is_empty());
    let mut n = jnode(5);
    n.legal_events = vec![ReleaseControlledCash {
        cash_id: expired.court_cash[0].cash_id.clone(),
    }];
    let x =
        advance_eb_judicial_freeze_rollover_state(&cfg, &expired, &n, &auction(0), &cal()).unwrap();
    assert_eq!(x.state.order_recoveries_fen["a"], 0);
    assert_eq!(x.state.pool.pool.collateral_cash_minor_units, 1000);
}
