mod common;

use ccb::*;
use common::empty_handoff;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

fn a(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}
fn at(day: u8) -> InstitutionalInstant {
    InstitutionalInstant {
        date: Date::from_ymd(2024, 1, day).unwrap(),
        phase: 0,
        sequence: 0,
    }
}

fn node(day: u8) -> EbReorgNodeV14 {
    EbReorgNodeV14 {
        at: at(day),
        cash_open: true,
        securities_open: true,
        court_events: vec![],
        fruit_event_ids: vec![],
        stages: vec![],
        successors: vec![],
        equity_value_fen: ExactRatio::integer(0),
        complete_if_performed: false,
    }
}
fn cash_node(day: u8) -> EbReorgNodeV14 {
    EbReorgNodeV14 {
        securities_open: false,
        equity_value_fen: ExactRatio::integer(1),
        ..node(day)
    }
}
fn ordinary_claim(id: &str, root: &str, creditor: &str, amount: u128) -> EbReorgClaimV14 {
    EbReorgClaimV14 {
        claim_id: id.into(),
        root_debt_id: root.into(),
        creditor: a(creditor),
        debtor_id: "debtor".into(),
        class: ReorgClassV11::Ordinary,
        admitted_fen: ExactRatio::integer(amount),
        cash_satisfied_fen: ExactRatio::integer(0),
        noncash_satisfied_fen: ExactRatio::integer(0),
        discharged_fen: ExactRatio::integer(0),
        remaining_fen: ExactRatio::integer(amount),
        estate_participation_basis_fen: ExactRatio::integer(amount),
        estate_receipts_fen: ExactRatio::integer(0),
        security_receipts_fen: ExactRatio::integer(0),
        voting_eligible: true,
        deficiency_to_ordinary: false,
    }
}
fn cash(fen: u128) -> EbReorgCashBalanceV14 {
    EbReorgCashBalanceV14 {
        fen,
        residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
    }
}

fn guarantee(claim_id: &str, maximum: u128) -> EbReorgRecourseV14 {
    EbReorgRecourseV14 {
        recourse_id: "r".into(),
        root_debt_id: "debt".into(),
        creditor_claim_id: claim_id.into(),
        guarantor: a("guarantor"),
        maximum_fen: ExactRatio::integer(maximum),
        guaranteed_paid_fen: ExactRatio::integer(0),
        estate_recovered_fen: ExactRatio::integer(0),
        future_claim_admitted: false,
        authority_id: "court".into(),
    }
}

#[test]
fn rank_allocator_obeys_fractional_only_remainder() {
    let demands = BTreeMap::from([
        (String::from("a"), 2),
        (String::from("b"), 1),
        (String::from("c"), 1),
    ]);
    let p = allocate_eb_reorg_integer_rank_v14(2, &demands).unwrap();
    assert_eq!(
        p.paid_fen.values().copied().collect::<Vec<_>>(),
        vec![1, 1, 0]
    );
}

#[test]
fn rank_allocator_rejects_empty_ids() {
    let demands = BTreeMap::from([(String::new(), 1)]);
    assert!(allocate_eb_reorg_integer_rank_v14(1, &demands).is_err());
}

#[test]
fn rank_allocator_row_permutation_is_deterministic() {
    let a = BTreeMap::from([
        (String::from("a"), 2),
        (String::from("b"), 1),
        (String::from("c"), 1),
    ]);
    let b = BTreeMap::from([
        (String::from("c"), 1),
        (String::from("a"), 2),
        (String::from("b"), 1),
    ]);
    assert_eq!(
        allocate_eb_reorg_integer_rank_v14(2, &a).unwrap().paid_fen,
        allocate_eb_reorg_integer_rank_v14(2, &b).unwrap().paid_fen
    );
}

#[test]
fn rank_allocator_exact_budget_has_no_fractional_adjustment() {
    let demands = BTreeMap::from([(String::from("a"), 3), (String::from("b"), 2)]);
    let p = allocate_eb_reorg_integer_rank_v14(5, &demands).unwrap();
    assert_eq!(p.paid_fen, demands);
    assert!(
        p.fractional_adjustment_fen
            .values()
            .all(|x| x.numerator == 0)
    );
}

#[test]
fn rank_allocator_zero_budget_preserves_demands() {
    let demands = BTreeMap::from([(String::from("a"), 3), (String::from("b"), 2)]);
    let p = allocate_eb_reorg_integer_rank_v14(0, &demands).unwrap();
    assert_eq!(p.remaining_pool_fen, 0);
    assert_eq!(p.paid_fen.values().sum::<u128>(), 0);
}

#[test]
fn import_handoff_enters_transfer_review_and_maps_trust_domains() {
    let (config, _) = empty_handoff();
    let property = EbPropertyIntervalV10 {
        lot_id: "lot".into(),
        start: 0,
        end: 10,
    };
    let legacy = EbTrustStateV13 {
        last_at: Some(at(2)),
        lots: vec![EbTrustLotV13 {
            property: property.clone(),
            domain: EbTrustPropertyDomainV13::SegregatedTrust("trust".into()),
            registered_owner: a("trustee"),
            residual_owner: a("trustee"),
            registered_at: at(1),
            sale_from: at(1).date,
            security_id: None,
            perfected_at: Some(at(1)),
            eligible: true,
        }],
        registry: EbJudicialRegistryCoreV13::default(),
        debts: BTreeMap::new(),
        strikes: BTreeMap::new(),
        elections: vec![],
        cash: BTreeMap::new(),
        observations: vec![],
        calls: vec![],
        dividend_claims: vec![],
        processed: BTreeSet::new(),
        facility_requests: BTreeSet::new(),
        funded_facilities: BTreeSet::new(),
        repaid_facilities: BTreeSet::new(),
        lender_debt_fen: BTreeMap::new(),
        pending_trades: BTreeSet::new(),
        pending_custody: vec![],
        defaulted: false,
        closed: false,
    };
    let imported = import_eb_trust_handoff_v14(&config, &legacy, &[], &[], &[]).unwrap();
    assert_eq!(imported.last_at, legacy.last_at);
    assert!(advance_eb_reorg_handoff_v14(&config, &imported, &node(1), &[]).is_err());
    assert_eq!(imported.phase, EbReorgPhaseV14::TransferReview);
    assert_eq!(
        imported.property[0].domain,
        EbReorgDomainV14::IndependentTrust("trust".into())
    );
}

#[test]
fn transfer_for_review_stays_orders_until_release() {
    let (config, mut state) = empty_handoff();
    state.registry.orders.push(EbJudicialOrderV10 {
        order_id: "o".into(),
        claim_id: "c".into(),
        registered_at: at(1),
        scope: vec![],
        requested_shares: 1,
        initial_status: EbOrderStatusV10::EffectiveFreeze,
        expiry: EbFreezeExpiryV10::Never,
        freezes_fruits: true,
    });
    let node = EbReorgNodeV14 {
        at: at(1),
        cash_open: false,
        securities_open: false,
        court_events: vec![EbReorgCourtEventV14::TransferForReview {
            event_id: "tr".into(),
            at: at(1),
            authority_id: "court".into(),
        }],
        fruit_event_ids: vec![],
        stages: vec![],
        successors: vec![],
        equity_value_fen: ExactRatio::integer(1),
        complete_if_performed: false,
    };
    let t = advance_eb_reorg_handoff_v14(&config, &state, &node, &[]).unwrap();
    assert!(t.state.stayed_orders.contains("o"));
}

#[test]
fn court_event_ids_cannot_create_or_block_investor_funding() {
    let (cfg, mut state) = funded_plan();
    state.processed.clear();
    state.phase = EbReorgPhaseV14::PreAcceptance;
    state.selected_plan_id = None;
    state.confirmed_plan_id = None;
    state
        .cash
        .insert(EbReorgAccountV14::Actor(a("guarantor")), cash(60));
    let mut transfer = node(3);
    transfer
        .court_events
        .push(EbReorgCourtEventV14::TransferForReview {
            event_id: "fund:1:p".into(),
            at: at(3),
            authority_id: "court".into(),
        });
    let mut moved = advance_eb_reorg_handoff_v14(&cfg, &state, &transfer, &[])
        .unwrap()
        .state;
    assert!(!moved.processed.contains("fund:1:p"));
    moved.phase = EbReorgPhaseV14::PlanVoting;
    moved.selected_plan_id = Some("p".into());
    let fund = (
        a("guarantor"),
        EbReorgActionV14::FundPlan {
            plan_id: "p".into(),
        },
    );
    let paid = advance_eb_reorg_handoff_v14(&cfg, &moved, &node(4), &[fund]).unwrap();
    assert_eq!(
        paid.state.cash[&EbReorgAccountV14::Actor(a("guarantor"))].fen,
        0
    );
    assert_eq!(
        paid.state.cash[&EbReorgAccountV14::Estate("debtor".into())].fen,
        120
    );
}

#[test]
fn detached_cash_fruit_is_classified_and_paid_once() {
    let (mut config, mut state) = empty_handoff();
    for id in ["sponsor", "trustee", "freeze", "guarantor", "payer"] {
        state
            .cash
            .insert(EbReorgAccountV14::Actor(a(id)), cash(100));
    }
    state
        .cash
        .insert(EbReorgAccountV14::Estate("debtor".into()), cash(0));
    state.fruits.push(EbReorgFruitV14 {
        fruit_id: "f".into(),
        source_property: EbPropertyIntervalV10 {
            lot_id: "lot".into(),
            start: 0,
            end: 1,
        },
        record_at: at(1),
        detached_at: at(1),
        payable_at: at(1),
        origin_domain: EbReorgDomainV14::ThirdParty("p".into()),
        resolved_domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
        beneficiary: a("trustee"),
        payer: a("payer"),
        controlling_order_ids: BTreeSet::new(),
        kind: EbReorgFruitKindV14::Cash {
            gross_fen: ExactRatio::integer(10),
            tax_fen: ExactRatio::integer(2),
        },
        funded_pool_id: None,
        paid: false,
        classification_authority_id: "court".into(),
    });
    config.opening = state.clone();
    let node = EbReorgNodeV14 {
        fruit_event_ids: vec!["f".into()],
        ..cash_node(1)
    };
    let mut closed = node.clone();
    closed.cash_open = false;
    assert!(advance_eb_reorg_handoff_v14(&config, &state, &closed, &[]).is_err());
    let mut imported = state.clone();
    imported.fruits[0].paid = true;
    let skip = advance_eb_reorg_handoff_v14(&config, &imported, &node, &[]).unwrap();
    assert_eq!(skip.total_outflow_fen, 0);
    let game =
        solve_eb_reorg_handoff_game_v14(&config, &state, std::slice::from_ref(&node)).unwrap();
    assert_eq!(
        game.values_fen[&a("tax")],
        ExactValueV11::from_fen(2).unwrap()
    );
    let t = advance_eb_reorg_handoff_v14(&config, &state, &node, &[]).unwrap();
    assert_eq!(
        t.state.cash[&EbReorgAccountV14::Estate("debtor".into())].fen,
        8
    );
    assert!(t.state.fruits[0].paid);
    assert_eq!(t.total_inflow_fen, t.total_outflow_fen);
}

#[test]
fn guarantor_payment_credits_claim_and_records_subrogation() {
    let (mut config, mut state) = empty_handoff();
    let claim = ordinary_claim("claim", "debt", "trustee", 10);
    state.claims.push(claim);
    state
        .cash
        .insert(EbReorgAccountV14::Actor(a("guarantor")), cash(10));
    state
        .cash
        .insert(EbReorgAccountV14::Actor(a("trustee")), cash(0));
    state.recourse.push(guarantee("claim", 10));
    config.opening = state.clone();
    let node = cash_node(1);
    let pay = (
        a("guarantor"),
        EbReorgActionV14::PayGuarantee {
            recourse_id: "r".into(),
            fen: 5,
        },
    );
    for mode in 0..3 {
        let mut bad = state.clone();
        let mut current = node.clone();
        match mode {
            0 => current.cash_open = false,
            1 => bad.recourse[0].root_debt_id = "someone-else".into(),
            _ => {
                let mut other = bad.claims[0].clone();
                other.claim_id = "subrogation:r".into();
                other.creditor = a("freeze");
                bad.claims.push(other);
            }
        }
        assert!(
            advance_eb_reorg_handoff_v14(&config, &bad, &current, std::slice::from_ref(&pay))
                .is_err()
        );
    }
    let t = advance_eb_reorg_handoff_v14(
        &config,
        &state,
        &node,
        &[(
            a("guarantor"),
            EbReorgActionV14::PayGuarantee {
                recourse_id: "r".into(),
                fen: 10,
            },
        )],
    )
    .unwrap();
    assert_eq!(
        t.state.cash[&EbReorgAccountV14::Actor(a("trustee"))].fen,
        10
    );
    assert!(t.state.recourse[0].future_claim_admitted);
    assert_eq!(t.state.claims[0].remaining_fen, ExactRatio::integer(0));
}

#[test]
fn partial_guarantee_payments_accumulate_subrogation_and_waterfall_exactly() {
    let (mut config, mut state) = empty_handoff();
    state.claims.extend([
        ordinary_claim("claim", "debt", "trustee", 10),
        ordinary_claim("other", "other-debt", "freeze", 3),
    ]);
    for id in ["guarantor", "trustee", "freeze"] {
        state.cash.insert(
            EbReorgAccountV14::Actor(a(id)),
            cash(if id == "guarantor" { 5 } else { 0 }),
        );
    }
    state.recourse.push(guarantee("claim", 10));
    config.opening = state.clone();
    let first = advance_eb_reorg_handoff_v14(
        &config,
        &state,
        &cash_node(1),
        &[(
            a("guarantor"),
            EbReorgActionV14::PayGuarantee {
                recourse_id: "r".into(),
                fen: 2,
            },
        )],
    )
    .unwrap()
    .state;
    let second = advance_eb_reorg_handoff_v14(
        &config,
        &first,
        &cash_node(2),
        &[(
            a("guarantor"),
            EbReorgActionV14::PayGuarantee {
                recourse_id: "r".into(),
                fen: 3,
            },
        )],
    )
    .unwrap()
    .state;
    let sub = second
        .claims
        .iter()
        .find(|claim| claim.claim_id == "subrogation:r")
        .unwrap();
    assert_eq!(sub.admitted_fen, ExactRatio::integer(5));
    assert_eq!(sub.remaining_fen, ExactRatio::integer(5));
    assert_eq!(sub.estate_participation_basis_fen, ExactRatio::integer(5));

    let mut after_payments = second;
    after_payments
        .cash
        .insert(EbReorgAccountV14::Court("pool".into()), cash(4));
    after_payments.cash.insert(
        EbReorgAccountV14::Estate("debtor".into()),
        EbReorgCashBalanceV14 {
            fen: 0,
            residual_claim_fen: ExactValueV11::new(1, 2).unwrap(),
        },
    );
    after_payments.pools.push(EbReorgCourtPoolV14 {
        pool_id: "pool".into(),
        cash_account: EbReorgAccountV14::Court("pool".into()),
        source_property: vec![],
        origin_domain: EbReorgDomainV14::ThirdParty("court".into()),
        controlling_order_ids: BTreeSet::new(),
        realized_at: at(2),
        already_delivered_before_handoff: true,
        ranks: vec![EbReorgRankV14 {
            rank: 1,
            claim_ids: vec!["subrogation:r".into(), "other".into()],
            authority_id: "court".into(),
        }],
        allocated_cost_claim_ids: BTreeSet::new(),
        residual_domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
    });
    after_payments.cash_permissions.insert(
        "release".into(),
        EbReorgCashInstructionV14 {
            instruction_id: "release".into(),
            pool_id: "pool".into(),
            valid_from: at(2),
            valid_through: at(3),
            ranks: vec![EbReorgRankV14 {
                rank: 1,
                claim_ids: vec!["subrogation:r".into(), "other".into()],
                authority_id: "court".into(),
            }],
            maximum_fen: 4,
            residual_destination: EbReorgAccountV14::Estate("debtor".into()),
            bankruptcy_court_authority: true,
            applicable_exception: None,
            authority_id: "court".into(),
        },
    );
    let node = cash_node(3);
    let release = |s: &EbReorgHandoffStateV14, day| {
        disburse_eb_reorg_court_cash_v14(&config, s, "release", &at(day))
    };
    let mut bad = after_payments.clone();
    bad.last_at = Some(at(3));
    assert!(release(&bad, 2).is_err());
    bad = after_payments.clone();
    bad.pools[0].realized_at = at(3);
    assert!(release(&bad, 2).is_err());
    // An accepted debtor estate cannot substitute a guarantor ahead of the
    // unpaid creditor. The legacy third-party pool below is pre-acceptance.
    let mut estate = after_payments.clone();
    estate.phase = EbReorgPhaseV14::Accepted;
    estate.accepted_event_id = Some("acceptance".into());
    estate.pools[0].origin_domain = EbReorgDomainV14::DebtorEstate("debtor".into());
    assert!(matches!(
        release(&estate, 3),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    let ranks = vec![
        EbReorgRankV14 {
            rank: 1,
            claim_ids: vec!["claim".into()],
            authority_id: "court".into(),
        },
        EbReorgRankV14 {
            rank: 2,
            claim_ids: vec!["subrogation:r".into()],
            authority_id: "court".into(),
        },
    ];
    estate.pools[0].ranks = ranks.clone();
    let instruction = estate.cash_permissions.get_mut("release").unwrap();
    instruction.ranks = ranks;
    instruction.maximum_fen = 10;
    for cash in [4, 5, 6, 10] {
        estate
            .cash
            .get_mut(&EbReorgAccountV14::Court("pool".into()))
            .unwrap()
            .fen = cash;
        let t = release(&estate, 3).unwrap();
        assert_eq!(
            t.state.recourse[0].estate_recovered_fen,
            ExactRatio::integer(cash.saturating_sub(5))
        );
        assert_eq!(
            t.state.claims[0].remaining_fen,
            ExactRatio::integer(5u128.saturating_sub(cash))
        );
    }
    let advanced = advance_eb_reorg_handoff_v14(
        &config,
        &after_payments,
        &node,
        &[(
            a("sponsor"),
            EbReorgActionV14::RequestCashRelease {
                instruction_id: "release".into(),
            },
        )],
    )
    .unwrap();
    let distributed =
        disburse_eb_reorg_court_cash_v14(&config, &after_payments, "release", &at(3)).unwrap();
    assert_eq!(distributed.total_inflow_fen, advanced.total_inflow_fen);
    assert_eq!(distributed.total_outflow_fen, advanced.total_outflow_fen);
    assert_eq!(
        distributed.residual_claim_sum_fen,
        advanced.residual_claim_sum_fen
    );
    assert_eq!(
        distributed.physical_share_residual,
        advanced.physical_share_residual
    );
    assert_eq!(distributed.debt_residual_fen, advanced.debt_residual_fen);
    assert_eq!(
        distributed.priority_residual_fen,
        advanced.priority_residual_fen
    );
    assert_eq!(
        distributed.residual_claim_sum_fen,
        ExactValueV11::new(1, 2).unwrap()
    );
    assert_eq!(distributed.priority_residual_fen, ExactRatio::integer(5));
    let distributed = distributed.state;
    assert_eq!(
        distributed.recourse[0].estate_recovered_fen,
        ExactRatio::integer(2)
    );
    let sub = distributed
        .claims
        .iter()
        .find(|claim| claim.claim_id == "subrogation:r")
        .unwrap();
    assert_eq!(sub.admitted_fen, ExactRatio::integer(5));
    assert_eq!(sub.remaining_fen, ExactRatio::integer(3));
    assert_eq!(sub.estate_participation_basis_fen, ExactRatio::integer(5));
    assert_eq!(sub.estate_receipts_fen, ExactRatio::integer(2));
    assert_eq!(
        distributed
            .receipts
            .iter()
            .find(|receipt| receipt.claim_id == "subrogation:r")
            .unwrap()
            .paid_fen,
        2
    );
}

#[test]
fn priority_residual_counts_unallocated_claims_once_across_court_pools() {
    let (config, mut state) = empty_handoff();
    let claim = |claim_id: &str, amount: u128| {
        ordinary_claim(claim_id, &format!("{claim_id}-debt"), claim_id, amount)
    };
    state.claims = vec![
        claim("allocated-a", 3),
        claim("allocated-b", 4),
        claim("unallocated", 5),
    ];
    let pool = |pool_id: &str, claim_id: &str| EbReorgCourtPoolV14 {
        pool_id: pool_id.into(),
        cash_account: EbReorgAccountV14::Court(pool_id.into()),
        source_property: vec![],
        origin_domain: EbReorgDomainV14::ThirdParty(pool_id.into()),
        controlling_order_ids: BTreeSet::new(),
        realized_at: at(1),
        already_delivered_before_handoff: true,
        ranks: vec![EbReorgRankV14 {
            rank: 1,
            claim_ids: vec![claim_id.into()],
            authority_id: "court".into(),
        }],
        allocated_cost_claim_ids: BTreeSet::new(),
        residual_domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
    };
    state.pools = vec![pool("pool-a", "allocated-a"), pool("pool-b", "allocated-b")];
    let node = |day| EbReorgNodeV14 {
        at: at(day),
        cash_open: false,
        securities_open: false,
        court_events: vec![],
        fruit_event_ids: vec![],
        stages: vec![],
        successors: vec![],
        equity_value_fen: ExactRatio::integer(0),
        complete_if_performed: false,
    };

    let transition = advance_eb_reorg_handoff_v14(&config, &state, &node(1), &[]).unwrap();
    assert_eq!(transition.priority_residual_fen, ExactRatio::integer(5));

    let mut no_pools = transition.state;
    no_pools.pools.clear();
    let transition = advance_eb_reorg_handoff_v14(&config, &no_pools, &node(2), &[]).unwrap();
    assert_eq!(transition.priority_residual_fen, ExactRatio::integer(0));
}

#[test]
fn game_replays_fruit_once_and_completes_after_multistage_finish() {
    let (mut config, mut state) = empty_handoff();
    state
        .cash
        .insert(EbReorgAccountV14::Actor(a("sponsor")), cash(2));
    state
        .cash
        .insert(EbReorgAccountV14::Estate("debtor".into()), cash(0));
    state.fruits.push(EbReorgFruitV14 {
        fruit_id: "fruit".into(),
        source_property: EbPropertyIntervalV10 {
            lot_id: "lot".into(),
            start: 0,
            end: 1,
        },
        record_at: at(1),
        detached_at: at(1),
        payable_at: at(1),
        origin_domain: EbReorgDomainV14::ThirdParty("payer".into()),
        resolved_domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
        beneficiary: a("trustee"),
        payer: a("sponsor"),
        controlling_order_ids: BTreeSet::new(),
        kind: EbReorgFruitKindV14::Cash {
            gross_fen: ExactRatio::integer(2),
            tax_fen: ExactRatio::integer(0),
        },
        funded_pool_id: None,
        paid: false,
        classification_authority_id: "court".into(),
    });
    state.installments.push(ReorgExecutionInstallmentV12 {
        obligation_id: "obligation".into(),
        version: "plan".into(),
        payer: PropertyDomainV11::DebtorEstate("debtor".into()),
        claim_id: String::new(),
        beneficiary_actor: None,
        cash_fen: 0,
        due_at: at(1),
        cure_through: at(2).date,
        predecessors: vec![],
    });
    // Completion needs a confirmed plan and an explicit performance mandate.
    state.phase = EbReorgPhaseV14::Confirmed;
    state.selected_plan_id = Some("plan".into());
    state.confirmed_plan_id = Some("plan".into());
    config
        .execution_terms
        .base
        .performance_actors
        .insert("obligation".into(), a("trustee"));
    config.reorg_terms.plans.push(ReorgPlanV11 {
        plan_id: "plan".into(),
        debtor_id: "debtor".into(),
        investor: a("sponsor"),
        new_money_fen: 0,
        investor_equity_units: 0,
        retained_equity_units: 0,
        post_plan_equity_value_fen: ExactRatio::integer(0),
        distributions: vec![],
        administrative_cost_fen: 0,
    });
    config.opening = state.clone();
    let node = EbReorgNodeV14 {
        fruit_event_ids: vec!["fruit".into()],
        stages: vec![
            EbReorgStageV14 {
                actor: a("sponsor"),
                actions: vec![("wait".into(), EbReorgActionV14::Wait)],
            },
            EbReorgStageV14 {
                actor: a("trustee"),
                actions: vec![(
                    "perform".into(),
                    EbReorgActionV14::Perform {
                        obligation_id: "obligation".into(),
                    },
                )],
            },
        ],
        complete_if_performed: true,
        ..cash_node(1)
    };
    let solved =
        solve_eb_reorg_handoff_game_v14(&config, &state, std::slice::from_ref(&node)).unwrap();
    assert_eq!(
        solved.values_fen[&a("sponsor")],
        ExactValueV11::from_fen(0).unwrap()
    );
}

#[test]
fn terminal_registered_equity_credits_linked_claim_beneficiary_once() {
    let (mut config, mut state) = empty_handoff();
    config
        .roles
        .insert(EbReorgRoleV14::CompetingFreezeCreditor, a("sponsor"));
    state
        .claims
        .push(ordinary_claim("linked", "debt", "sponsor", 1));
    state.equity_lots.push(ReorgExecutionEquityLotV12 {
        lot_id: "lot".into(),
        owner: a("trustee"),
        units: 3,
        retained: true,
        claim_id: Some("linked".into()),
        satisfaction_credit_fen: 0,
        subscription_required_fen: 0,
        registration_at: at(1),
        locked_through: at(2).date,
        transferable_from: at(1).date,
        registered: true,
    });
    config.opening = state.clone();
    let node = EbReorgNodeV14 {
        at: at(1),
        cash_open: false,
        securities_open: false,
        court_events: vec![],
        fruit_event_ids: vec![],
        stages: vec![],
        successors: vec![],
        equity_value_fen: ExactRatio::new(5, 2).unwrap(),
        complete_if_performed: false,
    };
    let solved =
        solve_eb_reorg_handoff_game_v14(&config, &state, std::slice::from_ref(&node)).unwrap();
    let expected = ExactValueV11::new(15, 2).unwrap();
    assert_eq!(solved.values_fen[&a("sponsor")], expected);
    assert_eq!(
        solved.values_fen[&a("trustee")],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(solved.values_fen.len(), 3);
    let total = solved
        .values_fen
        .values()
        .try_fold(ExactValueV11::from_fen(0).unwrap(), |total, value| {
            total.checked_add(value)
        })
        .unwrap();
    assert_eq!(total, expected);
}

#[test]
fn export_rejects_undisbursed_court_pool_cash() {
    let (mut config, mut state) = empty_handoff();
    state.phase = EbReorgPhaseV14::Confirmed;
    state.confirmed_plan_id = Some("plan".into());
    state
        .cash
        .insert(EbReorgAccountV14::Court("pool".into()), cash(1));
    config.opening = state.clone();
    let err = export_confirmed_eb_reorg_execution_v14(&config, &state).unwrap_err();
    assert!(matches!(err, CbPricingError::UnsupportedClause(_)));
}

#[test]
fn four_role_handoff_wait_game_has_zero_deviation() {
    let (mut config, mut state) = empty_handoff();
    for id in ["sponsor", "trustee", "freeze", "guarantor"] {
        state.cash.insert(
            EbReorgAccountV14::Actor(a(id)),
            cash(if id == "guarantor" { 4 } else { 0 }),
        );
    }
    state
        .cash
        .insert(EbReorgAccountV14::Court("pool".into()), cash(5));
    state
        .cash
        .insert(EbReorgAccountV14::Estate("debtor".into()), cash(0));
    state
        .claims
        .push(ordinary_claim("freeze-claim", "freeze-debt", "freeze", 5));
    state.claims.push(ordinary_claim(
        "guarantee-claim",
        "guarantee-debt",
        "trustee",
        4,
    ));
    state.pools.push(EbReorgCourtPoolV14 {
        pool_id: "pool".into(),
        cash_account: EbReorgAccountV14::Court("pool".into()),
        source_property: vec![],
        origin_domain: EbReorgDomainV14::ThirdParty("court".into()),
        controlling_order_ids: BTreeSet::new(),
        realized_at: at(1),
        already_delivered_before_handoff: true,
        ranks: vec![EbReorgRankV14 {
            rank: 1,
            claim_ids: vec!["freeze-claim".into()],
            authority_id: "court".into(),
        }],
        allocated_cost_claim_ids: BTreeSet::new(),
        residual_domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
    });
    state.cash_permissions.insert(
        "release".into(),
        EbReorgCashInstructionV14 {
            instruction_id: "release".into(),
            pool_id: "pool".into(),
            valid_from: at(1),
            valid_through: at(1),
            ranks: vec![EbReorgRankV14 {
                rank: 1,
                claim_ids: vec!["freeze-claim".into()],
                authority_id: "court".into(),
            }],
            maximum_fen: 5,
            residual_destination: EbReorgAccountV14::Estate("debtor".into()),
            bankruptcy_court_authority: true,
            applicable_exception: None,
            authority_id: "court".into(),
        },
    );
    state.recourse.push(EbReorgRecourseV14 {
        recourse_id: "guarantee".into(),
        root_debt_id: "guarantee-debt".into(),
        creditor_claim_id: "guarantee-claim".into(),
        guarantor: a("guarantor"),
        maximum_fen: ExactRatio::integer(4),
        guaranteed_paid_fen: ExactRatio::integer(0),
        estate_recovered_fen: ExactRatio::integer(0),
        future_claim_admitted: false,
        authority_id: "court".into(),
    });
    config.opening = state.clone();
    let stages = vec![
        EbReorgStageV14 {
            actor: a("sponsor"),
            actions: vec![("wait".into(), EbReorgActionV14::Wait)],
        },
        EbReorgStageV14 {
            actor: a("trustee"),
            actions: vec![("wait".into(), EbReorgActionV14::Wait)],
        },
        EbReorgStageV14 {
            actor: a("freeze"),
            actions: vec![
                ("wait".into(), EbReorgActionV14::Wait),
                (
                    "release".into(),
                    EbReorgActionV14::RequestCashRelease {
                        instruction_id: "release".into(),
                    },
                ),
            ],
        },
        EbReorgStageV14 {
            actor: a("guarantor"),
            actions: vec![
                ("wait".into(), EbReorgActionV14::Wait),
                (
                    "pay".into(),
                    EbReorgActionV14::PayGuarantee {
                        recourse_id: "guarantee".into(),
                        fen: 4,
                    },
                ),
            ],
        },
    ];
    let node = EbReorgNodeV14 {
        stages,
        ..cash_node(1)
    };
    let solved =
        solve_eb_reorg_handoff_game_v14(&config, &state, std::slice::from_ref(&node)).unwrap();
    let cert = verify_eb_reorg_handoff_deviation_v14(
        &config,
        &state,
        std::slice::from_ref(&node),
        &solved.policy,
        &config.limits,
    )
    .unwrap();
    assert_eq!(
        eb_reorg_max_deviation_fen_v14(&cert).unwrap(),
        Some(ExactRatio::integer(0))
    );
    let mut bad = solved.policy.clone();
    for (key, choice) in &mut bad.choices {
        if key.node == 0 && key.stage == 3 {
            *choice = "pay".into();
        }
    }
    let bad_cert = verify_eb_reorg_handoff_deviation_v14(
        &config,
        &state,
        std::slice::from_ref(&node),
        &bad,
        &config.limits,
    )
    .unwrap();
    assert!(
        eb_reorg_max_deviation_fen_v14(&bad_cert)
            .unwrap()
            .is_some_and(|gain| gain.checked_cmp(&ExactRatio::integer(0)).unwrap().is_gt())
    );
}

#[test]
fn v16_partial_senior_distribution_commits_without_authorizing_omitted_rank() {
    let (config, mut state) = empty_handoff();
    for id in ["senior", "junior"] {
        state.claims.push(EbReorgClaimV14 {
            class: if id == "senior" {
                ReorgClassV11::Employee
            } else {
                ReorgClassV11::Ordinary
            },
            ..ordinary_claim(id, id, id, 100)
        });
    }
    for id in ["senior", "junior"] {
        state.cash.insert(EbReorgAccountV14::Actor(a(id)), cash(0));
    }
    let ranks = vec![
        EbReorgRankV14 {
            rank: 1,
            claim_ids: vec!["senior".into()],
            authority_id: "court".into(),
        },
        EbReorgRankV14 {
            rank: 2,
            claim_ids: vec!["junior".into()],
            authority_id: "court".into(),
        },
    ];
    let source = EbReorgAccountV14::Court("pool".into());
    state.cash.insert(source.clone(), cash(50));
    state.pools.push(EbReorgCourtPoolV14 {
        pool_id: "pool".into(),
        cash_account: source,
        source_property: vec![],
        origin_domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
        controlling_order_ids: BTreeSet::new(),
        realized_at: at(1),
        already_delivered_before_handoff: true,
        ranks: ranks.clone(),
        allocated_cost_claim_ids: BTreeSet::new(),
        residual_domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
    });
    state.cash_permissions.insert(
        "release".into(),
        EbReorgCashInstructionV14 {
            instruction_id: "release".into(),
            pool_id: "pool".into(),
            valid_from: at(1),
            valid_through: at(2),
            ranks,
            maximum_fen: 50,
            residual_destination: EbReorgAccountV14::Estate("debtor".into()),
            bankruptcy_court_authority: true,
            applicable_exception: None,
            authority_id: "court".into(),
        },
    );
    let out = disburse_eb_reorg_court_cash_v14(&config, &state, "release", &at(1)).unwrap();
    assert_eq!(out.state.claims[0].remaining_fen, ExactRatio::integer(50));
    assert_eq!(out.state.claims[1].remaining_fen, ExactRatio::integer(100));
    assert_eq!(out.total_outflow_fen, 50);
    let mut trust = state.clone();
    let pool = &mut trust.pools[0];
    let mut sec = security();
    sec.principal_claim_ids = BTreeSet::from(["senior".into(), "junior".into()]);
    sec.claim_caps_fen.clear();
    pool.source_property = sec.property.clone();
    pool.origin_domain = EbReorgDomainV14::IndependentTrust("trust".into());
    pool.residual_domain = pool.origin_domain.clone();
    trust.securities.push(sec);
    trust.cash.insert(pool.cash_account.clone(), cash(220));
    for destination in [
        EbReorgAccountV14::Estate("debtor".into()),
        EbReorgAccountV14::Actor(a("sponsor")),
        EbReorgAccountV14::Trust("other".into()),
        EbReorgAccountV14::Trust("trust".into()),
    ] {
        trust.cash.insert(destination.clone(), cash(0));
        let permission = trust.cash_permissions.get_mut("release").unwrap();
        permission.maximum_fen = 220;
        permission.residual_destination = destination.clone();
        let paid = disburse_eb_reorg_court_cash_v14(&config, &trust, "release", &at(2));
        if destination == EbReorgAccountV14::Trust("trust".into()) {
            assert_eq!(paid.unwrap().state.cash[&destination].fen, 20);
        } else {
            assert!(paid.is_err(), "{destination:?}");
        }
    }
    state
        .cash_permissions
        .get_mut("release")
        .unwrap()
        .ranks
        .remove(0);
    assert!(disburse_eb_reorg_court_cash_v14(&config, &state, "release", &at(1)).is_err());
}

fn funded_plan() -> (EbReorgHandoffConfigV14, EbReorgHandoffStateV14) {
    let (mut cfg, mut s) = empty_handoff();
    let plan = ReorgPlanV11 {
        plan_id: "p".into(),
        debtor_id: "debtor".into(),
        investor: a("guarantor"),
        new_money_fen: 60,
        investor_equity_units: 3,
        retained_equity_units: 0,
        post_plan_equity_value_fen: ExactRatio::integer(30),
        distributions: vec![ReorgDistributionV11 {
            claim_id: "debt".into(),
            cash_fen: 60,
            new_equity_units: 0,
            debt_extinguished_fen: 100,
        }],
        administrative_cost_fen: 0,
    };
    let installment = ReorgExecutionInstallmentV12 {
        obligation_id: "pay".into(),
        version: "p".into(),
        payer: PropertyDomainV11::DebtorEstate("debtor".into()),
        claim_id: "debt".into(),
        beneficiary_actor: None,
        cash_fen: 60,
        due_at: at(3),
        cure_through: at(5).date,
        predecessors: vec![],
    };
    let lot = ReorgExecutionEquityLotV12 {
        lot_id: "paid".into(),
        owner: a("guarantor"),
        units: 3,
        retained: false,
        claim_id: None,
        satisfaction_credit_fen: 0,
        subscription_required_fen: 60,
        registration_at: at(3),
        locked_through: at(4).date,
        transferable_from: at(5).date,
        registered: false,
    };
    cfg.reorg_terms.plans.push(plan);
    cfg.execution_terms.base.base = cfg.reorg_terms.clone();
    cfg.execution_terms
        .base
        .base
        .initial
        .claims
        .push(ReorgClaimV11 {
            claim_id: "debt".into(),
            creditor: a("trustee"),
            debtor_id: "debtor".into(),
            class: ReorgClassV11::Ordinary,
            admitted_fen: 100,
            collateral_asset_ids: vec![],
            prior_recovered_fen: 0,
            deficiency_to_ordinary: false,
            voting_eligible: true,
        });
    cfg.execution_terms.base.confirmed_plan_id = "p".into();
    cfg.execution_terms.base.installments = vec![installment.clone()];
    cfg.execution_terms.base.equity_lots = vec![lot.clone()];
    s.claims
        .push(ordinary_claim("debt", "debt", "trustee", 100));
    for id in ["sponsor", "trustee", "guarantor"] {
        s.cash.insert(EbReorgAccountV14::Actor(a(id)), cash(0));
    }
    s.cash
        .insert(EbReorgAccountV14::Estate("debtor".into()), cash(60));
    s.processed.insert("fund:1:p".into());
    s.phase = EbReorgPhaseV14::Confirmed;
    s.selected_plan_id = Some("p".into());
    s.confirmed_plan_id = Some("p".into());
    s.last_at = Some(at(2));
    s.installments = vec![installment];
    s.equity_lots = vec![lot];
    cfg.opening = s.clone();
    (cfg, s)
}

#[test]
fn export_carries_registered_investment_performance_and_completed_haircut() {
    let (cfg, s) = funded_plan();
    let choices = [
        (
            a("sponsor"),
            EbReorgActionV14::Perform {
                obligation_id: "pay".into(),
            },
        ),
        (
            a("guarantor"),
            EbReorgActionV14::RegisterEquity {
                lot_id: "paid".into(),
            },
        ),
    ];
    let mut n = node(3);
    n.complete_if_performed = true;
    for count in 0..=2 {
        let t = advance_eb_reorg_handoff_v14(&cfg, &s, &n, &choices[..count]).unwrap();
        let out = export_confirmed_eb_reorg_execution_v14(&cfg, &t.state)
            .unwrap()
            .execution;
        let debt = &out.claims[0];
        let paid = if count == 0 { 0 } else { 60 };
        assert_eq!(debt.promised_fen, 60);
        assert_eq!(debt.cash_satisfied_fen, paid);
        assert_eq!(debt.unpaid_promise_fen, 60 - paid);
        assert_eq!(out.equity_value_fen, ExactRatio::integer(30));
        assert_eq!(out.investment_funded_fen[&a("guarantor")], 60);
        if count == 2 {
            assert_eq!(out.phase, ReorgExecutionPhaseV12::Completed);
            assert_eq!(debt.discharged_fen, 40);
            assert_eq!(debt.restorable_fen, 0);
            assert_eq!(debt.conditional_reduction_fen, 0);
        } else {
            assert_eq!(debt.conditional_reduction_fen, 40);
            assert_eq!(debt.restorable_fen, 100 - paid);
        }
    }
    let mut changed = cfg.clone();
    changed.execution_terms.base.base.plans[0].investor = a("other");
    assert!(export_confirmed_eb_reorg_execution_v14(&changed, &s).is_err());
}

#[test]
fn exported_estate_funding_covers_registration_on_a_securities_only_day() {
    let (mut cfg, s) = funded_plan();
    cfg.execution_terms.base.actors.push(a("guarantor"));
    let export = export_confirmed_eb_reorg_execution_v14(&cfg, &s).unwrap();
    let node = ReorgExecutionNodeV12 {
        at: at(3),
        phase: ReorgExecutionPhaseV12::Performing,
        cash_open: false,
        securities_open: true,
        realize_assets: vec![],
        court: None,
        complete_if_performed: false,
        operating_conditions_met: true,
        stages: vec![],
        successors: vec![],
    };
    let register = (
        a("guarantor"),
        ReorgExecutionActionV12::RegisterEquity {
            lot_id: "paid".into(),
        },
    );
    let out = advance_reorg_execution_state_extended_v12(
        &cfg.execution_terms,
        &export,
        &node,
        &[register],
        &ChinaExchangeCalendar::sse_2024().unwrap(),
    )
    .unwrap();
    assert!(out.execution.equity_lots[0].registered);
    assert_eq!(
        out.execution.cash.operating,
        export.execution.cash.operating
    );
    assert_eq!(out.execution.cash.actors, export.execution.cash.actors);
    assert!(out.execution.cash.escrow.is_empty());
}

#[test]
fn export_checks_every_distribution_and_its_execution_schedule() {
    for case in 0..10 {
        let (mut cfg, mut s) = funded_plan();
        let source = &mut cfg.reorg_terms.plans[0];
        let target = &mut cfg.execution_terms.base.base.plans[0];
        match case {
            0 => source.distributions[0].cash_fen -= 1,
            1 => target.distributions[0].cash_fen -= 1,
            2 => source.administrative_cost_fen += 1,
            3 => target.administrative_cost_fen += 1,
            4 => source.distributions[0].new_equity_units += 1,
            5 => target.distributions[0].new_equity_units += 1,
            6 => source.distributions[0].debt_extinguished_fen -= 1,
            7 => target.distributions[0].debt_extinguished_fen -= 1,
            8 => {
                s.installments[0].cash_fen -= 1;
                cfg.execution_terms.base.installments[0].cash_fen -= 1;
            }
            _ => {
                s.equity_lots[0].owner = a("trustee");
                cfg.execution_terms.base.equity_lots[0].owner = a("trustee");
            }
        }
        assert!(
            export_confirmed_eb_reorg_execution_v14(&cfg, &s).is_err(),
            "case {case}"
        );
    }
}

#[test]
fn completion_requires_approved_cash_and_cannot_erase_an_omitted_claim() {
    let (cfg, s) = funded_plan();
    let mut n = node(3);
    n.complete_if_performed = true;
    for case in 0..4 {
        let mut bad = s.clone();
        let mut cfg = cfg.clone();
        bad.equity_lots[0].registered = true;
        match case {
            0 => bad.installments.clear(),
            1 => {
                bad.performed.insert("pay".into());
            }
            2 => {
                bad.installments[0].cash_fen = 59;
            }
            _ => {
                cfg.reorg_terms.plans[0].distributions[0].debt_extinguished_fen = 99;
            }
        }
        let payment = (
            a("sponsor"),
            EbReorgActionV14::Perform {
                obligation_id: "pay".into(),
            },
        );
        let actions = if case < 2 {
            &[][..]
        } else {
            std::slice::from_ref(&payment)
        };
        assert!(
            advance_eb_reorg_handoff_v14(&cfg, &bad, &n, actions).is_err(),
            "case {case}"
        );
    }
    let mut partial = s;
    partial
        .claims
        .push(ordinary_claim("other", "other", "trustee", 10));
    let choices = [
        (
            a("sponsor"),
            EbReorgActionV14::Perform {
                obligation_id: "pay".into(),
            },
        ),
        (
            a("guarantor"),
            EbReorgActionV14::RegisterEquity {
                lot_id: "paid".into(),
            },
        ),
    ];
    n.complete_if_performed = false;
    let pending = advance_eb_reorg_handoff_v14(&cfg, &partial, &n, &choices)
        .unwrap()
        .state;
    assert_eq!(pending.claims[1].remaining_fen, ExactRatio::integer(10));
    let mut finish = node(4);
    finish.complete_if_performed = true;
    assert!(matches!(
        advance_eb_reorg_handoff_v14(&cfg, &pending, &finish, &[]),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}

#[test]
fn estate_installments_and_shares_cannot_bypass_original_creditor_priority() {
    for guaranteed in [20, 100] {
        let (mut cfg, mut s) = funded_plan();
        s.recourse.push(guarantee("debt", 100));
        s.cash
            .insert(EbReorgAccountV14::Actor(a("guarantor")), cash(guaranteed));
        let mut paid = advance_eb_reorg_handoff_v14(
            &cfg,
            &s,
            &node(3),
            &[(
                a("guarantor"),
                EbReorgActionV14::PayGuarantee {
                    recourse_id: "r".into(),
                    fen: guaranteed,
                },
            )],
        )
        .unwrap()
        .state;
        paid.installments[0].claim_id = "subrogation:r".into();
        paid.installments[0].cash_fen = 10;
        cfg.reorg_terms.plans[0]
            .distributions
            .push(ReorgDistributionV11 {
                claim_id: "subrogation:r".into(),
                cash_fen: 10,
                new_equity_units: 1,
                debt_extinguished_fen: guaranteed,
            });
        paid.equity_lots.push(ReorgExecutionEquityLotV12 {
            lot_id: "guarantee".into(),
            claim_id: Some("subrogation:r".into()),
            satisfaction_credit_fen: 10,
            subscription_required_fen: 0,
            units: 1,
            ..paid.equity_lots[0].clone()
        });
        for action in [
            EbReorgActionV14::Perform {
                obligation_id: "pay".into(),
            },
            EbReorgActionV14::RegisterEquity {
                lot_id: "guarantee".into(),
            },
        ] {
            let out =
                advance_eb_reorg_handoff_v14(&cfg, &paid, &node(4), &[(a("sponsor"), action)]);
            if guaranteed == 100 {
                assert_eq!(
                    out.unwrap().state.recourse[0].estate_recovered_fen,
                    ExactRatio::integer(10)
                );
            } else {
                assert!(matches!(out, Err(CbPricingError::UnsupportedClause(_))));
            }
        }
        // An independent trust disbursement stays outside the estate payment gate.
        paid.cash
            .insert(EbReorgAccountV14::Trust("trust".into()), cash(10));
        paid.installments[0].payer = PropertyDomainV11::EbTrust("trust".into());
        let action = EbReorgActionV14::Perform {
            obligation_id: "pay".into(),
        };
        advance_eb_reorg_handoff_v14(&cfg, &paid, &node(4), &[(a("sponsor"), action)]).unwrap();
    }
}

#[test]
fn handoff_requires_bound_cash_legs_and_distinct_registration_contributions() {
    let (cfg, s) = funded_plan();
    let payment = (
        a("sponsor"),
        EbReorgActionV14::Perform {
            obligation_id: "pay".into(),
        },
    );
    let mut bad = s.clone();
    bad.installments[0].claim_id.clear();
    assert!(
        advance_eb_reorg_handoff_v14(&cfg, &bad, &node(3), std::slice::from_ref(&payment)).is_err()
    );
    bad = s.clone();
    bad.installments[0].beneficiary_actor = Some(a("sponsor"));
    assert!(advance_eb_reorg_handoff_v14(&cfg, &bad, &node(3), &[payment]).is_err());
    let issue = |id: &str| {
        (
            a("guarantor"),
            EbReorgActionV14::RegisterEquity { lot_id: id.into() },
        )
    };
    let mut split = s.clone();
    split.equity_lots[0].units = 1;
    split.equity_lots[0].subscription_required_fen = 20;
    let mut other = split.equity_lots[0].clone();
    other.units = 2;
    other.lot_id = "other".into();
    split.equity_lots.push(other);
    for cost in [40, 41] {
        split.equity_lots[1].subscription_required_fen = cost;
        let out =
            advance_eb_reorg_handoff_v14(&cfg, &split, &node(3), &[issue("paid"), issue("other")]);
        assert_eq!(out.is_ok(), cost == 40);
    }
}
#[test]
fn partial_execution_cannot_redirect_approved_cash_or_exceed_the_cap_table() {
    let (cfg, s) = funded_plan();
    for case in 0..10 {
        let mut bad = s.clone();
        let mut n = node(3);
        let mut action = EbReorgActionV14::Perform {
            obligation_id: "pay".into(),
        };
        match case {
            0 => {
                bad.installments[0].claim_id.clear();
                bad.installments[0].beneficiary_actor = Some(a("guarantor"));
            }
            1 => {
                bad.claims
                    .push(ordinary_claim("other", "other", "guarantor", 100));
                bad.installments[0].claim_id = "other".into();
            }
            2 => {
                bad.installments[0].cash_fen += 1;
                bad.cash
                    .insert(EbReorgAccountV14::Estate("debtor".into()), cash(61));
            }
            3 => {
                bad.installments[0].payer = PropertyDomainV11::DebtorEstate("other".into());
                bad.cash
                    .insert(EbReorgAccountV14::Estate("other".into()), cash(60));
            }
            4 => bad.processed.clear(),
            _ => {
                let lot = &mut bad.equity_lots[0];
                if case < 8 {
                    action = EbReorgActionV14::RegisterEquity {
                        lot_id: lot.lot_id.clone(),
                    };
                } else {
                    n.complete_if_performed = true;
                    lot.registered = true;
                }
                match case {
                    5 | 8 => {
                        lot.owner = a("sponsor");
                        lot.subscription_required_fen = 0;
                    }
                    6 => lot.units += 1,
                    7 => {
                        lot.claim_id = Some("debt".into());
                        lot.owner = a("trustee");
                        lot.subscription_required_fen = 0;
                        lot.satisfaction_credit_fen = 100;
                    }
                    _ => lot.subscription_required_fen += 1,
                }
            }
        }
        assert!(
            advance_eb_reorg_handoff_v14(&cfg, &bad, &n, &[(a("sponsor"), action)]).is_err(),
            "case {case}"
        );
    }
}
#[test]
fn proposals_freeze_one_ballot_register_and_rejection_alone_is_not_bankruptcy() {
    let (cfg, mut s) = funded_plan();
    let proposal = (
        a("sponsor"),
        EbReorgActionV14::ProposePlan {
            plan_id: "p".into(),
        },
    );
    let n = node(3);
    for phase in [
        EbReorgPhaseV14::Confirmed,
        EbReorgPhaseV14::Completed,
        EbReorgPhaseV14::FailedByCourt,
    ] {
        s.phase = phase;
        assert!(
            advance_eb_reorg_handoff_v14(&cfg, &s, &n, std::slice::from_ref(&proposal)).is_err()
        );
    }
    s.phase = EbReorgPhaseV14::Confirmed;
    let mut reject = n.clone();
    reject
        .court_events
        .push(EbReorgCourtEventV14::ExecutionAssessment(
            ReorgExecutionCourtEventV12::RejectModification {
                version: "p".into(),
                at: n.at.clone(),
                authority_id: "court".into(),
            },
        ));
    let t = advance_eb_reorg_handoff_v14(&cfg, &s, &reject, &[]).unwrap();
    assert_eq!(t.state.phase, EbReorgPhaseV14::Confirmed);
    let mut fail = node(4);
    fail.court_events
        .push(EbReorgCourtEventV14::ExecutionAssessment(
            ReorgExecutionCourtEventV12::TerminateExecutionAndDeclareBankruptcy {
                version: "p".into(),
                at: fail.at.clone(),
                authority_id: "court".into(),
            },
        ));
    let t = advance_eb_reorg_handoff_v14(&cfg, &t.state, &fail, &[]).unwrap();
    assert_eq!(t.state.phase, EbReorgPhaseV14::FailedByCourt);
    s.phase = EbReorgPhaseV14::Accepted;
    s.confirmed_plan_id = None;
    s.selected_plan_id = None;
    let t = advance_eb_reorg_handoff_v14(&cfg, &s, &n, std::slice::from_ref(&proposal)).unwrap();
    assert_eq!(
        t.state.voting_claims.values().next(),
        Some(&ExactRatio::integer(100))
    );
    assert!(advance_eb_reorg_handoff_v14(&cfg, &t.state, &n, &[proposal]).is_err());
}
#[test]
fn acceptance_reclassifies_without_accelerating_registered_title() {
    let (mut cfg, mut s) = empty_handoff();
    let property = EbPropertyIntervalV10 {
        lot_id: "lot".into(),
        start: 0,
        end: 10,
    };
    s.property.push(EbReorgPropertyV14 {
        property: property.clone(),
        domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
        registered_holder: a("sponsor"),
        residual_beneficiary: a("sponsor"),
        registered_at: at(1),
        transferable_from: at(4),
        security_ids: BTreeSet::new(),
        parent_fruit_event: None,
    });
    s.cash
        .insert(EbReorgAccountV14::Actor(a("trustee")), cash(80));
    s.cash
        .insert(EbReorgAccountV14::Estate("debtor".into()), cash(0));
    let mut n = node(2);
    let e = EbReorgAcceptanceV14 {
        event_id: "court".into(),
        debtor_id: "debtor".into(),
        at: n.at.clone(),
        administrator: a("sponsor"),
        estate_property: vec![property.clone()],
        preserved_trust_property: vec![],
        disputed_property: vec![],
        estate_pool_ids: BTreeSet::new(),
        trust_pool_ids: BTreeSet::new(),
        disputed_pool_ids: BTreeSet::new(),
        authority_id: "court".into(),
    };
    n.court_events.push(EbReorgCourtEventV14::Accept(e));
    let accepted = advance_eb_reorg_handoff_v14(&cfg, &s, &n, &[])
        .unwrap()
        .state;

    assert_eq!(accepted.property[0].registered_at, at(1));
    assert_eq!(accepted.property[0].transferable_from, at(4));
    let action = (
        a("sponsor"),
        EbReorgActionV14::RequestDisposal {
            trade_id: "sale".into(),
        },
    );
    for day in [3, 4] {
        cfg.authorized_disposals.insert(
            "sale".into(),
            EbTrustTradeV13 {
                trade_id: "sale".into(),
                buyer: a("trustee"),
                property: vec![property.clone()],
                total_fen: 80,
                at: at(day),
            },
        );
        for state in [&s, &accepted] {
            let out = advance_eb_reorg_handoff_v14(
                &cfg,
                state,
                &node(day),
                std::slice::from_ref(&action),
            );
            assert_eq!(out.is_ok(), day == 4);
        }
    }
}

fn security() -> EbReorgSecurityV14 {
    EbReorgSecurityV14 {
        security_id: "pledge".into(),
        provider: a("sponsor"),
        trust_id: Some("trust".into()),
        property: vec![EbPropertyIntervalV10 {
            lot_id: "p".into(),
            start: 0,
            end: 10,
        }],
        principal_claim_ids: BTreeSet::from(["debt".into()]),
        claim_caps_fen: BTreeMap::from([("debt".into(), ExactRatio::integer(30))]),
        redemption_value_fen: ExactRatio::integer(30),
        redemption_value_at: at(2),
        ranks: vec![],
        perfected_at: at(2),
        survives_acceptance: true,
        survives_plan_failure: true,
        release_authority_id: None,
        accepted_substitute_ids: BTreeSet::new(),
        exception: None,
    }
}
#[test]
fn redemption_respects_security_cap_and_prior_receipts() {
    let (cfg, mut s) = empty_handoff();
    s.cash
        .insert(EbReorgAccountV14::Actor(a("sponsor")), cash(100));
    s.cash
        .insert(EbReorgAccountV14::Actor(a("trustee")), cash(0));
    s.claims
        .push(ordinary_claim("debt", "debt", "trustee", 100));
    s.securities.push(security());

    let redeem = |state: &EbReorgHandoffStateV14, fen| {
        advance_eb_reorg_handoff_v14(
            &cfg,
            state,
            &node(3),
            &[(
                a("sponsor"),
                EbReorgActionV14::RedeemPledge {
                    security_id: "pledge".into(),
                    cash_fen: fen,
                },
            )],
        )
    };
    for q in [29, 30, 31] {
        assert_eq!(redeem(&s, q).is_ok(), q == 30);
    }
    s.securities[0].redemption_value_fen = ExactRatio::integer(20);
    s.pools.push(EbReorgCourtPoolV14 {
        pool_id: "prior".into(),
        cash_account: EbReorgAccountV14::Court("prior".into()),
        source_property: vec![],
        origin_domain: EbReorgDomainV14::ThirdParty("court".into()),
        controlling_order_ids: BTreeSet::new(),
        realized_at: at(2),
        already_delivered_before_handoff: true,
        ranks: vec![],
        allocated_cost_claim_ids: BTreeSet::new(),
        residual_domain: EbReorgDomainV14::DebtorEstate("debtor".into()),
    });
    s.receipts.push(EbReorgReceiptV14 {
        receipt_id: "old".into(),
        pool_id: "prior".into(),
        security_id: Some("pledge".into()),
        claim_id: "debt".into(),
        recipient: a("trustee"),
        paid_at: at(2),
        paid_fen: 10,
        residual_claim_delta_fen: ExactValueV11::from_fen(0).unwrap(),
        collateral_receipt: true,
    });
    s.claims[0].cash_satisfied_fen = ExactRatio::integer(10);
    s.claims[0].security_receipts_fen = ExactRatio::integer(10);
    s.claims[0].remaining_fen = ExactRatio::integer(90);
    s.claims[0].estate_participation_basis_fen = ExactRatio::integer(90);
    assert!(redeem(&s, 21).is_err());
    let t = redeem(&s, 20).unwrap();
    assert_eq!(
        t.state.claims[0].security_receipts_fen,
        ExactRatio::integer(30)
    );
    assert_eq!(t.state.claims[0].remaining_fen, ExactRatio::integer(70));
    assert_eq!(t.physical_share_residual, 0);
}

#[test]
fn an_order_level_stay_needs_full_scope_for_release() {
    let (cfg, mut s) = empty_handoff();
    s.claims
        .push(ordinary_claim("debt", "debt", "trustee", 100));
    s.securities.push(security());
    s.registry.orders.push(EbJudicialOrderV10 {
        order_id: "court".into(),
        claim_id: "debt".into(),
        registered_at: at(1),
        scope: s.securities[0].property.clone(),
        requested_shares: 10,
        initial_status: EbOrderStatusV10::EffectiveFreeze,
        expiry: EbFreezeExpiryV10::Never,
        freezes_fruits: true,
    });
    s.stayed_orders.insert("court".into());
    for end in [5, 10] {
        let mut n = node(3);
        n.court_events.push(EbReorgCourtEventV14::ReleaseTrust {
            security_id: "pledge".into(),
            scope: vec![EbPropertyIntervalV10 {
                lot_id: "p".into(),
                start: 0,
                end,
            }],
            authority_id: "court".into(),
        });

        let out = advance_eb_reorg_handoff_v14(&cfg, &s, &n, &[]);
        if end == 5 {
            assert!(matches!(out, Err(CbPricingError::UnsupportedClause(_))));
        } else {
            assert!(out.unwrap().state.stayed_orders.is_empty());
        }
    }
}
#[test]
fn overlapping_court_orders_require_explicit_fruit_pool_and_ignore_input_order() {
    let (cfg, mut s) = empty_handoff();
    let origin = EbReorgDomainV14::DebtorEstate("debtor".into());
    s.cash
        .insert(EbReorgAccountV14::Actor(a("sponsor")), cash(20));
    s.cash
        .insert(EbReorgAccountV14::Estate("debtor".into()), cash(0));
    for id in ["A", "B"] {
        s.pools.push(EbReorgCourtPoolV14 {
            pool_id: id.into(),
            cash_account: EbReorgAccountV14::Court(id.into()),
            source_property: vec![],
            origin_domain: origin.clone(),
            controlling_order_ids: BTreeSet::from(["order".into()]),
            realized_at: at(2),
            already_delivered_before_handoff: true,
            ranks: vec![],
            allocated_cost_claim_ids: BTreeSet::new(),
            residual_domain: origin.clone(),
        });
        s.cash.insert(EbReorgAccountV14::Court(id.into()), cash(0));
    }
    s.fruits.push(EbReorgFruitV14 {
        fruit_id: "coupon".into(),
        source_property: EbPropertyIntervalV10 {
            lot_id: "p".into(),
            start: 0,
            end: 10,
        },
        record_at: at(1),
        detached_at: at(1),
        payable_at: at(3),
        origin_domain: origin.clone(),
        resolved_domain: origin.clone(),
        beneficiary: a("trustee"),
        payer: a("sponsor"),
        controlling_order_ids: BTreeSet::from(["order".into()]),
        kind: EbReorgFruitKindV14::Cash {
            gross_fen: ExactRatio::integer(10),
            tax_fen: ExactRatio::integer(0),
        },
        funded_pool_id: Some("B".into()),
        paid: false,
        classification_authority_id: "court".into(),
    });
    let mut n = node(3);
    n.fruit_event_ids = vec!["coupon".into()];
    for reverse in [false, true] {
        if reverse {
            s.pools.reverse();
        }

        let t = advance_eb_reorg_handoff_v14(&cfg, &s, &n, &[]).unwrap();
        assert_eq!(t.state.cash[&EbReorgAccountV14::Court("B".into())].fen, 10);
        assert_eq!(t.state.cash[&EbReorgAccountV14::Court("A".into())].fen, 0);
    }
    s.fruits[0].funded_pool_id = None;
    assert!(matches!(
        advance_eb_reorg_handoff_v14(&cfg, &s, &n, &[]),
        Err(CbPricingError::UnsupportedClause(_))
    ));
}
