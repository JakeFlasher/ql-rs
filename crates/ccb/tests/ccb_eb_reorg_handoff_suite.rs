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
        last_at: None,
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
fn detached_cash_fruit_is_classified_and_paid_once() {
    let (mut config, mut state) = empty_handoff();
    for id in ["sponsor", "trustee", "freeze", "guarantor", "payer"] {
        state.cash.insert(
            EbReorgAccountV14::Actor(a(id)),
            EbReorgCashBalanceV14 {
                fen: 100,
                residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
            },
        );
    }
    state.cash.insert(
        EbReorgAccountV14::Estate("debtor".into()),
        EbReorgCashBalanceV14 {
            fen: 0,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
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
        at: at(1),
        cash_open: true,
        securities_open: false,
        court_events: vec![],
        fruit_event_ids: vec!["f".into()],
        stages: vec![],
        successors: vec![],
        equity_value_fen: ExactRatio::integer(1),
        complete_if_performed: false,
    };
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
    let claim = EbReorgClaimV14 {
        claim_id: "claim".into(),
        root_debt_id: "debt".into(),
        creditor: a("trustee"),
        debtor_id: "debtor".into(),
        class: ReorgClassV11::Ordinary,
        admitted_fen: ExactRatio::integer(10),
        cash_satisfied_fen: ExactRatio::integer(0),
        noncash_satisfied_fen: ExactRatio::integer(0),
        discharged_fen: ExactRatio::integer(0),
        remaining_fen: ExactRatio::integer(10),
        estate_participation_basis_fen: ExactRatio::integer(10),
        estate_receipts_fen: ExactRatio::integer(0),
        security_receipts_fen: ExactRatio::integer(0),
        voting_eligible: true,
        deficiency_to_ordinary: false,
    };
    state.claims.push(claim);
    state.cash.insert(
        EbReorgAccountV14::Actor(a("guarantor")),
        EbReorgCashBalanceV14 {
            fen: 10,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
    state.cash.insert(
        EbReorgAccountV14::Actor(a("trustee")),
        EbReorgCashBalanceV14 {
            fen: 0,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
    state.recourse.push(EbReorgRecourseV14 {
        recourse_id: "r".into(),
        root_debt_id: "debt".into(),
        creditor_claim_id: "claim".into(),
        guarantor: a("guarantor"),
        maximum_fen: ExactRatio::integer(10),
        guaranteed_paid_fen: ExactRatio::integer(0),
        estate_recovered_fen: ExactRatio::integer(0),
        future_claim_admitted: false,
        authority_id: "court".into(),
    });
    config.opening = state.clone();
    let node = EbReorgNodeV14 {
        at: at(1),
        cash_open: true,
        securities_open: false,
        court_events: vec![],
        fruit_event_ids: vec![],
        stages: vec![],
        successors: vec![],
        equity_value_fen: ExactRatio::integer(1),
        complete_if_performed: false,
    };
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
        EbReorgClaimV14 {
            claim_id: "claim".into(),
            root_debt_id: "debt".into(),
            creditor: a("trustee"),
            debtor_id: "debtor".into(),
            class: ReorgClassV11::Ordinary,
            admitted_fen: ExactRatio::integer(10),
            cash_satisfied_fen: ExactRatio::integer(0),
            noncash_satisfied_fen: ExactRatio::integer(0),
            discharged_fen: ExactRatio::integer(0),
            remaining_fen: ExactRatio::integer(10),
            estate_participation_basis_fen: ExactRatio::integer(10),
            estate_receipts_fen: ExactRatio::integer(0),
            security_receipts_fen: ExactRatio::integer(0),
            voting_eligible: true,
            deficiency_to_ordinary: false,
        },
        EbReorgClaimV14 {
            claim_id: "other".into(),
            root_debt_id: "other-debt".into(),
            creditor: a("freeze"),
            debtor_id: "debtor".into(),
            class: ReorgClassV11::Ordinary,
            admitted_fen: ExactRatio::integer(3),
            cash_satisfied_fen: ExactRatio::integer(0),
            noncash_satisfied_fen: ExactRatio::integer(0),
            discharged_fen: ExactRatio::integer(0),
            remaining_fen: ExactRatio::integer(3),
            estate_participation_basis_fen: ExactRatio::integer(3),
            estate_receipts_fen: ExactRatio::integer(0),
            security_receipts_fen: ExactRatio::integer(0),
            voting_eligible: true,
            deficiency_to_ordinary: false,
        },
    ]);
    for id in ["guarantor", "trustee", "freeze"] {
        state.cash.insert(
            EbReorgAccountV14::Actor(a(id)),
            EbReorgCashBalanceV14 {
                fen: if id == "guarantor" { 5 } else { 0 },
                residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
            },
        );
    }
    state.recourse.push(EbReorgRecourseV14 {
        recourse_id: "r".into(),
        root_debt_id: "debt".into(),
        creditor_claim_id: "claim".into(),
        guarantor: a("guarantor"),
        maximum_fen: ExactRatio::integer(10),
        guaranteed_paid_fen: ExactRatio::integer(0),
        estate_recovered_fen: ExactRatio::integer(0),
        future_claim_admitted: false,
        authority_id: "court".into(),
    });
    config.opening = state.clone();
    let node = |day| EbReorgNodeV14 {
        at: at(day),
        cash_open: true,
        securities_open: false,
        court_events: vec![],
        fruit_event_ids: vec![],
        stages: vec![],
        successors: vec![],
        equity_value_fen: ExactRatio::integer(1),
        complete_if_performed: false,
    };
    let first = advance_eb_reorg_handoff_v14(
        &config,
        &state,
        &node(1),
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
        &node(2),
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
    after_payments.cash.insert(
        EbReorgAccountV14::Court("pool".into()),
        EbReorgCashBalanceV14 {
            fen: 4,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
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
    let node = EbReorgNodeV14 {
        at: at(3),
        cash_open: true,
        securities_open: false,
        court_events: vec![],
        fruit_event_ids: vec![],
        stages: vec![],
        successors: vec![],
        equity_value_fen: ExactRatio::integer(1),
        complete_if_performed: false,
    };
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
    let claim = |claim_id: &str, amount: u128| EbReorgClaimV14 {
        claim_id: claim_id.into(),
        root_debt_id: format!("{claim_id}-debt"),
        creditor: a(claim_id),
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
    state.cash.insert(
        EbReorgAccountV14::Actor(a("sponsor")),
        EbReorgCashBalanceV14 {
            fen: 2,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
    state.cash.insert(
        EbReorgAccountV14::Estate("debtor".into()),
        EbReorgCashBalanceV14 {
            fen: 0,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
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
        at: at(1),
        cash_open: true,
        securities_open: false,
        court_events: vec![],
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
        successors: vec![],
        equity_value_fen: ExactRatio::integer(1),
        complete_if_performed: true,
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
    state.claims.push(EbReorgClaimV14 {
        claim_id: "linked".into(),
        root_debt_id: "debt".into(),
        creditor: a("sponsor"),
        debtor_id: "debtor".into(),
        class: ReorgClassV11::Ordinary,
        admitted_fen: ExactRatio::integer(1),
        cash_satisfied_fen: ExactRatio::integer(0),
        noncash_satisfied_fen: ExactRatio::integer(0),
        discharged_fen: ExactRatio::integer(0),
        remaining_fen: ExactRatio::integer(1),
        estate_participation_basis_fen: ExactRatio::integer(1),
        estate_receipts_fen: ExactRatio::integer(0),
        security_receipts_fen: ExactRatio::integer(0),
        voting_eligible: true,
        deficiency_to_ordinary: false,
    });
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
    state.cash.insert(
        EbReorgAccountV14::Court("pool".into()),
        EbReorgCashBalanceV14 {
            fen: 1,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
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
            EbReorgCashBalanceV14 {
                fen: if id == "guarantor" { 4 } else { 0 },
                residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
            },
        );
    }
    state.cash.insert(
        EbReorgAccountV14::Court("pool".into()),
        EbReorgCashBalanceV14 {
            fen: 5,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
    state.cash.insert(
        EbReorgAccountV14::Estate("debtor".into()),
        EbReorgCashBalanceV14 {
            fen: 0,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
    state.claims.push(EbReorgClaimV14 {
        claim_id: "freeze-claim".into(),
        root_debt_id: "freeze-debt".into(),
        creditor: a("freeze"),
        debtor_id: "debtor".into(),
        class: ReorgClassV11::Ordinary,
        admitted_fen: ExactRatio::integer(5),
        cash_satisfied_fen: ExactRatio::integer(0),
        noncash_satisfied_fen: ExactRatio::integer(0),
        discharged_fen: ExactRatio::integer(0),
        remaining_fen: ExactRatio::integer(5),
        estate_participation_basis_fen: ExactRatio::integer(5),
        estate_receipts_fen: ExactRatio::integer(0),
        security_receipts_fen: ExactRatio::integer(0),
        voting_eligible: true,
        deficiency_to_ordinary: false,
    });
    state.claims.push(EbReorgClaimV14 {
        claim_id: "guarantee-claim".into(),
        root_debt_id: "guarantee-debt".into(),
        creditor: a("trustee"),
        debtor_id: "debtor".into(),
        class: ReorgClassV11::Ordinary,
        admitted_fen: ExactRatio::integer(4),
        cash_satisfied_fen: ExactRatio::integer(0),
        noncash_satisfied_fen: ExactRatio::integer(0),
        discharged_fen: ExactRatio::integer(0),
        remaining_fen: ExactRatio::integer(4),
        estate_participation_basis_fen: ExactRatio::integer(4),
        estate_receipts_fen: ExactRatio::integer(0),
        security_receipts_fen: ExactRatio::integer(0),
        voting_eligible: true,
        deficiency_to_ordinary: false,
    });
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
        at: at(1),
        cash_open: true,
        securities_open: false,
        court_events: vec![],
        fruit_event_ids: vec![],
        stages,
        successors: vec![],
        equity_value_fen: ExactRatio::integer(1),
        complete_if_performed: false,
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
            claim_id: id.into(),
            root_debt_id: id.into(),
            creditor: a(id),
            debtor_id: "debtor".into(),
            class: if id == "senior" {
                ReorgClassV11::Employee
            } else {
                ReorgClassV11::Ordinary
            },
            admitted_fen: ExactRatio::integer(100),
            cash_satisfied_fen: ExactRatio::integer(0),
            noncash_satisfied_fen: ExactRatio::integer(0),
            discharged_fen: ExactRatio::integer(0),
            remaining_fen: ExactRatio::integer(100),
            estate_participation_basis_fen: ExactRatio::integer(100),
            estate_receipts_fen: ExactRatio::integer(0),
            security_receipts_fen: ExactRatio::integer(0),
            voting_eligible: true,
            deficiency_to_ordinary: false,
        });
    }
    for id in ["senior", "junior"] {
        state.cash.insert(
            EbReorgAccountV14::Actor(a(id)),
            EbReorgCashBalanceV14 {
                fen: 0,
                residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
            },
        );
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
    state.cash.insert(
        source.clone(),
        EbReorgCashBalanceV14 {
            fen: 50,
            residual_claim_fen: ExactValueV11::from_fen(0).unwrap(),
        },
    );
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
    state
        .cash_permissions
        .get_mut("release")
        .unwrap()
        .ranks
        .remove(0);
    assert!(disburse_eb_reorg_court_cash_v14(&config, &state, "release", &at(1)).is_err());
}
