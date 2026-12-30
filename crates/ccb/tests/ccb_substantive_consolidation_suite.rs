mod common;

use ccb::{
    ActorIdV11, CertificateScopeV11, ChinaExchangeCalendar, EbPropertyIntervalV10, ExactEdgeV11,
    ExactRatio, ExactValueV11, ExactVerifyConfigV11, InstitutionalInstant, W15K3bActionV15,
    W15K3bClaimV15, W15K3bConfigV15, W15K3bConsolidationFactorsV15, W15K3bConsolidationOrderV15,
    W15K3bDomainV15, W15K3bNodeKindV15, W15K3bNodeV15, W15K3bPriorityV15, W15K3bStageV15,
    W15K3bStateV15, W15K3bTrustLotV15, advance_w15_k3b, allocate_w15_rank_v15,
    audit_w15_conservation, solve_w15_k3b_game_v15,
};
use std::collections::{BTreeMap, BTreeSet};

fn actor(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}

fn instant(day: u8) -> InstitutionalInstant {
    InstitutionalInstant {
        date: ccb::Date::from_ymd(2024, 1, day).unwrap(),
        phase: 0,
        sequence: 0,
    }
}

fn config(
    initial: W15K3bStateV15,
    nodes: Vec<W15K3bNodeV15>,
    evidence: BTreeSet<String>,
    orders: BTreeMap<String, W15K3bConsolidationOrderV15>,
) -> W15K3bConfigV15 {
    W15K3bConfigV15 {
        calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
        parent_id: "parent".into(),
        subsidiary_id: "subsidiary".into(),
        court: actor("court"),
        administrator: actor("administrator"),
        trustee: actor("trustee"),
        acceptance_at: instant(2),
        administrator_election_deadline: instant(3),
        trust_return_at: instant(4),
        fruit_record_at: instant(5),
        fruit_pay_at: instant(6),
        plan_vote_at: instant(7),
        plan_confirmation_at: instant(8),
        first_due_at: instant(9),
        cure_through_at: instant(10),
        liquidation_at: instant(11),
        consolidation_evidence: evidence,
        consolidation_orders: orders,
        trust_registry_bindings: BTreeMap::new(),
        initial,
        nodes,
        limits: ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: 100,
            max_action_evaluations: 100,
            max_depth: 16,
        },
        max_actions_per_stage: 8,
    }
}

fn stage(actor_id: &str, id: &str, action: W15K3bActionV15) -> W15K3bStageV15 {
    W15K3bStageV15 {
        actor: actor(actor_id),
        actions: vec![(id.into(), action)],
    }
}

fn node(
    day: u8,
    kind: W15K3bNodeKindV15,
    stages: Vec<W15K3bStageV15>,
    mark: u128,
) -> W15K3bNodeV15 {
    W15K3bNodeV15 {
        at: instant(day),
        kind,
        stages,
        successors: vec![],
        equity_mark_fen: ExactRatio::integer(mark),
    }
}

#[test]
fn w15_largest_remainder_is_fractional_then_stable_id() {
    let demands = BTreeMap::from([
        ("A".to_string(), ExactRatio::integer(1)),
        ("B".to_string(), ExactRatio::integer(99)),
    ]);
    let (paid, residual) = allocate_w15_rank_v15(1, &demands).unwrap();
    assert_eq!(paid["A"], 0);
    assert_eq!(paid["B"], 1);
    assert_eq!(residual["A"], ExactValueV11::new(1, 100).unwrap());

    let equal = BTreeMap::from([
        ("A".to_string(), ExactRatio::integer(1)),
        ("B".to_string(), ExactRatio::integer(1)),
    ]);
    let (paid, _) = allocate_w15_rank_v15(1, &equal).unwrap();
    assert_eq!(paid["A"], 1);
    assert_eq!(paid["B"], 0);
}

#[test]
fn w15_typed_domains_and_consolidation_factors_are_ordered() {
    let parent = W15K3bDomainV15::ParentEstate("parent".into());
    let subsidiary = W15K3bDomainV15::SubsidiaryEstate("subsidiary".into());
    assert!(parent < subsidiary);
    assert!(
        W15K3bConsolidationFactorsV15 {
            durable_commingling: true,
            abuse_or_evasion: true,
            unfair_or_impossible_separate_case: true,
            materially_better_collective_recovery: true,
        }
        .sufficient()
    );
}

#[test]
fn w15_consolidation_requires_typed_order_factors() {
    let evidence_id = "commingling_abuse_unfair_recovery".to_string();
    let root_action = W15K3bActionV15::ChooseConsolidate {
        evidence_id: evidence_id.clone(),
    };
    let root = node(
        2,
        W15K3bNodeKindV15::Acceptance,
        vec![stage("court", "consolidate", root_action.clone())],
        0,
    );
    let base_order = |factors: W15K3bConsolidationFactorsV15| -> W15K3bConsolidationOrderV15 {
        W15K3bConsolidationOrderV15 {
            order_id: "order-1".into(),
            court: actor("court"),
            issued_at: instant(2),
            parent_id: "parent".into(),
            subsidiary_id: "subsidiary".into(),
            evidence_id: evidence_id.clone(),
            factors,
            effective: true,
        }
    };
    let incomplete_factors = [
        W15K3bConsolidationFactorsV15 {
            durable_commingling: false,
            abuse_or_evasion: true,
            unfair_or_impossible_separate_case: true,
            materially_better_collective_recovery: true,
        },
        W15K3bConsolidationFactorsV15 {
            durable_commingling: true,
            abuse_or_evasion: false,
            unfair_or_impossible_separate_case: true,
            materially_better_collective_recovery: true,
        },
        W15K3bConsolidationFactorsV15 {
            durable_commingling: true,
            abuse_or_evasion: true,
            unfair_or_impossible_separate_case: false,
            materially_better_collective_recovery: true,
        },
        W15K3bConsolidationFactorsV15 {
            durable_commingling: true,
            abuse_or_evasion: true,
            unfair_or_impossible_separate_case: true,
            materially_better_collective_recovery: false,
        },
    ];
    let choices = BTreeMap::from([(actor("court"), root_action.clone())]);
    for factors in incomplete_factors {
        let cfg = config(
            W15K3bStateV15::default(),
            vec![root.clone()],
            BTreeSet::from([evidence_id.clone()]),
            BTreeMap::from([(String::from("order-1"), base_order(factors))]),
        );
        assert!(advance_w15_k3b(&cfg, &cfg.initial, &root, &choices).is_err());
    }

    let complete = base_order(W15K3bConsolidationFactorsV15 {
        durable_commingling: true,
        abuse_or_evasion: true,
        unfair_or_impossible_separate_case: true,
        materially_better_collective_recovery: true,
    });
    let cfg = config(
        W15K3bStateV15::default(),
        vec![root.clone()],
        BTreeSet::from([evidence_id]),
        BTreeMap::from([(String::from("order-1"), complete)]),
    );
    let out = advance_w15_k3b(&cfg, &cfg.initial, &root, &choices).unwrap();
    assert_eq!(
        out.regime,
        Some(ccb::W15K3bRegimeV15::SubstantiveConsolidation)
    );
    assert_eq!(
        out.active_consolidation_order_id.as_deref(),
        Some("order-1")
    );
}

#[test]
fn w15_step_is_composable_and_solver_has_nonempty_actor_union() {
    let root_at = instant(2);
    let terminal_at = instant(3);
    let root = W15K3bNodeV15 {
        at: root_at.clone(),
        kind: W15K3bNodeKindV15::Acceptance,
        stages: vec![W15K3bStageV15 {
            actor: actor("court"),
            actions: vec![("separate".into(), W15K3bActionV15::ChooseSeparate)],
        }],
        successors: vec![ExactEdgeV11 {
            child: 1,
            probability: ExactRatio::integer(1),
            discount: ExactRatio::integer(1),
        }],
        equity_mark_fen: ExactRatio::integer(0),
    };
    let terminal = W15K3bNodeV15 {
        at: terminal_at,
        kind: W15K3bNodeKindV15::Terminal,
        stages: vec![W15K3bStageV15 {
            actor: actor("administrator"),
            actions: vec![("finish".into(), W15K3bActionV15::Finish)],
        }],
        successors: vec![],
        equity_mark_fen: ExactRatio::integer(0),
    };
    let cfg = W15K3bConfigV15 {
        calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
        parent_id: "parent".into(),
        subsidiary_id: "subsidiary".into(),
        court: actor("court"),
        administrator: actor("administrator"),
        trustee: actor("trustee"),
        acceptance_at: root_at,
        administrator_election_deadline: instant(3),
        trust_return_at: instant(4),
        fruit_record_at: instant(5),
        fruit_pay_at: instant(6),
        plan_vote_at: instant(7),
        plan_confirmation_at: instant(8),
        first_due_at: instant(9),
        cure_through_at: instant(10),
        liquidation_at: instant(11),
        consolidation_evidence: Default::default(),
        consolidation_orders: Default::default(),
        trust_registry_bindings: BTreeMap::new(),
        initial: W15K3bStateV15::default(),
        nodes: vec![root.clone(), terminal.clone()],
        limits: ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: 100,
            max_action_evaluations: 100,
            max_depth: 8,
        },
        max_actions_per_stage: 2,
    };
    let mut choices = BTreeMap::new();
    choices.insert(actor("court"), W15K3bActionV15::ChooseSeparate);
    let after_root = advance_w15_k3b(&cfg, &cfg.initial, &root, &choices).unwrap();
    assert_eq!(
        after_root.regime,
        Some(ccb::W15K3bRegimeV15::SeparateReorganization)
    );
    choices.clear();
    choices.insert(actor("administrator"), W15K3bActionV15::Finish);
    let after_terminal = advance_w15_k3b(&cfg, &after_root, &terminal, &choices).unwrap();
    assert!(after_terminal.finished);
    let solved = solve_w15_k3b_game_v15(&cfg).unwrap();
    assert!(solved.values_fen.contains_key(&actor("court")));
    let report = ccb::verify_w15_k3b_deviation_v15(&cfg, &solved.policy).unwrap();
    assert_eq!(report.max_unilateral_deviation_fen, ExactRatio::integer(0));
}

#[test]
fn w15_interval_trust_return_splits_title_and_rejects_duplicate() {
    let mut lot = registered_trust_lot();
    lot.cash_fen = 0;
    let initial = W15K3bStateV15 {
        trust_lots: vec![lot],
        ..Default::default()
    };
    let property = EbPropertyIntervalV10 {
        lot_id: "lot-1".into(),
        start: 2,
        end: 5,
    };
    let root = node(
        2,
        W15K3bNodeKindV15::Acceptance,
        vec![stage("court", "separate", W15K3bActionV15::ChooseSeparate)],
        0,
    );
    let trust_return = node(
        4,
        W15K3bNodeKindV15::TrustReturn,
        vec![stage(
            "trustee",
            "return-title",
            W15K3bActionV15::ReturnTrustPropertyInterval {
                lot_id: "lot-1".into(),
                property: property.clone(),
                beneficiary: actor("beneficiary"),
            },
        )],
        0,
    );
    let duplicate = node(
        5,
        W15K3bNodeKindV15::TrustReturn,
        vec![stage(
            "trustee",
            "return-title-again",
            W15K3bActionV15::ReturnTrustPropertyInterval {
                lot_id: "lot-1".into(),
                property: property.clone(),
                beneficiary: actor("beneficiary"),
            },
        )],
        0,
    );
    let mut cfg = config(
        initial.clone(),
        vec![root.clone(), trust_return.clone(), duplicate],
        BTreeSet::new(),
        BTreeMap::new(),
    );
    cfg.trust_registry_bindings
        .insert("trust-1".into(), trust_binding_fixture());
    let root_state = advance_w15_k3b(
        &cfg,
        &cfg.initial,
        &root,
        &BTreeMap::from([(actor("court"), W15K3bActionV15::ChooseSeparate)]),
    )
    .unwrap();
    let out = advance_w15_k3b(
        &cfg,
        &root_state,
        &trust_return,
        &BTreeMap::from([(
            actor("trustee"),
            W15K3bActionV15::ReturnTrustPropertyInterval {
                lot_id: "lot-1".into(),
                property: property.clone(),
                beneficiary: actor("beneficiary"),
            },
        )]),
    )
    .unwrap();
    assert_eq!(out.trust_lots[0].property.len(), 2);
    assert_eq!(out.returned_trust_property.len(), 1);
    assert_eq!(out.returned_trust_property[0].1, property);
    let (_, _, title_residual, _) = audit_w15_conservation(&root_state, &out).unwrap();
    assert_eq!(title_residual, 0);
    assert!(
        advance_w15_k3b(
            &cfg,
            &out,
            &cfg.nodes[2],
            &BTreeMap::from([(
                actor("trustee"),
                W15K3bActionV15::ReturnTrustPropertyInterval {
                    lot_id: "lot-1".into(),
                    property: EbPropertyIntervalV10 {
                        lot_id: "lot-1".into(),
                        start: 2,
                        end: 5,
                    },
                    beneficiary: actor("beneficiary"),
                },
            )]),
        )
        .is_err()
    );
}

fn ordinary_claim(id: &str, creditor: &str, admitted: u128) -> W15K3bClaimV15 {
    W15K3bClaimV15 {
        claim_id: id.into(),
        root_debt_id: id.into(),
        creditor: actor(creditor),
        debtor: W15K3bDomainV15::ParentEstate("parent".into()),
        priority: W15K3bPriorityV15::Ordinary,
        admitted_fen: ExactRatio::integer(admitted),
        cash_satisfied_fen: ExactRatio::integer(0),
        noncash_satisfied_fen: ExactRatio::integer(0),
        discharged_fen: ExactRatio::integer(0),
        remaining_fen: ExactRatio::integer(admitted),
        estate_participation_basis_fen: ExactRatio::integer(admitted),
        estate_receipts_fen: ExactRatio::integer(0),
        security_receipts_fen: ExactRatio::integer(0),
        collateral_fen: ExactRatio::integer(0),
        intercompany_pair_id: None,
        guarantee_id: None,
    }
}

#[test]
fn w15_vote_confirm_perform_conserves_cash_and_claim() {
    let initial = W15K3bStateV15 {
        domain_cash_fen: BTreeMap::from([(W15K3bDomainV15::ParentEstate("parent".into()), 10)]),
        claims: vec![ordinary_claim("claim-1", "voter", 10)],
        ..Default::default()
    };
    let root = node(
        2,
        W15K3bNodeKindV15::Acceptance,
        vec![stage("court", "separate", W15K3bActionV15::ChooseSeparate)],
        0,
    );
    let vote = node(
        7,
        W15K3bNodeKindV15::PlanVote,
        vec![stage(
            "voter",
            "vote",
            W15K3bActionV15::Vote {
                plan_id: "plan-1".into(),
                class: W15K3bPriorityV15::Ordinary,
                attends: true,
                yes: true,
                admitted_fen: ExactRatio::integer(10),
            },
        )],
        0,
    );
    let confirm = node(
        8,
        W15K3bNodeKindV15::CourtConfirmation,
        vec![stage(
            "court",
            "confirm",
            W15K3bActionV15::ConfirmPlan {
                plan_id: "plan-1".into(),
            },
        )],
        0,
    );
    let perform = node(
        9,
        W15K3bNodeKindV15::Performance,
        vec![stage(
            "administrator",
            "perform",
            W15K3bActionV15::Perform {
                obligation_id: "claim-1".into(),
                fen: 10,
            },
        )],
        0,
    );
    let cfg = config(
        initial,
        vec![root.clone(), vote.clone(), confirm.clone(), perform.clone()],
        BTreeSet::new(),
        BTreeMap::new(),
    );
    let root_state = advance_w15_k3b(
        &cfg,
        &cfg.initial,
        &root,
        &BTreeMap::from([(actor("court"), W15K3bActionV15::ChooseSeparate)]),
    )
    .unwrap();
    let voted = advance_w15_k3b(
        &cfg,
        &root_state,
        &vote,
        &BTreeMap::from([(
            actor("voter"),
            W15K3bActionV15::Vote {
                plan_id: "plan-1".into(),
                class: W15K3bPriorityV15::Ordinary,
                attends: true,
                yes: true,
                admitted_fen: ExactRatio::integer(10),
            },
        )]),
    )
    .unwrap();
    let confirmed = advance_w15_k3b(
        &cfg,
        &voted,
        &confirm,
        &BTreeMap::from([(
            actor("court"),
            W15K3bActionV15::ConfirmPlan {
                plan_id: "plan-1".into(),
            },
        )]),
    )
    .unwrap();
    let performed = advance_w15_k3b(
        &cfg,
        &confirmed,
        &perform,
        &BTreeMap::from([(
            actor("administrator"),
            W15K3bActionV15::Perform {
                obligation_id: "claim-1".into(),
                fen: 10,
            },
        )]),
    )
    .unwrap();
    let (cash, _, _, _) = audit_w15_conservation(&confirmed, &performed).unwrap();
    assert_eq!(cash, ExactValueV11::from_fen(0).unwrap());
    assert_eq!(performed.claims[0].remaining_fen, ExactRatio::integer(0));
    assert_eq!(
        performed.claims[0].estate_receipts_fen,
        ExactRatio::integer(10)
    );
}

#[test]
fn w15_confirm_rejects_headcount_and_amount_thresholds() {
    let root = node(
        2,
        W15K3bNodeKindV15::Acceptance,
        vec![stage("court", "separate", W15K3bActionV15::ChooseSeparate)],
        0,
    );
    let confirm = node(
        8,
        W15K3bNodeKindV15::CourtConfirmation,
        vec![stage(
            "court",
            "confirm",
            W15K3bActionV15::ConfirmPlan {
                plan_id: "plan-1".into(),
            },
        )],
        0,
    );
    let build = |claims: Vec<W15K3bClaimV15>, ballots: Vec<(&str, bool, u128)>| {
        let vote_stages = claims
            .iter()
            .zip(ballots.iter())
            .map(|(claim, (_, yes, amount))| {
                stage(
                    &claim.creditor.0,
                    "vote",
                    W15K3bActionV15::Vote {
                        plan_id: "plan-1".into(),
                        class: W15K3bPriorityV15::Ordinary,
                        attends: true,
                        yes: *yes,
                        admitted_fen: ExactRatio::integer(*amount),
                    },
                )
            })
            .collect::<Vec<_>>();
        let vote = node(7, W15K3bNodeKindV15::PlanVote, vote_stages, 0);
        let cfg = config(
            W15K3bStateV15 {
                claims,
                ..Default::default()
            },
            vec![root.clone(), vote.clone(), confirm.clone()],
            BTreeSet::new(),
            BTreeMap::new(),
        );
        let root_state = advance_w15_k3b(
            &cfg,
            &cfg.initial,
            &root,
            &BTreeMap::from([(actor("court"), W15K3bActionV15::ChooseSeparate)]),
        )
        .unwrap();
        let choices = cfg
            .initial
            .claims
            .iter()
            .zip(ballots)
            .map(|(claim, (_, yes, amount))| {
                (
                    claim.creditor.clone(),
                    W15K3bActionV15::Vote {
                        plan_id: "plan-1".into(),
                        class: W15K3bPriorityV15::Ordinary,
                        attends: true,
                        yes,
                        admitted_fen: ExactRatio::integer(amount),
                    },
                )
            })
            .collect();
        let state = advance_w15_k3b(&cfg, &root_state, &vote, &choices).unwrap();
        advance_w15_k3b(
            &cfg,
            &state,
            &confirm,
            &BTreeMap::from([(
                actor("court"),
                W15K3bActionV15::ConfirmPlan {
                    plan_id: "plan-1".into(),
                },
            )]),
        )
    };

    let headcount = build(
        vec![
            ordinary_claim("a", "a", 1),
            ordinary_claim("b", "b", 1),
            ordinary_claim("c", "c", 1),
        ],
        vec![("a", true, 1), ("b", false, 1), ("c", false, 1)],
    );
    assert!(headcount.is_err());
    let amount = build(
        vec![
            ordinary_claim("a", "a", 1),
            ordinary_claim("b", "b", 1),
            ordinary_claim("c", "c", 10),
        ],
        vec![("a", true, 1), ("b", true, 1), ("c", false, 10)],
    );
    assert!(amount.is_err());
}

#[test]
fn w15_equity_mark_only_reaches_equity_residual_holder() {
    let equity_claim = W15K3bClaimV15 {
        claim_id: "equity".into(),
        root_debt_id: "equity".into(),
        creditor: actor("equity-holder"),
        debtor: W15K3bDomainV15::ParentEstate("parent".into()),
        priority: W15K3bPriorityV15::EquityResidual,
        admitted_fen: ExactRatio::integer(10),
        cash_satisfied_fen: ExactRatio::integer(0),
        noncash_satisfied_fen: ExactRatio::integer(0),
        discharged_fen: ExactRatio::integer(10),
        remaining_fen: ExactRatio::integer(0),
        estate_participation_basis_fen: ExactRatio::integer(0),
        estate_receipts_fen: ExactRatio::integer(0),
        security_receipts_fen: ExactRatio::integer(0),
        collateral_fen: ExactRatio::integer(0),
        intercompany_pair_id: None,
        guarantee_id: None,
    };
    let root = node(
        2,
        W15K3bNodeKindV15::Acceptance,
        vec![stage("court", "separate", W15K3bActionV15::ChooseSeparate)],
        0,
    );
    let terminal = node(
        3,
        W15K3bNodeKindV15::Terminal,
        vec![stage("administrator", "finish", W15K3bActionV15::Finish)],
        100,
    );
    let mut cfg = config(
        W15K3bStateV15 {
            claims: vec![equity_claim],
            ..Default::default()
        },
        vec![root.clone(), terminal],
        BTreeSet::new(),
        BTreeMap::new(),
    );
    cfg.nodes[0].successors = vec![ExactEdgeV11 {
        child: 1,
        probability: ExactRatio::integer(1),
        discount: ExactRatio::integer(1),
    }];
    let solved = solve_w15_k3b_game_v15(&cfg).unwrap();
    assert_eq!(
        solved.values_fen[&actor("equity-holder")],
        ExactValueV11::from_fen(100).unwrap()
    );
    assert_eq!(
        solved.values_fen[&actor("court")],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(
        solved.values_fen[&actor("administrator")],
        ExactValueV11::from_fen(0).unwrap()
    );
}

fn trust_binding_fixture() -> ccb::W15K3bTrustRegistryBindingV15 {
    ccb::W15K3bTrustRegistryBindingV15 {
        trust_id: "trust-1".into(),
        registry_id: "CSDC:trust-1".into(),
        registered: true,
        settlor: actor("parent"),
        trustee: actor("trustee"),
        beneficiary: actor("beneficiary"),
        segregated: true,
        segregated_account_id: "trust-account-1".into(),
        exceptions: BTreeSet::new(),
        enforcement_findings: BTreeMap::new(),
    }
}

fn registered_trust_lot() -> W15K3bTrustLotV15 {
    W15K3bTrustLotV15 {
        lot_id: "lot-1".into(),
        trust_id: "trust-1".into(),
        listed_subsidiary: actor("subsidiary"),
        property: vec![EbPropertyIntervalV10 {
            lot_id: "lot-1".into(),
            start: 0,
            end: 10,
        }],
        principal_fen: 0,
        cash_fen: 5,
        cb_reserve_fen: 0,
        eb_units_issued: 0,
        eb_units_retired: 0,
        eb_units_outstanding: 0,
        cb_units_issued: 0,
        cb_units_retired: 0,
        cb_units_outstanding: 0,
        beneficiary_claim_ids: BTreeSet::new(),
    }
}

fn registered_config(initial: W15K3bStateV15) -> W15K3bConfigV15 {
    let root = node(
        2,
        W15K3bNodeKindV15::Acceptance,
        vec![stage("court", "separate", W15K3bActionV15::ChooseSeparate)],
        0,
    );
    let mut cfg = config(initial, vec![root], BTreeSet::new(), BTreeMap::new());
    cfg.trust_registry_bindings
        .insert("trust-1".into(), trust_binding_fixture());
    cfg
}

fn step(
    cfg: &W15K3bConfigV15,
    kind: W15K3bNodeKindV15,
    day: u8,
    actor_id: &str,
    action: W15K3bActionV15,
) -> Result<W15K3bStateV15, ccb::CbPricingError> {
    let node = node(
        day,
        kind,
        vec![stage(actor_id, "action", action.clone())],
        0,
    );
    advance_w15_k3b(
        cfg,
        &cfg.initial,
        &node,
        &BTreeMap::from([(actor(actor_id), action)]),
    )
}

fn authorization_fixture() -> W15K3bConfigV15 {
    let mut principal = ordinary_claim("principal", "beneficiary", 100);
    principal.cash_satisfied_fen = ExactRatio::integer(40);
    principal.estate_receipts_fen = ExactRatio::integer(40);
    principal.remaining_fen = ExactRatio::integer(60);
    principal.guarantee_id = Some("guarantee".into());
    let mut recourse = ordinary_claim("recourse", "guarantor", 20);
    recourse.root_debt_id = "principal".into();
    let mut pledge = ordinary_claim("pledge", "pledgee", 10);
    pledge.priority = W15K3bPriorityV15::Secured;
    pledge.collateral_fen = ExactRatio::integer(10);
    registered_config(W15K3bStateV15 {
        domain_cash_fen: BTreeMap::from([
            (W15K3bDomainV15::ParentEstate("parent".into()), 100),
            (W15K3bDomainV15::CbReserve("guarantor".into()), 100),
            (W15K3bDomainV15::EbTrust("trust-1".into()), 100),
        ]),
        trust_lots: vec![registered_trust_lot()],
        fruits: vec![ccb::W15K3bDetachedFruitV15 {
            fruit_id: "fruit".into(),
            source_lot_id: "lot-1".into(),
            origin: W15K3bDomainV15::ParentEstate("parent".into()),
            gross_fen: ExactRatio::integer(2),
            tax_fen: ExactRatio::new(1, 2).unwrap(),
            net_fen: ExactRatio::new(3, 2).unwrap(),
            beneficiary: actor("beneficiary"),
            tax_recipient: actor("tax-recipient"),
            paid: false,
        }],
        claims: vec![
            ordinary_claim("ordinary", "creditor", 10),
            principal,
            recourse,
            pledge,
        ],
        guarantees: vec![ccb::W15K3bGuaranteeV15 {
            guarantee_id: "guarantee".into(),
            principal_claim_id: "principal".into(),
            guarantor: W15K3bDomainV15::CbReserve("guarantor".into()),
            guaranteed_fen: ExactRatio::integer(100),
            paid_fen: ExactRatio::integer(10),
            recourse_claim_id: "recourse".into(),
        }],
        confirmed_plan: Some("plan".into()),
        ..Default::default()
    })
}

#[test]
fn w15_every_action_requires_its_role_and_exact_owner() {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    let cfg = authorization_fixture();
    ccb::validate_w15_k3b(&cfg, &cfg.initial).unwrap();
    let cases = [
        (N::Acceptance, 2, "administrator", A::ChooseSeparate),
        (
            N::Acceptance,
            2,
            "administrator",
            A::ChooseConsolidate {
                evidence_id: "e".into(),
            },
        ),
        (
            N::TrustSegregation,
            4,
            "court",
            A::SegregateTrust {
                lot_id: "lot-1".into(),
            },
        ),
        (
            N::TrustReturn,
            4,
            "creditor",
            A::ReturnTrustProperty {
                lot_id: "lot-1".into(),
                fen: 1,
            },
        ),
        (
            N::TrustReturn,
            4,
            "administrator",
            A::ReturnTrustPropertyInterval {
                lot_id: "lot-1".into(),
                property: EbPropertyIntervalV10 {
                    lot_id: "lot-1".into(),
                    start: 0,
                    end: 1,
                },
                beneficiary: actor("beneficiary"),
            },
        ),
        (
            N::FruitAndTax,
            9,
            "trustee",
            A::ResolveFruit {
                fruit_id: "fruit".into(),
            },
        ),
        (
            N::Claims,
            3,
            "creditor",
            A::ProveGuarantee {
                claim_id: "principal".into(),
                fen: ExactRatio::integer(1),
            },
        ),
        (
            N::Claims,
            3,
            "administrator",
            A::PayGuarantee {
                guarantee_id: "guarantee".into(),
                fen: 1,
            },
        ),
        (
            N::Claims,
            3,
            "court",
            A::ExtinguishIntercompany {
                pair_id: "pair".into(),
            },
        ),
        (
            N::Waterfall,
            9,
            "pledgee",
            A::PayRank {
                claim_id: "pledge".into(),
                fen: 1,
            },
        ),
        (
            N::Claims,
            3,
            "creditor",
            A::ExerciseRecourse {
                recourse_claim_id: "recourse".into(),
                fen: 1,
            },
        ),
        (
            N::ContinueReject,
            3,
            "court",
            A::ContinueContract {
                contract_id: "contract".into(),
            },
        ),
        (
            N::ContinueReject,
            3,
            "court",
            A::RejectContract {
                contract_id: "contract".into(),
                damage_claim_id: "ordinary".into(),
            },
        ),
        (
            N::PledgeRedemption,
            9,
            "creditor",
            A::RedeemPledge {
                claim_id: "pledge".into(),
                fen: 10,
            },
        ),
        (
            N::PledgeRedemption,
            9,
            "administrator",
            A::ReleasePledge {
                claim_id: "pledge".into(),
            },
        ),
        (
            N::PlanVote,
            7,
            "pledgee",
            A::Vote {
                plan_id: "plan".into(),
                class: W15K3bPriorityV15::Ordinary,
                attends: true,
                yes: true,
                admitted_fen: ExactRatio::integer(10),
            },
        ),
        (
            N::CourtConfirmation,
            8,
            "administrator",
            A::ConfirmPlan {
                plan_id: "plan".into(),
            },
        ),
        (
            N::Performance,
            9,
            "creditor",
            A::Perform {
                obligation_id: "ordinary".into(),
                fen: 1,
            },
        ),
        (
            N::Failure,
            11,
            "administrator",
            A::RequestFailure {
                plan_id: "plan".into(),
            },
        ),
        (N::Terminal, 9, "court", A::Finish),
    ];
    let before = cfg.initial.clone();
    for (kind, day, actor_id, action) in cases {
        let err = step(&cfg, kind, day, actor_id, action.clone()).unwrap_err();
        assert!(
            err.to_string().contains("Authorization"),
            "{kind:?} {action:?}: {err}"
        );
        assert_eq!(cfg.initial, before);
    }
    for (kind, day) in [
        (N::Acceptance, 2),
        (N::TrustSegregation, 4),
        (N::FruitAndTax, 9),
        (N::Claims, 3),
        (N::PlanVote, 7),
        (N::CourtConfirmation, 8),
        (N::Waterfall, 9),
        (N::Execution, 9),
        (N::Failure, 11),
        (N::Terminal, 9),
        (N::ContinueReject, 3),
        (N::PledgeRedemption, 9),
        (N::TrustReturn, 4),
        (N::BankruptcyExpense, 9),
        (N::Secured, 9),
        (N::Employee, 9),
        (N::TaxSocial, 9),
        (N::Ordinary, 9),
        (N::EquityResidual, 9),
        (N::Performance, 9),
    ] {
        let err = step(&cfg, kind, day, "outsider", A::Wait).unwrap_err();
        assert!(err.to_string().contains("Authorization"), "{kind:?}: {err}");
    }
}

#[test]
fn w15_legitimate_creditor_guarantor_pledgee_and_administrator_actions_work() {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    let cfg = authorization_fixture();
    for (kind, day, actor_id, action) in [
        (
            N::Claims,
            3,
            "beneficiary",
            A::ProveGuarantee {
                claim_id: "principal".into(),
                fen: ExactRatio::integer(1),
            },
        ),
        (
            N::Claims,
            3,
            "guarantor",
            A::PayGuarantee {
                guarantee_id: "guarantee".into(),
                fen: 1,
            },
        ),
        (
            N::Claims,
            3,
            "guarantor",
            A::ExerciseRecourse {
                recourse_claim_id: "recourse".into(),
                fen: 1,
            },
        ),
        (
            N::PledgeRedemption,
            9,
            "pledgee",
            A::RedeemPledge {
                claim_id: "pledge".into(),
                fen: 10,
            },
        ),
        (
            N::Waterfall,
            9,
            "administrator",
            A::PayRank {
                claim_id: "pledge".into(),
                fen: 1,
            },
        ),
        (
            N::FruitAndTax,
            9,
            "administrator",
            A::ResolveFruit {
                fruit_id: "fruit".into(),
            },
        ),
        (
            N::ContinueReject,
            3,
            "administrator",
            A::ContinueContract {
                contract_id: "contract".into(),
            },
        ),
        (
            N::ContinueReject,
            3,
            "administrator",
            A::RejectContract {
                contract_id: "contract".into(),
                damage_claim_id: "ordinary".into(),
            },
        ),
        (
            N::TrustSegregation,
            4,
            "trustee",
            A::SegregateTrust {
                lot_id: "lot-1".into(),
            },
        ),
    ] {
        let result = step(&cfg, kind, day, actor_id, action.clone());
        if matches!(action, A::PayGuarantee { .. }) {
            assert!(result.unwrap_err().to_string().contains("epoch"));
        } else if matches!(action, A::ExerciseRecourse { .. }) {
            // The still-unpaid original creditor and senior pledge precede recourse.
            assert!(result.is_err());
        } else {
            result.unwrap_or_else(|err| panic!("{kind:?} {action:?}: {err}"));
        }
    }
    let mut released = cfg.clone();
    let pledge = &mut released.initial.claims[3];
    pledge.remaining_fen = ExactRatio::integer(0);
    pledge.cash_satisfied_fen = ExactRatio::integer(10);
    pledge.estate_receipts_fen = ExactRatio::integer(10);
    let out = step(
        &released,
        N::PledgeRedemption,
        9,
        "pledgee",
        A::ReleasePledge {
            claim_id: "pledge".into(),
        },
    )
    .unwrap();
    assert!(out.released_pledges.contains("pledge"));
}

#[test]
fn w15_guarantee_cannot_be_rebound_to_a_different_creditor_or_recourse_owner() {
    let cfg = authorization_fixture();
    let mut false_principal = cfg.clone();
    false_principal.initial.claims[0].guarantee_id = Some("guarantee".into());
    let err = step(
        &false_principal,
        W15K3bNodeKindV15::Claims,
        3,
        "creditor",
        W15K3bActionV15::ProveGuarantee {
            claim_id: "ordinary".into(),
            fen: ExactRatio::integer(1),
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("Authorization"));
    let mut false_recourse = cfg;
    false_recourse.initial.claims[2].creditor = actor("creditor");
    let err = step(
        &false_recourse,
        W15K3bNodeKindV15::Claims,
        3,
        "creditor",
        W15K3bActionV15::ExerciseRecourse {
            recourse_claim_id: "recourse".into(),
            fen: 1,
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("Authorization"));
}

#[test]
fn w15_stage_actor_menu_and_statutory_node_cannot_be_bypassed() {
    let cfg = authorization_fixture();
    let action = W15K3bActionV15::PayRank {
        claim_id: "pledge".into(),
        fen: 1,
    };
    let choices = BTreeMap::from([(actor("administrator"), action.clone())]);
    for stages in [
        vec![],
        vec![stage("court", "pay", action.clone())],
        vec![W15K3bStageV15 {
            actor: actor("administrator"),
            actions: vec![],
        }],
        vec![stage("administrator", "wait", W15K3bActionV15::Wait)],
        vec![
            stage("administrator", "pay-1", action.clone()),
            stage("administrator", "pay-2", action.clone()),
        ],
    ] {
        let n = node(9, W15K3bNodeKindV15::Waterfall, stages, 0);
        assert!(advance_w15_k3b(&cfg, &cfg.initial, &n, &choices).is_err());
    }
    for kind in [
        W15K3bNodeKindV15::Claims,
        W15K3bNodeKindV15::Performance,
        W15K3bNodeKindV15::BankruptcyExpense,
        W15K3bNodeKindV15::Employee,
        W15K3bNodeKindV15::TaxSocial,
        W15K3bNodeKindV15::Ordinary,
        W15K3bNodeKindV15::EquityResidual,
    ] {
        let err = step(&cfg, kind, 9, "administrator", action.clone()).unwrap_err();
        assert!(err.to_string().contains("InvalidAction"), "{kind:?}: {err}");
    }
}

fn trust_payment_config() -> W15K3bConfigV15 {
    let mut claim = ordinary_claim("trust-debt", "estate-creditor", 100);
    claim.debtor = W15K3bDomainV15::EbTrust("trust-1".into());
    registered_config(W15K3bStateV15 {
        claims: vec![claim],
        domain_cash_fen: BTreeMap::from([(W15K3bDomainV15::EbTrust("trust-1".into()), 100)]),
        trust_lots: vec![registered_trust_lot()],
        confirmed_plan: Some("plan".into()),
        ..Default::default()
    })
}

fn trust_payment(
    cfg: &W15K3bConfigV15,
    claim_id: &str,
) -> Result<W15K3bStateV15, ccb::CbPricingError> {
    step(
        cfg,
        W15K3bNodeKindV15::Waterfall,
        9,
        "administrator",
        W15K3bActionV15::PayRank {
            claim_id: claim_id.into(),
            fen: 10,
        },
    )
}

fn trust_finding(
    exception: Option<ccb::W15K3bTrustExceptionV15>,
) -> ccb::W15K3bTrustEnforcementFindingV15 {
    ccb::W15K3bTrustEnforcementFindingV15 {
        court: actor("court"),
        evidence_id: "court-proven-finding".into(),
        exception,
    }
}

#[test]
fn w15_registry_rejects_missing_misbound_and_unproven_registration() {
    let cfg = trust_payment_config();
    let invalid: [fn(&mut ccb::W15K3bTrustRegistryBindingV15); 9] = [
        |binding| binding.trust_id.clear(),
        |binding| binding.trust_id = "other-trust".into(),
        |binding| binding.registry_id.clear(),
        |binding| binding.settlor.0.clear(),
        |binding| binding.trustee.0.clear(),
        |binding| binding.beneficiary.0.clear(),
        |binding| binding.segregated_account_id.clear(),
        |binding| binding.segregated_account_id = "parent".into(),
        |binding| {
            binding
                .exceptions
                .insert(ccb::W15K3bTrustExceptionV15::OtherStatutory);
        },
    ];
    for mutate in invalid {
        let mut bad = cfg.clone();
        mutate(bad.trust_registry_bindings.get_mut("trust-1").unwrap());
        assert!(ccb::validate_w15_k3b(&bad, &bad.initial).is_err());
    }
    let mut missing = cfg.clone();
    missing.trust_registry_bindings.clear();
    assert!(ccb::validate_w15_k3b(&missing, &missing.initial).is_err());

    let mut duplicate = cfg.clone();
    let mut other = trust_binding_fixture();
    other.trust_id = "trust-2".into();
    other.registry_id = "registry-2".into();
    duplicate
        .trust_registry_bindings
        .insert("trust-2".into(), other);
    assert!(ccb::validate_w15_k3b(&duplicate, &duplicate.initial).is_err());

    let mut false_beneficiary = cfg.clone();
    false_beneficiary.initial.trust_lots[0]
        .beneficiary_claim_ids
        .insert("trust-debt".into());
    let err = ccb::validate_w15_k3b(&false_beneficiary, &false_beneficiary.initial).unwrap_err();
    assert!(err.to_string().contains("Authorization"));
}

#[test]
fn w15_art17_exceptions_are_exhaustive_proven_and_claim_scoped() {
    use ccb::W15K3bTrustExceptionV15 as E;
    for exception in [
        E::PreTrustPriorityRight,
        E::TrustAdministrationDebt,
        E::TrustPropertyTax,
        E::OtherStatutory,
    ] {
        let mut cfg = trust_payment_config();
        let mut other = cfg.initial.claims[0].clone();
        other.claim_id = "unrelated-debt".into();
        cfg.initial.claims.push(other);
        let binding = cfg.trust_registry_bindings.get_mut("trust-1").unwrap();
        binding.exceptions.insert(exception);
        binding
            .enforcement_findings
            .insert("trust-debt".into(), trust_finding(Some(exception)));
        let out = trust_payment(&cfg, "trust-debt").unwrap();
        assert_eq!(out.claims[0].cash_satisfied_fen, ExactRatio::integer(10));
        assert!(
            trust_payment(&cfg, "unrelated-debt")
                .unwrap_err()
                .to_string()
                .contains("bankruptcy-remote")
        );

        for court in ["administrator", "trustee", "estate-creditor"] {
            let mut forged = cfg.clone();
            forged
                .trust_registry_bindings
                .get_mut("trust-1")
                .unwrap()
                .enforcement_findings
                .get_mut("trust-debt")
                .unwrap()
                .court = actor(court);
            assert!(
                trust_payment(&forged, "trust-debt")
                    .unwrap_err()
                    .to_string()
                    .contains("Authorization")
            );
        }
        cfg.trust_registry_bindings
            .get_mut("trust-1")
            .unwrap()
            .enforcement_findings
            .get_mut("trust-debt")
            .unwrap()
            .evidence_id
            .clear();
        assert!(trust_payment(&cfg, "trust-debt").is_err());
    }
}

#[test]
fn w15_registration_defects_and_proven_sham_revocation_do_not_grant_blanket_exceptions() {
    let cfg = trust_payment_config();
    assert!(
        trust_payment(&cfg, "trust-debt")
            .unwrap_err()
            .to_string()
            .contains("bankruptcy-remote")
    );
    let mut unregistered = cfg.clone();
    let binding = unregistered
        .trust_registry_bindings
        .get_mut("trust-1")
        .unwrap();
    binding.registered = false;
    binding.registry_id.clear();
    trust_payment(&unregistered, "trust-debt").unwrap();

    for segregated in [false, true] {
        let mut revoked = cfg.clone();
        let binding = revoked.trust_registry_bindings.get_mut("trust-1").unwrap();
        binding.segregated = segregated;
        assert!(trust_payment(&revoked, "trust-debt").is_err());
        revoked
            .trust_registry_bindings
            .get_mut("trust-1")
            .unwrap()
            .enforcement_findings
            .insert("trust-debt".into(), trust_finding(None));
        trust_payment(&revoked, "trust-debt").unwrap();
    }
}

fn configure_consolidation(cfg: &mut W15K3bConfigV15) {
    cfg.consolidation_evidence
        .insert("consolidation-proof".into());
    let order = ccb::issue_w15_consolidation_order_v15(
        cfg,
        "order".into(),
        "consolidation-proof".into(),
        W15K3bConsolidationFactorsV15 {
            durable_commingling: true,
            abuse_or_evasion: true,
            unfair_or_impossible_separate_case: true,
            materially_better_collective_recovery: true,
        },
    )
    .unwrap();
    cfg.consolidation_orders.insert("order".into(), order);
}

#[test]
fn w15_consolidation_excludes_settlor_and_trustee_trust_assets() {
    for trustee_is_parent in [false, true] {
        let mut cfg = trust_payment_config();
        if trustee_is_parent {
            let binding = cfg.trust_registry_bindings.get_mut("trust-1").unwrap();
            binding.settlor = actor("external-settlor");
            binding.trustee = actor("parent");
        }
        configure_consolidation(&mut cfg);
        let before = cfg.initial.clone();
        let out = step(
            &cfg,
            W15K3bNodeKindV15::Acceptance,
            2,
            "court",
            W15K3bActionV15::ChooseConsolidate {
                evidence_id: "consolidation-proof".into(),
            },
        )
        .unwrap();
        assert_eq!(out.trust_lots, before.trust_lots);
        assert_eq!(out.domain_cash_fen, before.domain_cash_fen);
        cfg.initial = out;
        assert!(
            trust_payment(&cfg, "trust-debt")
                .unwrap_err()
                .to_string()
                .contains("bankruptcy-remote")
        );
    }
}

#[test]
fn w15_every_trust_debit_path_and_account_alias_checks_remoteness() {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    let mut cfg = trust_payment_config();
    cfg.initial.claims[0].collateral_fen = ExactRatio::integer(100);
    for (kind, actor_id, action) in [
        (
            N::Waterfall,
            "administrator",
            A::PayRank {
                claim_id: "trust-debt".into(),
                fen: 10,
            },
        ),
        (
            N::Performance,
            "administrator",
            A::Perform {
                obligation_id: "trust-debt".into(),
                fen: 10,
            },
        ),
        (
            N::PledgeRedemption,
            "estate-creditor",
            A::RedeemPledge {
                claim_id: "trust-debt".into(),
                fen: 100,
            },
        ),
    ] {
        let err = step(&cfg, kind, 9, actor_id, action).unwrap_err();
        assert!(err.to_string().contains("bankruptcy-remote"), "{err}");
    }
    let mut alias = cfg.clone();
    let domain = W15K3bDomainV15::CbReserve("trust-account-1".into());
    alias.initial.domain_cash_fen = BTreeMap::from([(domain.clone(), 100)]);
    alias.initial.claims[0].debtor = domain;
    assert!(
        trust_payment(&alias, "trust-debt")
            .unwrap_err()
            .to_string()
            .contains("bankruptcy-remote")
    );

    let mut guarantee = authorization_fixture();
    guarantee.initial.guarantees[0].guarantor = W15K3bDomainV15::EbTrust("trust-1".into());
    guarantee.initial.claims[2].creditor = actor("trust-1");
    for (actor_id, action) in [
        (
            "beneficiary",
            A::ProveGuarantee {
                claim_id: "principal".into(),
                fen: ExactRatio::integer(1),
            },
        ),
        (
            "trust-1",
            A::PayGuarantee {
                guarantee_id: "guarantee".into(),
                fen: 1,
            },
        ),
    ] {
        assert!(
            step(&guarantee, N::Claims, 3, actor_id, action)
                .unwrap_err()
                .to_string()
                .contains("bankruptcy-remote")
        );
    }
    let mut recourse = authorization_fixture();
    recourse.initial.claims[2].debtor = W15K3bDomainV15::EbTrust("trust-1".into());
    assert!(
        step(
            &recourse,
            N::Claims,
            3,
            "guarantor",
            A::ExerciseRecourse {
                recourse_claim_id: "recourse".into(),
                fen: 1
            }
        )
        .unwrap_err()
        .to_string()
        .contains("bankruptcy-remote")
    );

    cfg.initial.claims[0].cash_satisfied_fen = ExactRatio::integer(100);
    cfg.initial.claims[0].estate_receipts_fen = ExactRatio::integer(100);
    cfg.initial.claims[0].remaining_fen = ExactRatio::integer(0);
    assert!(
        step(
            &cfg,
            N::PledgeRedemption,
            9,
            "estate-creditor",
            A::ReleasePledge {
                claim_id: "trust-debt".into()
            }
        )
        .unwrap_err()
        .to_string()
        .contains("bankruptcy-remote")
    );
}

#[test]
fn w15_trust_distribution_requires_registered_beneficiary_and_conserves_cash() {
    let cfg = trust_payment_config();
    let before = cfg.initial.clone();
    let out = step(
        &cfg,
        W15K3bNodeKindV15::TrustReturn,
        4,
        "trustee",
        W15K3bActionV15::ReturnTrustProperty {
            lot_id: "lot-1".into(),
            fen: 5,
        },
    )
    .unwrap();
    let zero = ExactValueV11::from_fen(0).unwrap();
    assert_eq!(
        audit_w15_conservation(&before, &out).unwrap(),
        (zero.clone(), zero.clone(), 0, zero)
    );
    assert_eq!(out.domain_cash_fen, before.domain_cash_fen);
    assert_eq!(out.trust_lots[0].cash_fen, 0);
    let mut game = cfg.clone();
    game.nodes[0].successors.push(ExactEdgeV11 {
        child: 1,
        probability: ExactRatio::integer(1),
        discount: ExactRatio::integer(1),
    });
    game.nodes.push(node(
        4,
        W15K3bNodeKindV15::TrustReturn,
        vec![stage(
            "trustee",
            "return-cash",
            W15K3bActionV15::ReturnTrustProperty {
                lot_id: "lot-1".into(),
                fen: 5,
            },
        )],
        0,
    ));
    let values = solve_w15_k3b_game_v15(&game).unwrap().values_fen;
    assert_eq!(
        values[&actor("beneficiary")],
        // Five returned fen plus the beneficiary's unchanged 100-fen trust account.
        ExactValueV11::from_fen(105).unwrap()
    );
    assert_eq!(
        values[&actor("subsidiary")],
        ExactValueV11::from_fen(0).unwrap()
    );

    let returned = |beneficiary: &str| W15K3bActionV15::ReturnTrustPropertyInterval {
        lot_id: "lot-1".into(),
        property: EbPropertyIntervalV10 {
            lot_id: "lot-1".into(),
            start: 1,
            end: 2,
        },
        beneficiary: actor(beneficiary),
    };
    for beneficiary in ["parent", "trustee", "estate-creditor"] {
        assert!(
            step(
                &cfg,
                W15K3bNodeKindV15::TrustReturn,
                4,
                "trustee",
                returned(beneficiary)
            )
            .unwrap_err()
            .to_string()
            .contains("Authorization")
        );
    }
    let mut local_trustee = cfg.clone();
    local_trustee
        .trust_registry_bindings
        .get_mut("trust-1")
        .unwrap()
        .trustee = actor("other-trustee");
    assert!(
        step(
            &local_trustee,
            W15K3bNodeKindV15::TrustReturn,
            4,
            "trustee",
            returned("beneficiary")
        )
        .is_err()
    );
    step(
        &local_trustee,
        W15K3bNodeKindV15::TrustReturn,
        4,
        "other-trustee",
        returned("beneficiary"),
    )
    .unwrap();

    let mut beneficiary_claim = cfg.clone();
    beneficiary_claim.initial.claims[0].priority = W15K3bPriorityV15::TrustReturn;
    beneficiary_claim.initial.claims[0].creditor = actor("beneficiary");
    beneficiary_claim.initial.trust_lots[0]
        .beneficiary_claim_ids
        .insert("trust-debt".into());
    trust_payment(&beneficiary_claim, "trust-debt").unwrap();

    // A real claim can have the same ID as the cash-return entry.
    let id = "trust-return:lot-1";
    game.initial.claims = beneficiary_claim.initial.claims;
    game.initial.claims[0].claim_id = id.into();
    game.initial.trust_lots[0].beneficiary_claim_ids = BTreeSet::from([id.into()]);
    game.nodes[1].stages.push(stage(
        "administrator",
        "rank",
        W15K3bActionV15::PayRank {
            claim_id: id.into(),
            fen: 10,
        },
    ));
    let paid = solve_w15_k3b_game_v15(&game).unwrap();
    assert_eq!(
        paid.values_fen[&actor("beneficiary")],
        values[&actor("beneficiary")]
    );
}

#[test]
fn w15_fruit_distribution_and_trust_tax_need_bound_beneficiary_and_finding() {
    let mut cfg = authorization_fixture();
    cfg.initial.fruits[0].origin = W15K3bDomainV15::EbTrust("trust-1".into());
    let action = W15K3bActionV15::ResolveFruit {
        fruit_id: "fruit".into(),
    };
    assert!(
        step(
            &cfg,
            W15K3bNodeKindV15::FruitAndTax,
            9,
            "administrator",
            action.clone()
        )
        .unwrap_err()
        .to_string()
        .contains("Art. 17(3)")
    );
    let binding = cfg.trust_registry_bindings.get_mut("trust-1").unwrap();
    binding
        .exceptions
        .insert(ccb::W15K3bTrustExceptionV15::TrustPropertyTax);
    binding.enforcement_findings.insert(
        "fruit".into(),
        trust_finding(Some(ccb::W15K3bTrustExceptionV15::TrustPropertyTax)),
    );
    let out = step(
        &cfg,
        W15K3bNodeKindV15::FruitAndTax,
        9,
        "administrator",
        action.clone(),
    )
    .unwrap();
    assert!(out.fruits[0].paid);
    assert_eq!(
        out.domain_residual_fen[&W15K3bDomainV15::CbReserve("beneficiary".into())],
        ExactValueV11::new(1, 2).unwrap()
    );
    cfg.initial.fruits[0].beneficiary = actor("parent");
    assert!(
        step(
            &cfg,
            W15K3bNodeKindV15::FruitAndTax,
            9,
            "administrator",
            action
        )
        .unwrap_err()
        .to_string()
        .contains("Authorization")
    );
}

#[test]
fn w15_actor_union_includes_passive_account_trust_guarantee_and_property_owners() {
    let mut cfg = authorization_fixture();
    cfg.initial
        .domain_cash_fen
        .insert(W15K3bDomainV15::CbReserve("cash-owner".into()), 0);
    cfg.initial.domain_residual_fen.insert(
        W15K3bDomainV15::CbReserve("residual-owner".into()),
        ExactValueV11::new(1, 3).unwrap(),
    );
    cfg.initial.payments.insert(
        (
            "prior-payment".into(),
            W15K3bDomainV15::CbReserve("historical-payer".into()),
        ),
        0,
    );
    cfg.initial.claims[3].debtor = W15K3bDomainV15::CbReserve("pledge-owner".into());
    cfg.initial.trust_lots[0].listed_subsidiary = actor("collateral-issuer");
    let binding = cfg.trust_registry_bindings.get_mut("trust-1").unwrap();
    binding.settlor = actor("settlor-only");
    binding.trustee = actor("local-trustee");
    cfg.nodes.push(node(
        3,
        W15K3bNodeKindV15::Terminal,
        vec![stage("administrator", "finish", W15K3bActionV15::Finish)],
        0,
    ));
    cfg.nodes[0].successors.push(ExactEdgeV11 {
        child: 1,
        probability: ExactRatio::integer(1),
        discount: ExactRatio::integer(1),
    });
    cfg.limits.max_histories = 10_000;
    cfg.limits.max_action_evaluations = 10_000;
    let expected = [
        "court",
        "administrator",
        "trustee",
        "parent",
        "subsidiary",
        "beneficiary",
        "creditor",
        "guarantor",
        "pledgee",
        "pledge-owner",
        "trust-1",
        "trust-account-1",
        "tax-recipient",
        "collateral-issuer",
        "cash-owner",
        "residual-owner",
        "historical-payer",
        "settlor-only",
        "local-trustee",
    ]
    .map(actor)
    .into_iter()
    .collect::<BTreeSet<_>>();
    let solved = solve_w15_k3b_game_v15(&cfg).unwrap();
    assert_eq!(
        solved.values_fen.keys().cloned().collect::<BTreeSet<_>>(),
        expected
    );
    let verified = ccb::verify_w15_k3b_deviation_v15(&cfg, &solved.policy).unwrap();
    assert_eq!(
        verified
            .certificate
            .actors
            .iter()
            .map(|row| row.actor.clone())
            .collect::<Vec<_>>(),
        expected.iter().cloned().collect::<Vec<_>>()
    );
    cfg.initial.claims.reverse();
    assert_eq!(
        solve_w15_k3b_game_v15(&cfg).unwrap().values_fen,
        solved.values_fen
    );
}

#[test]
fn w15_consolidation_cannot_extinguish_a_trust_owned_receivable() {
    let mut receivable = ordinary_claim("receivable", "trust-account-1", 10);
    receivable.discharged_fen = ExactRatio::integer(10);
    receivable.remaining_fen = ExactRatio::integer(0);
    let mut reciprocal = ordinary_claim("reciprocal", "parent", 10);
    reciprocal.debtor = W15K3bDomainV15::SubsidiaryEstate("subsidiary".into());
    reciprocal.discharged_fen = ExactRatio::integer(10);
    reciprocal.remaining_fen = ExactRatio::integer(0);
    let mut cfg = registered_config(W15K3bStateV15 {
        claims: vec![receivable, reciprocal],
        intercompany: vec![ccb::W15K3bIntercompanyProofV15 {
            pair_id: "pair".into(),
            debit_claim_id: "receivable".into(),
            credit_claim_id: "reciprocal".into(),
            admitted_debit_fen: ExactRatio::integer(10),
            admitted_credit_fen: ExactRatio::integer(10),
            extinguished_fen: ExactRatio::integer(10),
        }],
        ..Default::default()
    });
    configure_consolidation(&mut cfg);
    cfg.initial.regime = Some(ccb::W15K3bRegimeV15::SubstantiveConsolidation);
    cfg.initial.active_consolidation_order_id = Some("order".into());
    let err = ccb::validate_w15_k3b(&cfg, &cfg.initial).unwrap_err();
    assert!(err.to_string().contains("bankruptcy-remote"));
    cfg.trust_registry_bindings
        .get_mut("trust-1")
        .unwrap()
        .enforcement_findings
        .insert("receivable".into(), trust_finding(None));
    ccb::validate_w15_k3b(&cfg, &cfg.initial).unwrap();
}

mod v14_receipt_roundtrip {
    use super::common::empty_handoff;
    use super::{actor as a, instant as at};
    use ccb::*;
    use std::collections::{BTreeMap, BTreeSet};

    fn receipt_fixture() -> (
        EbReorgHandoffConfigV14,
        EbTrustStateV13,
        EbReorgCourtPoolV14,
        Vec<EbReorgReceiptV14>,
    ) {
        let (mut cfg, _) = empty_handoff();
        let holder = a("holder");
        let claim_id = "EB:holder".to_string();
        let delivered = EbPropertyIntervalV10 {
            lot_id: "collateral".into(),
            start: 0,
            end: 6,
        };
        let collateral = EbPropertyIntervalV10 {
            lot_id: "collateral".into(),
            start: 6,
            end: 10,
        };
        let source = EbReorgAccountV14::Court("pool".into());
        cfg.opening.cash = BTreeMap::from([
            (
                source.clone(),
                EbReorgCashBalanceV14 {
                    fen: 0,
                    residual_claim_fen: ExactValueV11::new(-1, 7).unwrap(),
                },
            ),
            (
                EbReorgAccountV14::Actor(holder.clone()),
                EbReorgCashBalanceV14 {
                    fen: 0,
                    residual_claim_fen: ExactValueV11::new(1, 7).unwrap(),
                },
            ),
        ]);
        cfg.opening.securities.push(EbReorgSecurityV14 {
            security_id: "security".into(),
            provider: a("sponsor"),
            trust_id: Some("trust".into()),
            property: vec![collateral],
            principal_claim_ids: BTreeSet::from([claim_id.clone()]),
            claim_caps_fen: BTreeMap::from([(claim_id.clone(), ExactRatio::integer(50))]),
            redemption_value_fen: ExactRatio::integer(50),
            redemption_value_at: at(1),
            ranks: vec![EbReorgRankV14 {
                rank: 1,
                claim_ids: vec![claim_id.clone()],
                authority_id: "court".into(),
            }],
            perfected_at: at(1),
            survives_acceptance: true,
            survives_plan_failure: true,
            release_authority_id: None,
            accepted_substitute_ids: BTreeSet::new(),
            exception: Some(EbReorgTrustExceptionV14::PreTrustPriorityRight),
        });
        let legacy = EbTrustStateV13 {
            last_at: Some(at(2)),
            lots: vec![EbTrustLotV13 {
                property: delivered.clone(),
                domain: EbTrustPropertyDomainV13::HolderDelivered(holder.clone()),
                registered_owner: holder.clone(),
                residual_owner: holder.clone(),
                registered_at: at(2),
                sale_from: at(2).date,
                security_id: Some("security".into()),
                perfected_at: Some(at(1)),
                eligible: true,
            }],
            registry: EbJudicialRegistryCoreV13::default(),
            debts: BTreeMap::from([(
                "EB".into(),
                EbTrustDebtLedgerV13 {
                    tranche_id: "EB".into(),
                    holdings: BTreeMap::from([(holder.clone(), 1)]),
                    retired_cash: 0,
                    retired_exchange: 0,
                    paid_principal_fen: ExactRatio::integer(0),
                    exchange_credit_fen: ExactRatio::integer(0),
                    discharged_fen: ExactRatio::integer(0),
                    remaining_fen: ExactRatio::integer(100),
                },
            )]),
            strikes: BTreeMap::from([("EB".into(), ExactRatio::integer(3))]),
            elections: vec![EbTrustElectionV13 {
                election_id: "exchange".into(),
                holder: holder.clone(),
                tranche_id: "EB".into(),
                kind: EbTrustElectionKindV13::Exchange,
                units: 1,
                elected_at: at(1),
                settle_at: at(2),
                frozen_strike_fen: ExactRatio::integer(3),
                frozen_principal_fen: ExactRatio::integer(19),
                reserved: vec![delivered.clone()],
                cash_fen: 1,
                status: EbTrustElectionStatusV13::Delivered,
            }],
            cash: BTreeMap::from([(holder.clone(), 7)]),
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
        let pool = EbReorgCourtPoolV14 {
            pool_id: "pool".into(),
            cash_account: source,
            source_property: vec![delivered],
            origin_domain: EbReorgDomainV14::IndependentTrust("trust".into()),
            controlling_order_ids: BTreeSet::from(["court".into()]),
            realized_at: at(2),
            already_delivered_before_handoff: true,
            ranks: vec![EbReorgRankV14 {
                rank: 1,
                claim_ids: vec![claim_id.clone()],
                authority_id: "court".into(),
            }],
            allocated_cost_claim_ids: BTreeSet::new(),
            residual_domain: EbReorgDomainV14::IndependentTrust("trust".into()),
        };
        let receipts = [
            ("cash", None, false, 7, ExactValueV11::new(-1, 4).unwrap()),
            (
                "security-id",
                Some("security"),
                false,
                9,
                ExactValueV11::new(1, 3).unwrap(),
            ),
            (
                "collateral-flag",
                None,
                true,
                6,
                ExactValueV11::new(-1, 5).unwrap(),
            ),
            (
                "both",
                Some("security"),
                true,
                3,
                ExactValueV11::from_fen(0).unwrap(),
            ),
            (
                "fraction-only",
                Some("security"),
                true,
                0,
                ExactValueV11::new(1, 6).unwrap(),
            ),
        ]
        .into_iter()
        .map(
            |(id, security_id, collateral_receipt, paid_fen, residual)| EbReorgReceiptV14 {
                receipt_id: id.into(),
                pool_id: "pool".into(),
                security_id: security_id.map(str::to_owned),
                claim_id: claim_id.clone(),
                recipient: holder.clone(),
                paid_at: at(2),
                paid_fen,
                residual_claim_delta_fen: residual,
                collateral_receipt,
            },
        )
        .collect();
        (cfg, legacy, pool, receipts)
    }

    fn assert_receipt_ledgers(state: &EbReorgHandoffStateV14) {
        let claim = &state.claims[0];
        assert_eq!(claim.cash_satisfied_fen, ExactRatio::integer(7));
        assert_eq!(claim.noncash_satisfied_fen, ExactRatio::integer(18));
        assert_eq!(claim.security_receipts_fen, ExactRatio::integer(18));
        assert_eq!(claim.estate_receipts_fen, ExactRatio::integer(25));
        assert_eq!(
            claim.estate_receipts_fen,
            claim
                .cash_satisfied_fen
                .plus(&claim.security_receipts_fen)
                .unwrap()
        );
        assert_eq!(claim.remaining_fen, ExactRatio::integer(75));
        assert!(claim.deficiency_to_ordinary);
        assert_eq!(state.cash[&EbReorgAccountV14::Actor(a("holder"))].fen, 7);
        assert_eq!(
            state.cash[&EbReorgAccountV14::Actor(a("holder"))].residual_claim_fen,
            ExactValueV11::new(27, 140).unwrap()
        );
        assert_eq!(
            state.cash[&EbReorgAccountV14::Court("pool".into())].residual_claim_fen,
            ExactValueV11::new(-27, 140).unwrap()
        );
        assert_eq!(
            state.cash.values().map(|balance| balance.fen).sum::<u128>(),
            7
        );
        assert_eq!(
            state.property[0].domain,
            EbReorgDomainV14::Delivered(a("holder"))
        );
        assert_eq!(state.property[0].registered_holder, a("holder"));
        assert_eq!(state.property[0].residual_beneficiary, a("holder"));
        assert_eq!(
            state.property[0].security_ids,
            BTreeSet::from(["security".into()])
        );
        assert_eq!(state.property[0].property.start, 0);
        assert_eq!(state.property[0].property.end, 6);
        assert_eq!(state.securities[0].property[0].start, 6);
        assert_eq!(state.securities[0].property[0].end, 10);
        let election = &state.pending_elections[0];
        assert_eq!(election.frozen_principal_fen, ExactRatio::integer(19));
        assert_eq!(election.frozen_strike_fen, ExactRatio::integer(3));
        assert_eq!(election.reserved, vec![state.property[0].property.clone()]);
        assert_eq!(election.cash_fen, 1);
        assert_eq!(election.status, EbTrustElectionStatusV13::Delivered);
    }

    #[test]
    fn v14_receipt_roundtrip_preserves_cash_security_titles_and_fractional_residuals() {
        let (mut cfg, legacy, pool, receipts) = receipt_fixture();
        let imported =
            import_eb_trust_handoff_v14(&cfg, &legacy, std::slice::from_ref(&pool), &[], &receipts)
                .unwrap();
        assert_eq!(imported.receipts, receipts);
        assert_receipt_ledgers(&imported);
        cfg.opening = imported;
        let snapshot = initialize_eb_reorg_handoff_v14(&cfg).unwrap();
        let restored = import_eb_trust_handoff_v14(
            &cfg,
            &legacy,
            &snapshot.pools,
            &snapshot.fruits,
            &snapshot.receipts,
        )
        .unwrap();
        assert_receipt_ledgers(&restored);
        assert_eq!(restored.receipts, receipts);
        let mut reversed = receipts.clone();
        reversed.reverse();
        let reordered =
            import_eb_trust_handoff_v14(&cfg, &legacy, &[pool], &[], &reversed).unwrap();
        assert_receipt_ledgers(&reordered);

        let imported_claim = &restored.claims[0];
        let mut claim = super::ordinary_claim("claim", "holder", 100);
        claim.cash_satisfied_fen = imported_claim.cash_satisfied_fen.clone();
        claim.noncash_satisfied_fen = imported_claim.noncash_satisfied_fen.clone();
        claim.security_receipts_fen = imported_claim.security_receipts_fen.clone();
        claim.estate_receipts_fen = imported_claim.estate_receipts_fen.clone();
        claim.remaining_fen = imported_claim.remaining_fen.clone();
        claim.collateral_fen = ExactRatio::integer(50);
        let v15 = super::registered_config(W15K3bStateV15 {
            claims: vec![claim],
            ..Default::default()
        });
        assert_eq!(
            solve_w15_k3b_game_v15(&v15).unwrap().values_fen[&a("holder")],
            ExactValueV11::from_fen(25).unwrap()
        );
    }

    #[test]
    fn v14_receipt_import_rejects_unbound_overpaid_and_malformed_history() {
        let (cfg, legacy, pool, receipts) = receipt_fixture();
        let invalid: [fn(&mut Vec<EbReorgReceiptV14>); 7] = [
            |rows| rows[1].security_id = Some("unknown".into()),
            |rows| rows[1].recipient = a("different-creditor"),
            |rows| rows[1].claim_id = "unknown-claim".into(),
            |rows| rows[0].paid_fen = 100,
            |rows| rows[1].residual_claim_delta_fen.denominator = 0,
            |rows| rows[0].receipt_id.clear(),
            |rows| rows.push(rows[0].clone()),
        ];
        for mutate in invalid {
            let mut bad = receipts.clone();
            mutate(&mut bad);
            assert!(
                import_eb_trust_handoff_v14(&cfg, &legacy, std::slice::from_ref(&pool), &[], &bad)
                    .is_err()
            );
        }
        let mut cap = cfg.clone();
        cap.opening.securities[0]
            .claim_caps_fen
            .insert("EB:holder".into(), ExactRatio::integer(1));
        assert!(
            import_eb_trust_handoff_v14(&cap, &legacy, std::slice::from_ref(&pool), &[], &receipts)
                .is_err()
        );
        let mut beneficiary = cfg.clone();
        beneficiary.opening.securities[0].principal_claim_ids =
            BTreeSet::from(["different-claim".into()]);
        assert!(
            import_eb_trust_handoff_v14(
                &beneficiary,
                &legacy,
                std::slice::from_ref(&pool),
                &[],
                &receipts
            )
            .is_err()
        );
        let mut imported_cfg = cfg.clone();
        imported_cfg.opening =
            import_eb_trust_handoff_v14(&cfg, &legacy, std::slice::from_ref(&pool), &[], &receipts)
                .unwrap();
        let mut changed = receipts.clone();
        changed[0].residual_claim_delta_fen = ExactValueV11::from_fen(0).unwrap();
        assert!(
            import_eb_trust_handoff_v14(
                &imported_cfg,
                &legacy,
                std::slice::from_ref(&pool),
                &[],
                &changed
            )
            .is_err()
        );
        assert!(
            import_eb_trust_handoff_v14(&imported_cfg, &legacy, &[pool], &[], &receipts[1..])
                .is_err()
        );
        let mut remapped_pool = imported_cfg.opening.pools[0].clone();
        remapped_pool.cash_account = EbReorgAccountV14::Court("different-source".into());
        assert!(
            import_eb_trust_handoff_v14(&imported_cfg, &legacy, &[remapped_pool], &[], &receipts)
                .is_err()
        );
        assert_receipt_ledgers(&imported_cfg.opening);
    }

    #[test]
    fn v16_outstanding_epoch_does_not_deduct_retired_history_twice() {
        let (mut cfg, mut legacy, pool, mut receipts) = receipt_fixture();
        let debt = legacy.debts.get_mut("EB").unwrap();
        debt.remaining_fen = ExactRatio::integer(80);
        debt.holdings.insert(a("zero-holder"), 0);
        receipts.truncate(1);
        receipts[0].paid_fen = 20;
        receipts[0].residual_claim_delta_fen = ExactValueV11::from_fen(0).unwrap();
        let state = ccb::import_eb_trust_handoff_with_epoch_v16(
            &cfg,
            &legacy,
            std::slice::from_ref(&pool),
            &[],
            &receipts,
            false,
        )
        .unwrap();
        assert_eq!(state.claims.len(), 1);
        assert_eq!(state.claims[0].remaining_fen, ExactRatio::integer(80));
        assert_eq!(state.claims[0].admitted_fen, ExactRatio::integer(100));
        cfg.opening = state;
        let again = ccb::import_eb_trust_handoff_with_epoch_v16(
            &cfg,
            &legacy,
            &[pool],
            &[],
            &receipts,
            false,
        )
        .unwrap();
        assert_eq!(again.claims[0].remaining_fen, ExactRatio::integer(80));
    }

    #[test]
    fn v14_cash_and_security_export_keeps_deficiency_and_rejects_lossy_residuals() {
        let (cfg, legacy, pool, receipts) = receipt_fixture();
        let mut state =
            import_eb_trust_handoff_v14(&cfg, &legacy, std::slice::from_ref(&pool), &[], &receipts)
                .unwrap();
        state.phase = EbReorgPhaseV14::Confirmed;
        state.confirmed_plan_id = Some("plan".into());
        let err = export_confirmed_eb_reorg_execution_v14(&cfg, &state).unwrap_err();
        assert!(err.to_string().contains("signed sub-fen"));

        let mut integral_cfg = cfg.clone();
        for balance in integral_cfg.opening.cash.values_mut() {
            balance.residual_claim_fen = ExactValueV11::from_fen(0).unwrap();
        }
        let integral_receipts = receipts
            .into_iter()
            .filter(|receipt| receipt.paid_fen > 0)
            .map(|mut receipt| {
                receipt.residual_claim_delta_fen = ExactValueV11::from_fen(0).unwrap();
                receipt
            })
            .collect::<Vec<_>>();
        let mut integral =
            import_eb_trust_handoff_v14(&integral_cfg, &legacy, &[pool], &[], &integral_receipts)
                .unwrap();
        integral.phase = EbReorgPhaseV14::Confirmed;
        integral.confirmed_plan_id = Some("plan".into());
        // This fixture has no downstream title/security/claim mapping;
        // integral amounts alone do not make that export lossless.
        let err = export_confirmed_eb_reorg_execution_v14(&integral_cfg, &integral).unwrap_err();
        assert!(err.to_string().contains("mapping"));
        assert_eq!(integral.claims[0].remaining_fen, ExactRatio::integer(75));
        assert_eq!(integral.securities[0].property[0].end, 10);
    }
}

fn secured_claim(id: &str, cap: u128, received: u128) -> W15K3bClaimV15 {
    let mut row = ordinary_claim(id, id, 100);
    row.priority = W15K3bPriorityV15::Secured;
    row.collateral_fen = ExactRatio::integer(cap);
    row.security_receipts_fen = ExactRatio::integer(received);
    row.estate_receipts_fen = ExactRatio::integer(received);
    row.cash_satisfied_fen = ExactRatio::integer(received);
    row.remaining_fen = ExactRatio::integer(100 - received);
    row
}

fn ranked_estate(claims: Vec<W15K3bClaimV15>, cash: u128) -> W15K3bConfigV15 {
    registered_config(W15K3bStateV15 {
        claims,
        domain_cash_fen: BTreeMap::from([(W15K3bDomainV15::ParentEstate("parent".into()), cash)]),
        ..Default::default()
    })
}

#[test]
fn w15_redeem_remaining_pledge_only_then_pay_ordinary_deficiency() {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    for prior in [0, 20] {
        let mut cfg = ranked_estate(vec![secured_claim("a", 30, prior)], 100 - prior);
        let redeem = |fen| {
            step(
                &cfg,
                N::PledgeRedemption,
                9,
                "a",
                A::RedeemPledge {
                    claim_id: "a".into(),
                    fen,
                },
            )
        };
        for wrong in [29 - prior, 31 - prior] {
            assert!(redeem(wrong).is_err());
        }
        let redeemed = redeem(30 - prior).unwrap();
        assert_eq!(
            redeemed.claims[0].security_receipts_fen,
            ExactRatio::integer(30)
        );
        assert_eq!(redeemed.claims[0].priority, W15K3bPriorityV15::Ordinary);
        assert!(redeemed.released_pledges.contains("a"));
        cfg.initial = redeemed;
        let paid = step(
            &cfg,
            N::Ordinary,
            10,
            "administrator",
            A::PayRank {
                claim_id: "a".into(),
                fen: 70,
            },
        )
        .unwrap();
        assert_eq!(
            paid.claims[0].security_receipts_fen,
            ExactRatio::integer(30)
        );
        assert_eq!(paid.claims[0].estate_receipts_fen, ExactRatio::integer(100));
        assert_eq!(paid.claims[0].remaining_fen, ExactRatio::integer(0));
    }
}

#[test]
fn w15_secured_rank_caps_and_deficiency_cutoffs_use_outstanding_security() {
    let mut stale = ranked_estate(vec![secured_claim("a", 30, 20)], 10);
    stale.initial.claims[0].security_receipts_fen = ExactRatio::integer(29);
    assert!(ccb::validate_w15_k3b(&stale, &stale.initial).is_err());
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    for prior in [0, 20] {
        let cap = 30 - prior;
        let total = cap + 50;
        for cash in [
            1,
            cap - 1,
            cap,
            cap + 1,
            49,
            50,
            51,
            total - 1,
            total,
            total + 1,
        ] {
            let cfg = ranked_estate(
                vec![secured_claim("a", 30, prior), secured_claim("b", 50, 0)],
                cash,
            );
            let budget = cash.min(total);
            // Two rows round to nearest. The one-fen tie goes to the first ID.
            let a = (budget * cap + total / 2) / total;
            let b = budget - a;
            let (id, fen) = if a > 0 { ("a", a) } else { ("b", b) };
            let out = step(
                &cfg,
                N::Secured,
                9,
                "administrator",
                A::PayRank {
                    claim_id: id.into(),
                    fen,
                },
            )
            .unwrap();
            assert_eq!(
                audit_w15_conservation(&cfg.initial, &out)
                    .unwrap()
                    .0
                    .numerator,
                0
            );
            for (row, paid, limit) in [(&out.claims[0], prior + a, 30), (&out.claims[1], b, 50)] {
                assert_eq!(row.security_receipts_fen, ExactRatio::integer(paid));
                assert_eq!(row.remaining_fen, ExactRatio::integer(100 - paid));
                assert_eq!(row.priority == W15K3bPriorityV15::Ordinary, paid == limit);
            }
        }
    }
}

#[test]
fn w15_specific_rank_nodes_cannot_bypass_the_settlement_or_terminal_clock() {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    use W15K3bPriorityV15 as P;
    for (kind, priority) in [
        (N::Waterfall, P::Ordinary),
        (N::BankruptcyExpense, P::BankruptcyExpense),
        (N::Secured, P::Secured),
        (N::Employee, P::Employee),
        (N::TaxSocial, P::TaxSocial),
        (N::Ordinary, P::Ordinary),
        (N::EquityResidual, P::EquityResidual),
    ] {
        let mut row = secured_claim("a", 100, 0);
        row.priority = priority;
        let mut cfg = ranked_estate(vec![row], 100);
        let pay = |cfg: &W15K3bConfigV15, day| {
            step(
                cfg,
                kind,
                day,
                "administrator",
                A::PayRank {
                    claim_id: "a".into(),
                    fen: 100,
                },
            )
        };
        assert!(pay(&cfg, 6).is_err(), "{kind:?}");
        pay(&cfg, 9).unwrap();
        cfg.initial = step(&cfg, N::Terminal, 8, "administrator", A::Finish).unwrap();
        assert!(pay(&cfg, 9).is_err(), "{kind:?}");
    }
}

#[test]
fn w15_vote_excludes_retired_claims_and_retains_exact_two_thirds() {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    use W15K3bPriorityV15 as P;
    let vote = |class, admitted_fen| A::Vote {
        plan_id: "p".into(),
        class,
        attends: true,
        yes: true,
        admitted_fen,
    };
    let mut retired = ordinary_claim("gone", "gone", 100);
    retired.discharged_fen = ExactRatio::integer(100);
    retired.remaining_fen = ExactRatio::integer(0);
    let cfg = ranked_estate(vec![retired, ordinary_claim("live", "live", 100)], 100);
    assert!(
        step(
            &cfg,
            N::PlanVote,
            7,
            "gone",
            vote(P::Ordinary, ExactRatio::integer(100))
        )
        .is_err()
    );
    let mut stale = cfg.clone();
    stale.initial.plan_ballots.insert(
        ("p".into(), P::Ordinary, actor("gone")),
        (true, true, ExactRatio::integer(100)),
    );
    assert!(
        step(
            &stale,
            N::CourtConfirmation,
            8,
            "court",
            A::ConfirmPlan {
                plan_id: "p".into()
            },
        )
        .is_err()
    );

    let n = 10u128.pow(27) + 1;
    let d = 10u128.pow(26) + 3;
    let mut cfg = ranked_estate(
        vec![ordinary_claim("a", "a", 1), ordinary_claim("b", "b", 1)],
        0,
    );
    for (row, v) in cfg.initial.claims.iter_mut().zip([2 * n, n]) {
        let unit = ExactRatio::new(v, d).unwrap();
        row.admitted_fen = unit.clone();
        row.estate_participation_basis_fen = unit.clone();
        row.remaining_fen = unit;
    }
    cfg.initial = step(
        &cfg,
        N::PlanVote,
        7,
        "a",
        vote(P::Ordinary, ExactRatio::new(2 * n, d).unwrap()),
    )
    .unwrap();
    step(
        &cfg,
        N::CourtConfirmation,
        8,
        "court",
        A::ConfirmPlan {
            plan_id: "p".into(),
        },
    )
    .unwrap();

    let mut cfg = ranked_estate(vec![secured_claim("a", 30, 0)], 100);
    cfg.initial = step(
        &cfg,
        N::PlanVote,
        7,
        "a",
        vote(P::Secured, ExactRatio::integer(100)),
    )
    .unwrap();
    cfg.initial = step(
        &cfg,
        N::CourtConfirmation,
        8,
        "court",
        A::ConfirmPlan {
            plan_id: "p".into(),
        },
    )
    .unwrap();
    let out = step(
        &cfg,
        N::Secured,
        9,
        "administrator",
        A::PayRank {
            claim_id: "a".into(),
            fen: 30,
        },
    )
    .unwrap();
    assert_eq!(out.claims[0].priority, P::Ordinary);
    assert_eq!(out.plan_ballots, cfg.initial.plan_ballots);
}

#[test]
fn w15_consolidation_selects_only_the_effective_order_for_the_evidence() {
    let mut cfg = ranked_estate(vec![], 0);
    configure_consolidation(&mut cfg);
    let mut stale = cfg.consolidation_orders["order"].clone();
    stale.effective = false;
    stale.order_id = "earlier".into();
    cfg.consolidation_orders
        .insert(stale.order_id.clone(), stale);
    let choose = |config: &W15K3bConfigV15| {
        step(
            config,
            W15K3bNodeKindV15::Acceptance,
            2,
            "court",
            W15K3bActionV15::ChooseConsolidate {
                evidence_id: "consolidation-proof".into(),
            },
        )
    };
    assert_eq!(
        choose(&cfg)
            .unwrap()
            .active_consolidation_order_id
            .as_deref(),
        Some("order")
    );
    cfg.consolidation_orders
        .get_mut("earlier")
        .unwrap()
        .effective = true;
    assert!(choose(&cfg).is_err());
}

#[test]
fn w16_separate_estate_priority_does_not_block_subsidiary() {
    let mut senior = ordinary_claim("employee", "worker", 1);
    senior.priority = W15K3bPriorityV15::Employee;
    let mut ordinary = ordinary_claim("sub-debt", "lender", 100);
    ordinary.debtor = W15K3bDomainV15::SubsidiaryEstate("subsidiary".into());
    let cfg = registered_config(W15K3bStateV15 {
        claims: vec![senior, ordinary],
        domain_cash_fen: BTreeMap::from([(
            W15K3bDomainV15::SubsidiaryEstate("subsidiary".into()),
            100,
        )]),
        ..Default::default()
    });
    let out = step(
        &cfg,
        W15K3bNodeKindV15::Waterfall,
        9,
        "administrator",
        W15K3bActionV15::PayRank {
            claim_id: "sub-debt".into(),
            fen: 100,
        },
    )
    .unwrap();
    assert_eq!(out.claims[0].remaining_fen, ExactRatio::integer(1));
    assert_eq!(out.claims[1].remaining_fen, ExactRatio::integer(0));
}
#[test]
fn w16_complete_pari_passu_rank_is_atomic() {
    let cfg = registered_config(W15K3bStateV15 {
        claims: vec![ordinary_claim("a", "a", 100), ordinary_claim("b", "b", 100)],
        domain_cash_fen: BTreeMap::from([(W15K3bDomainV15::ParentEstate("parent".into()), 100)]),
        ..Default::default()
    });
    assert!(
        step(
            &cfg,
            W15K3bNodeKindV15::Waterfall,
            9,
            "administrator",
            W15K3bActionV15::PayRank {
                claim_id: "a".into(),
                fen: 100
            }
        )
        .is_err()
    );
    let out = step(
        &cfg,
        W15K3bNodeKindV15::Waterfall,
        9,
        "administrator",
        W15K3bActionV15::PayRank {
            claim_id: "a".into(),
            fen: 50,
        },
    )
    .unwrap();
    assert_eq!(
        out.claims
            .iter()
            .map(|c| c.cash_satisfied_fen.floor().unwrap())
            .collect::<Vec<_>>(),
        vec![50, 50]
    );
    assert_eq!(
        audit_w15_conservation(&cfg.initial, &out)
            .unwrap()
            .0
            .numerator,
        0
    );
}
#[test]
fn w16_consolidation_eliminates_both_internal_debts_and_pools_only_estates() {
    let mut debit = ordinary_claim("debit", "subsidiary", 100);
    debit.intercompany_pair_id = Some("pair".into());
    let mut credit = ordinary_claim("credit", "parent", 70);
    credit.debtor = W15K3bDomainV15::SubsidiaryEstate("subsidiary".into());
    credit.intercompany_pair_id = Some("pair".into());
    let initial = W15K3bStateV15 {
        claims: vec![debit, credit, ordinary_claim("external", "lender", 100)],
        domain_cash_fen: BTreeMap::from([
            (W15K3bDomainV15::ParentEstate("parent".into()), 0),
            (W15K3bDomainV15::SubsidiaryEstate("subsidiary".into()), 100),
        ]),
        intercompany: vec![ccb::W15K3bIntercompanyProofV15 {
            pair_id: "pair".into(),
            debit_claim_id: "debit".into(),
            credit_claim_id: "credit".into(),
            admitted_debit_fen: ExactRatio::integer(100),
            admitted_credit_fen: ExactRatio::integer(70),
            extinguished_fen: ExactRatio::integer(0),
        }],
        ..Default::default()
    };
    let root = node(
        2,
        W15K3bNodeKindV15::Acceptance,
        vec![stage(
            "court",
            "consolidate",
            W15K3bActionV15::ChooseConsolidate {
                evidence_id: "evidence".into(),
            },
        )],
        0,
    );
    let mut cfg = config(
        initial,
        vec![root.clone()],
        BTreeSet::from(["evidence".into()]),
        BTreeMap::new(),
    );
    let order = ccb::issue_w15_consolidation_order_v15(
        &cfg,
        "order".into(),
        "evidence".into(),
        W15K3bConsolidationFactorsV15 {
            durable_commingling: true,
            abuse_or_evasion: true,
            unfair_or_impossible_separate_case: true,
            materially_better_collective_recovery: true,
        },
    )
    .unwrap();
    cfg.consolidation_orders.insert("order".into(), order);
    let selected = advance_w15_k3b(
        &cfg,
        &cfg.initial,
        &root,
        &BTreeMap::from([(
            actor("court"),
            W15K3bActionV15::ChooseConsolidate {
                evidence_id: "evidence".into(),
            },
        )]),
    )
    .unwrap();
    assert_eq!(selected.claims[0].remaining_fen, ExactRatio::integer(0));
    assert_eq!(selected.claims[1].remaining_fen, ExactRatio::integer(0));
    let action = W15K3bActionV15::PayRank {
        claim_id: "external".into(),
        fen: 100,
    };
    let payment = node(
        9,
        W15K3bNodeKindV15::Waterfall,
        vec![stage("administrator", "pay", action.clone())],
        0,
    );
    let paid = advance_w15_k3b(
        &cfg,
        &selected,
        &payment,
        &BTreeMap::from([(actor("administrator"), action)]),
    )
    .unwrap();
    assert_eq!(paid.claims[2].remaining_fen, ExactRatio::integer(0));
    for outside in [
        W15K3bDomainV15::SubsidiaryEstate("other".into()),
        W15K3bDomainV15::ParentEstate("trust-account-1".into()),
    ] {
        let mut bad = selected.clone();
        bad.domain_cash_fen = BTreeMap::from([(outside, 100)]);
        assert!(ccb::validate_w15_k3b(&cfg, &bad).is_err());
    }
}
#[test]
fn w16_trust_metric_cannot_hide_a_transfer_in_global_cash() {
    let before = W15K3bStateV15 {
        domain_cash_fen: BTreeMap::from([
            (W15K3bDomainV15::EbTrust("trust".into()), 10),
            (W15K3bDomainV15::ParentEstate("parent".into()), 0),
        ]),
        ..Default::default()
    };
    let mut after = before.clone();
    *after
        .domain_cash_fen
        .get_mut(&W15K3bDomainV15::EbTrust("trust".into()))
        .unwrap() = 0;
    *after
        .domain_cash_fen
        .get_mut(&W15K3bDomainV15::ParentEstate("parent".into()))
        .unwrap() = 10;
    let (cash, trust, _, _) = audit_w15_conservation(&before, &after).unwrap();
    assert_eq!(cash.numerator, 0);
    assert_eq!(
        trust,
        ExactValueV11::from_fen(0)
            .unwrap()
            .checked_sub(&ExactValueV11::from_fen(10).unwrap())
            .unwrap()
    );
}

#[test]
fn w16_legacy_deviation_report_compares_full_certificate_content() {
    let cfg = registered_config(W15K3bStateV15::default());
    let solved = solve_w15_k3b_game_v15(&cfg).unwrap();
    let report = ccb::verify_w15_k3b_deviation_v15(&cfg, &solved.policy).unwrap();
    let mut other = report.clone();
    other.certificate.actors[0].actor = actor("changed-owner");
    assert_ne!(report, other);
    let mut other = report.clone();
    other.certificate.scope = CertificateScopeV11::Root;
    assert_ne!(report, other);
    let mut other = report.clone();
    other.certificate.epsilon_equilibrium = None;
    assert_ne!(report, other);
}

#[test]
fn w15_recourse_uses_the_same_session_and_rank_as_estate_distribution() {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    let mut cfg = authorization_fixture();
    cfg.initial.claims.pop(); // no senior pledge
    cfg.initial.guarantees[0].paid_fen = ExactRatio::integer(20);
    cfg.initial
        .domain_cash_fen
        .insert(W15K3bDomainV15::ParentEstate("parent".into()), 15);
    let exercise = |cfg: &W15K3bConfigV15, day, fen| {
        step(
            cfg,
            N::Claims,
            day,
            "guarantor",
            A::ExerciseRecourse {
                recourse_claim_id: "recourse".into(),
                fen,
            },
        )
    };
    let rank = |cfg: &W15K3bConfigV15, id: &str, fen| {
        step(
            cfg,
            N::Waterfall,
            9,
            "administrator",
            A::PayRank {
                claim_id: id.into(),
                fen,
            },
        )
    };
    let perform = |cfg: &W15K3bConfigV15| {
        step(
            cfg,
            N::Performance,
            9,
            "administrator",
            A::Perform {
                obligation_id: "recourse".into(),
                fen: 15,
            },
        )
    };
    // A noncash proof may be heard on Saturday. Substitution cannot precede
    // the original creditor even when the administrator posts the payment.
    step(
        &cfg,
        N::Claims,
        6,
        "beneficiary",
        A::ProveGuarantee {
            claim_id: "principal".into(),
            fen: ExactRatio::integer(20),
        },
    )
    .unwrap();
    assert!(exercise(&cfg, 9, 10).is_err());
    assert!(perform(&cfg).is_err());
    let mut separate = cfg.clone();
    separate.initial.claims[1].debtor = W15K3bDomainV15::SubsidiaryEstate("subsidiary".into());
    assert!(rank(&separate, "recourse", 10).is_err());
    assert!(rank(&separate, "ordinary", 5).is_err());

    let principal = &mut cfg.initial.claims[1];
    principal.remaining_fen = ExactRatio::integer(0);
    principal.cash_satisfied_fen = ExactRatio::integer(100);
    principal.estate_receipts_fen = ExactRatio::integer(100);
    assert!(exercise(&cfg, 6, 10).is_err());
    assert!(exercise(&cfg, 9, 0).is_err());
    assert!(exercise(&cfg, 9, 15).is_err());
    // Claims of 10 and 20 share the available 15 in the same proportion.
    let paid = exercise(&cfg, 9, 10).unwrap();
    assert_eq!(paid, rank(&cfg, "ordinary", 5).unwrap());
    assert_eq!(paid, rank(&cfg, "recourse", 10).unwrap());
    assert_eq!(paid.claims[0].remaining_fen, ExactRatio::integer(5));
    assert_eq!(paid.claims[2].remaining_fen, ExactRatio::integer(10));
    // An approved installment keeps its contractual amount.
    let installment = perform(&cfg).unwrap();
    assert_eq!(installment.claims[0].remaining_fen, ExactRatio::integer(10));
    assert_eq!(installment.claims[2].remaining_fen, ExactRatio::integer(5));
}
