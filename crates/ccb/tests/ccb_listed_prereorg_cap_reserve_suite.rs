use ccb::*;
use std::collections::{BTreeMap, BTreeSet};
fn a(s: &str) -> ActorIdV11 {
    ActorIdV11(s.into())
}
fn ac(s: &str) -> ListedReorgAccountIdV16 {
    ListedReorgAccountIdV16(s.into())
}
fn sec() -> ListedReorgSecurityIdV16 {
    ListedReorgSecurityIdV16("stock".into())
}
fn pid() -> ListedReorgPlanIdV16 {
    ListedReorgPlanIdV16("plan".into())
}
fn debtor() -> ListedReorgDebtorIdV16 {
    ListedReorgDebtorIdV16("debtor".into())
}
fn q(n: u128) -> ExactRatio {
    ExactRatio::integer(n)
}
fn r(n: u128, d: u128) -> ExactRatio {
    ExactRatio::new(n, d).unwrap()
}
fn at(phase: u32) -> InstitutionalInstant {
    InstitutionalInstant {
        date: Date::from_ymd(2024, 1, 2).unwrap(),
        phase: phase.try_into().unwrap(),
        sequence: 0,
    }
}
fn cap() -> ListedReorgCapitalizationV16 {
    ListedReorgCapitalizationV16 {
        id: "cap".into(),
        security: sec(),
        pre_mint_shares: 1000,
        audited_reserve_fen: q(150000),
        par_fen_per_share: q(100),
        paid_in_capital_fen: q(100000),
        debt_shares: 600,
        investor_shares: 600,
        gratuitous_shares: 300,
        reserved_shares: 0,
        audit_report_id: "audit".into(),
        at: at(0),
        suspense_account: ac("estate"),
    }
}
fn ex() -> ListedReorgExRightsV16 {
    ListedReorgExRightsV16 {
        capitalization_id: "cap".into(),
        previous_close_fen: q(1000),
        dividend_per_old_share_fen: q(0),
        actual_debt_offset_fen: q(480000),
        actual_issuer_subscription_fen: q(180000),
        tick_fen: q(1),
        rounding: ListedReorgTickRoundingV16::NearestHalfUp,
        disclosed_no_adjustment: false,
        no_adjustment_price_basis_fen: None,
        disclosure_source: "disclosure".into(),
        adviser_opinion_source: "opinion".into(),
    }
}
fn control() -> ListedReorgControlV16 {
    ListedReorgControlV16 {
        controls_after: false,
        concert_with_controller: false,
        control_unchanged: false,
        no_controller_after: false,
        largest_shareholder: false,
        post_holding_fraction: r(1, 10),
        prohibited_control_vehicle: false,
    }
}
fn fixture() -> W16K3bConfigV16 {
    let accounts = vec![
        ListedReorgAccountV16 {
            id: ac("estate"),
            owner: a("issuer"),
            domain: ListedReorgDomainV16::Estate(debtor()),
            opening_whole_fen: 100,
        },
        ListedReorgAccountV16 {
            id: ac("holder"),
            owner: a("holder"),
            domain: ListedReorgDomainV16::Actor(a("holder")),
            opening_whole_fen: 10,
        },
        ListedReorgAccountV16 {
            id: ac("guarantor"),
            owner: a("guarantor"),
            domain: ListedReorgDomainV16::Actor(a("guarantor")),
            opening_whole_fen: 100,
        },
    ];
    W16K3bConfigV16 {
        case_id: "case".into(),
        debtor: debtor(),
        venue: Venue::Sse,
        calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
        court: a("court"),
        administrator: a("admin"),
        debtor_account: ac("estate"),
        prereorg_instrument: "local procedure".into(),
        linkage_instrument: "paragraph 115".into(),
        disclosures: vec![],
        clearances: vec![],
        plans: vec![],
        investors: vec![],
        acceptance_debts: vec![],
        cb_clocks: vec![],
        obligations: vec![],
        trusts: vec![],
        collateral: vec![],
        enforcement: vec![],
        opening: ListedReorgOpeningV16 {
            at: at(0),
            accounts,
            roots: vec![],
            property: vec![],
            guarantees: vec![],
            consents: vec![],
            bond_issued_units: BTreeMap::new(),
            bond_retired_units: BTreeMap::new(),
            outstanding_fractional_claims: BTreeMap::new(),
        },
        utility_owner_weights: BTreeMap::new(),
        limits: ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: q(5),
            max_histories: 64,
            max_action_evaluations: 128,
            max_depth: 32,
        },
        max_actions_per_stage: 4,
    }
}
fn node(phase: u32) -> ListedReorgNodeV16 {
    ListedReorgNodeV16 {
        index: phase as usize,
        at: at(phase),
        cash_open: true,
        securities_open: true,
        events: vec![],
        stages: vec![],
        successors: vec![],
        pools: vec![],
        security_prices_fen: BTreeMap::new(),
        total_equity_fen: BTreeMap::new(),
        exact_continuation_fen: None,
    }
}
fn step(
    c: &W16K3bConfigV16,
    s: &W16K3bStateV16,
    phase: u32,
    actor: &str,
    action: ListedReorgActionV16,
) -> Result<W16K3bStateV16, CbPricingError> {
    let mut n = node(phase);
    n.stages.push(ListedReorgStageV16 {
        actor: a(actor),
        actions: vec![("do".into(), action)],
    });
    advance_listed_prereorg_v16(
        c,
        s,
        &n,
        &[ListedReorgChoiceV16 {
            stage: 0,
            action_id: "do".into(),
        }],
    )
    .map(|t| {
        assert_eq!(t.currency_residual.numerator, 0);
        assert!(t.share_residual.values().all(|x| *x == 0));
        t.state
    })
}
fn empty_plan(c: &mut W16K3bConfigV16) {
    c.opening.property.push(ListedReorgPropertyV16 {
        security: sec(),
        interval: EbPropertyIntervalV10 {
            lot_id: "old".into(),
            start: 0,
            end: 1000,
        },
        account: ac("holder"),
        domain: ListedReorgDomainV16::Actor(a("holder")),
        registered_at: at(0),
        transferable_from: at(0).date,
        lockup: None,
    });
    let mut capital = cap();
    capital.debt_shares = 0;
    capital.investor_shares = 0;
    capital.gratuitous_shares = 1500;
    let mut rights = ex();
    rights.actual_debt_offset_fen = q(0);
    rights.actual_issuer_subscription_fen = q(0);
    c.plans.push(ListedReorgPlanV16 {
        id: pid(),
        disclosure_id: "d".into(),
        treatments: vec![],
        investors: vec![],
        cb_settlements: vec![],
        capitalization: capital,
        ex_rights: rights,
        voting_register: vec![],
        protections: vec![],
        second_vote_or_refusal_source: None,
        failed_group_retry_sources: BTreeMap::new(),
        minimum_supporting_groups: 0,
        feasible_operations_source: "feasible".into(),
        fair_equity_adjustment_source: "fair".into(),
        required_completion_conditions: BTreeSet::new(),
    });
    c.disclosures.push(ListedReorgDisclosureV16 {
        id: "d".into(),
        plan: pid(),
        available_at: at(0),
        notified_parties: BTreeSet::from([a("holder")]),
        complete_and_accurate: true,
        material_information_id: "terms".into(),
        source: "public".into(),
    });
    for (id, kind) in [
        ("csrc", ListedReorgClearanceKindV16::CsrcOpinion),
        ("spc", ListedReorgClearanceKindV16::SpcHierarchicalReview),
    ] {
        c.clearances.push(ListedReorgClearanceV16 {
            id: id.into(),
            kind,
            case_id: "case".into(),
            debtor: debtor(),
            covered_plans: BTreeSet::from([pid()]),
            material_scope: "plan".into(),
            status: ListedReorgClearanceStatusV16::Positive,
            effective_at: at(0),
            through: None,
            required_conditions: BTreeSet::new(),
            authority_source: "authority".into(),
        });
    }
}
fn selected(c: &W16K3bConfigV16) -> W16K3bStateV16 {
    let s = initialize_listed_prereorg_v16(c).unwrap();
    let mut n = node(0);
    n.events.push(ListedReorgPublicEventV16::PublishDisclosure {
        disclosure_id: "d".into(),
    });
    for i in &c.investors {
        n.stages.push(ListedReorgStageV16 {
            actor: i.actor.clone(),
            actions: vec![(
                "submit".into(),
                ListedReorgActionV16::SubmitOffer {
                    offer_id: i.offer_id.clone(),
                },
            )],
        });
    }
    n.stages.push(ListedReorgStageV16 {
        actor: a("admin"),
        actions: vec![(
            "select".into(),
            ListedReorgActionV16::SelectPlan { plan: pid() },
        )],
    });
    let choices = n
        .stages
        .iter()
        .enumerate()
        .map(|(stage, m)| ListedReorgChoiceV16 {
            stage,
            action_id: m.actions[0].0.clone(),
        })
        .collect::<Vec<_>>();
    advance_listed_prereorg_v16(c, &s, &n, &choices)
        .unwrap()
        .state
}
fn acceptance() -> ListedReorgNodeV16 {
    let mut n = node(1);
    n.events = vec![
        ListedReorgPublicEventV16::Clearance {
            record_id: "csrc".into(),
        },
        ListedReorgPublicEventV16::Clearance {
            record_id: "spc".into(),
        },
        ListedReorgPublicEventV16::Acceptance {
            at: at(1),
            plan: pid(),
            csrc_opinion: "csrc".into(),
            spc_review: "spc".into(),
            authority: "court".into(),
        },
    ];
    n
}
#[test]
fn exact_cap_and_ex_rights_fixture() {
    let c = cap();
    assert_eq!(listed_reorg_mint_cap_v16(&c).unwrap(), 1500);
    let x = listed_reorg_ex_rights_v16(&c, &ex()).unwrap();
    assert_eq!(x.raw_fen_per_share, q(664));
    assert_eq!(x.rounding_delta_fen_per_share.numerator, 0);
    let mut bad = c.clone();
    bad.reserved_shares = 1;
    assert!(listed_reorg_mint_cap_v16(&bad).is_err());
    bad = c.clone();
    bad.audited_reserve_fen = q(149999);
    assert!(listed_reorg_mint_cap_v16(&bad).is_err());
    bad = c;
    bad.par_fen_per_share = q(0);
    assert!(listed_reorg_mint_cap_v16(&bad).is_err());
}
#[test]
fn odd_cap_and_tick_rounding() {
    let mut c = cap();
    c.pre_mint_shares = 3;
    c.debt_shares = 0;
    c.investor_shares = 0;
    c.gratuitous_shares = 4;
    assert_eq!(listed_reorg_mint_cap_v16(&c).unwrap(), 4);
    let mut x = ex();
    x.actual_debt_offset_fen = q(0);
    x.actual_issuer_subscription_fen = q(0);
    x.tick_fen = q(1);
    x.rounding = ListedReorgTickRoundingV16::Floor;
    let result = listed_reorg_ex_rights_v16(&c, &x).unwrap();
    assert_eq!(result.raw_fen_per_share, r(3000, 7));
    assert_eq!(result.published_fen_per_share, q(428));
    assert_eq!(
        result.rounding_delta_fen_per_share,
        ExactValueV11::new(-4, 7).unwrap()
    );
    x.disclosed_no_adjustment = true;
    x.no_adjustment_price_basis_fen = Some(q(1000));
    assert!(listed_reorg_ex_rights_v16(&c, &x).is_err());
}
#[test]
fn exact_tier_cash_appraisal_and_tail() {
    let t = ListedReorgCbSettlementV16 {
        creditor: a("holder"),
        root_ids: BTreeSet::from([ListedReorgRootIdV16("r".into())]),
        admitted_fen: q(13),
        cash_bands: vec![
            ListedReorgCashBandV16 {
                cumulative_debt_through_fen: Some(q(3)),
                cash_fraction: q(1),
            },
            ListedReorgCashBandV16 {
                cumulative_debt_through_fen: None,
                cash_fraction: q(0),
            },
        ],
        debt_offset_fen_per_share: r(7, 3),
    };
    let v = quote_listed_reorg_cb_settlement_v16(&t).unwrap();
    assert_eq!(
        (
            v.cash_fen,
            v.shares,
            v.share_credit_fen,
            v.residual_claim_fen,
            v.unissued_beneficial_share_fraction
        ),
        (q(3), 4, r(28, 3), r(2, 3), r(2, 7))
    );
}
#[test]
fn hard_caps_and_authorized_balanced_rounding_are_distinct() {
    let demands = BTreeMap::from([("a".into(), r(3, 2)), ("b".into(), r(3, 2))]);
    let (hard, diagnostic) = allocate_w15_rank_v15(3, &demands).unwrap();
    assert_eq!(hard.values().sum::<u128>(), 2);
    assert_eq!(diagnostic["a"], ExactValueV11::new(1, 2).unwrap());
    let (balanced, delta) = listed_reorg_balanced_allocation_v16(3, &demands).unwrap();
    assert_eq!((balanced["a"], balanced["b"]), (2, 1));
    assert_eq!(delta["a"], ExactValueV11::new(-1, 2).unwrap());
    assert_eq!(delta["b"], ExactValueV11::new(1, 2).unwrap());
}
#[test]
fn zero_cash_rounding_row_and_overflow_free_order() {
    let d = BTreeMap::from([("a".into(), q(1)), ("b".into(), q(1))]);
    let (p, r) = listed_reorg_balanced_allocation_v16(1, &d).unwrap();
    assert_eq!(p["b"], 0);
    assert_eq!(r["b"], ExactValueV11::new(1, 2).unwrap());
    let big = 1u128 << 100;
    let d = BTreeMap::from([("a".into(), q(big)), ("b".into(), q(big))]);
    let (p, _) = allocate_w15_rank_v15(big + 1, &d).unwrap();
    assert_eq!(p.values().sum::<u128>(), big + 1);
}
#[test]
fn actor_union_and_exact_certificate_equality() {
    let c = fixture();
    let s = initialize_listed_prereorg_v16(&c).unwrap();
    let mut n = node(0);
    n.stages.push(ListedReorgStageV16 {
        actor: a("passive-controller"),
        actions: vec![("wait".into(), ListedReorgActionV16::Wait)],
    });
    let solved = solve_listed_prereorg_game_v16(&c, &s, &[n.clone()]).unwrap();
    let cert = solved.certificate.as_ref().unwrap();
    assert_eq!(cert.scope, CertificateScopeV11::RootAndEveryFeasibleSubgame);
    assert_eq!(cert.actors.len(), 6);
    let report = verify_listed_prereorg_deviation_v16(&c, &s, &[n], &solved.policy).unwrap();
    assert_eq!(report.max_unilateral_deviation_fen, Some(q(0)));
    let mut changed = report.clone();
    changed.certificate.actors[0].actor = a("different");
    assert_ne!(report, changed);
}
#[test]
fn direct_history_matches_exact_continuation_key() {
    let c = fixture();
    let s = initialize_listed_prereorg_v16(&c).unwrap();
    let mut n = node(0);
    n.stages.push(ListedReorgStageV16 {
        actor: a("admin"),
        actions: vec![("w".into(), ListedReorgActionV16::Wait)],
    });
    let direct = advance_listed_prereorg_v16(
        &c,
        &s,
        &n,
        &[ListedReorgChoiceV16 {
            stage: 0,
            action_id: "w".into(),
        }],
    )
    .unwrap()
    .state;
    assert_eq!(direct.history().len(), 2);
    let values = BTreeMap::from([(a("court"), ExactValueV11::from_fen(0).unwrap())]);
    n.exact_continuation_fen = Some(BTreeMap::from([(direct.history().clone(), values)]));
    assert!(solve_listed_prereorg_game_v16(&c, &s, &[n]).is_err());
}
#[test]
fn duplicate_missing_or_extraneous_choices_rejected() {
    let c = fixture();
    let s = initialize_listed_prereorg_v16(&c).unwrap();
    let mut n = node(0);
    for _ in 0..2 {
        n.stages.push(ListedReorgStageV16 {
            actor: a("admin"),
            actions: vec![("w".into(), ListedReorgActionV16::Wait)],
        });
    }
    assert!(advance_listed_prereorg_v16(&c, &s, &n, &[]).is_err());
    let good = vec![
        ListedReorgChoiceV16 {
            stage: 0,
            action_id: "w".into(),
        },
        ListedReorgChoiceV16 {
            stage: 1,
            action_id: "w".into(),
        },
    ];
    assert!(advance_listed_prereorg_v16(&c, &s, &n, &good).is_ok());
    let bad = vec![good[0].clone(), good[0].clone()];
    assert!(advance_listed_prereorg_v16(&c, &s, &n, &bad).is_err());
}
#[test]
fn dual_clearance_is_active_case_specific_and_one_shot() {
    let mut c = fixture();
    empty_plan(&mut c);
    let s = selected(&c);
    let n = acceptance();
    let accepted = advance_listed_prereorg_v16(&c, &s, &n, &[]).unwrap().state;
    assert_eq!(accepted.snapshot().phase, ListedReorgPhaseV16::Accepted);
    let mut missing = n.clone();
    missing.events.remove(1);
    assert!(advance_listed_prereorg_v16(&c, &s, &missing, &[]).is_err());
    let mut wrong = c.clone();
    wrong.clearances[1].material_scope = "other".into();
    assert!(advance_listed_prereorg_v16(&wrong, &s, &n, &[]).is_err());
    wrong = c;
    wrong.clearances[1].status = ListedReorgClearanceStatusV16::Conditional;
    wrong.clearances[1]
        .required_conditions
        .insert("unmet".into());
    assert!(advance_listed_prereorg_v16(&wrong, &s, &n, &[]).is_err());
}
fn approved_without_vote(c: &W16K3bConfigV16) -> W16K3bStateV16 {
    let s = selected(c);
    let s = advance_listed_prereorg_v16(c, &s, &acceptance(), &[])
        .unwrap()
        .state;
    let mut n = node(2);
    n.events.push(ListedReorgPublicEventV16::Approval {
        at: at(2),
        plan: pid(),
        cramdown: false,
        authority: "court".into(),
    });
    advance_listed_prereorg_v16(c, &s, &n, &[]).unwrap().state
}
#[test]
fn mint_changes_capital_and_title_never_cash_and_cannot_repeat() {
    let mut c = fixture();
    empty_plan(&mut c);
    let s = approved_without_vote(&c);
    let minted = step(
        &c,
        &s,
        3,
        "admin",
        ListedReorgActionV16::Capitalize {
            capitalization_id: "cap".into(),
        },
    )
    .unwrap();
    assert_eq!(minted.snapshot().cash_fen, s.snapshot().cash_fen);
    assert_eq!(minted.snapshot().reserve_fen, q(0));
    assert_eq!(minted.snapshot().paid_in_capital_fen, q(250000));
    assert_eq!(minted.snapshot().minted_shares[&sec()], 1500);
    assert!(
        step(
            &c,
            &minted,
            4,
            "admin",
            ListedReorgActionV16::Capitalize {
                capitalization_id: "cap".into()
            }
        )
        .is_err()
    );
}
#[test]
fn integer_overflow_or_unbacked_bond_units_rejected() {
    let mut c = cap();
    c.pre_mint_shares = u64::MAX;
    c.audited_reserve_fen = q(u128::MAX);
    c.par_fen_per_share = q(1);
    assert!(listed_reorg_mint_cap_v16(&c).is_err());
    let mut cfg = fixture();
    cfg.opening.bond_issued_units.insert(sec(), 1);
    assert!(initialize_listed_prereorg_v16(&cfg).is_err());
}

#[test]
fn control_and_contract_lockups_use_separate_start_events() {
    let calendar = ChinaExchangeCalendar::sse_2012_2026().unwrap();
    let mut t = ListedReorgLockupV16 {
        owner: a("investor"),
        security: sec(),
        original_shares: false,
        is_reorg_investor: true,
        approval_at: InstitutionalInstant {
            date: Date::from_ymd(2022, 1, 4).unwrap(),
            phase: 0,
            sequence: 0,
        },
        acquired_at: InstitutionalInstant {
            date: Date::from_ymd(2022, 2, 8).unwrap(),
            phase: 0,
            sequence: 0,
        },
        control: control(),
        commercial_role: ListedReorgInvestorRoleV16::Financial,
        contractual_months: 0,
        inclusive_last_day: true,
    };
    assert_eq!(
        listed_reorg_lockup_v16(&t, &calendar)
            .unwrap()
            .required_months,
        12
    );
    t.control.controls_after = true;
    t.control.control_unchanged = true;
    let new = listed_reorg_lockup_v16(&t, &calendar).unwrap();
    assert_eq!(new.required_months, 36);
    assert_eq!(new.start, t.acquired_at.date);
    t.original_shares = true;
    assert_eq!(
        listed_reorg_lockup_v16(&t, &calendar).unwrap().start,
        t.approval_at.date
    );
    t.control = control();
    t.commercial_role = ListedReorgInvestorRoleV16::Industrial;
    assert_eq!(
        listed_reorg_lockup_v16(&t, &calendar)
            .unwrap()
            .required_months,
        36
    );
    t.commercial_role = ListedReorgInvestorRoleV16::Financial;
    t.control.no_controller_after = true;
    t.control.controls_after = true;
    assert!(listed_reorg_lockup_v16(&t, &calendar).is_err());
    t.control.controls_after = false;
    t.control.largest_shareholder = true;
    t.control.post_holding_fraction = r(1, 20);
    assert_eq!(
        listed_reorg_lockup_v16(&t, &calendar)
            .unwrap()
            .statutory_months,
        36
    );
    t.control.post_holding_fraction = r(49, 1000);
    assert_eq!(
        listed_reorg_lockup_v16(&t, &calendar)
            .unwrap()
            .statutory_months,
        12
    );
    t.is_reorg_investor = false;
    assert_eq!(
        listed_reorg_lockup_v16(&t, &calendar)
            .unwrap()
            .statutory_months,
        0
    );
}
fn investor(
    calendar: &ChinaExchangeCalendar,
    window: ListedReorgReferenceWindowV16,
    count: usize,
) -> ListedReorgInvestorV16 {
    let agreement = at(0);
    let mut date = agreement.date.add_days(-1);
    let mut rows = vec![];
    while rows.len() < count {
        if calendar.is_business_day(date).unwrap() {
            rows.push(ListedReorgTradingRowV16 {
                date,
                turnover_fen: q(2000),
                shares: 10,
            });
        }
        date = date.add_days(-1);
    }
    rows.reverse();
    ListedReorgInvestorV16 {
        offer_id: "i".into(),
        actor: a("investor"),
        role: ListedReorgInvestorRoleV16::Financial,
        account: ac("i"),
        agreement_at: agreement,
        selected_window: window,
        reference_rows: rows,
        shares: 10,
        subscription_fen: q(1000),
        price_fen_per_share: q(100),
        deposit_fen: q(0),
        escrow_account: ac("escrow"),
        funding_due: at(4),
        control: control(),
        contractual_lock_months: 0,
        source: "agreement".into(),
    }
}
#[test]
fn selected_session_reference_is_exact_and_date_bound() {
    let calendar = ChinaExchangeCalendar::sse_2012_2026().unwrap();
    for (window, count) in [
        (ListedReorgReferenceWindowV16::Sessions20, 20),
        (ListedReorgReferenceWindowV16::Sessions60, 60),
        (ListedReorgReferenceWindowV16::Sessions120, 120),
    ] {
        let mut i = investor(&calendar, window, count);
        assert_eq!(
            listed_reorg_subscription_reference_v16(&i, &calendar).unwrap(),
            q(200)
        );
        i.price_fen_per_share = r(999, 10);
        i.subscription_fen = q(999);
        assert!(listed_reorg_subscription_reference_v16(&i, &calendar).is_err());
        i.price_fen_per_share = q(100);
        i.subscription_fen = q(1000);
        i.reference_rows[0].date = i.reference_rows[1].date;
        assert!(listed_reorg_subscription_reference_v16(&i, &calendar).is_err());
    }
}
fn investor_case() -> W16K3bConfigV16 {
    let mut c = fixture();
    empty_plan(&mut c);
    c.calendar = ChinaExchangeCalendar::sse_2012_2026().unwrap();
    c.opening.accounts.extend([
        ListedReorgAccountV16 {
            id: ac("i"),
            owner: a("investor"),
            domain: ListedReorgDomainV16::Actor(a("investor")),
            opening_whole_fen: 1000,
        },
        ListedReorgAccountV16 {
            id: ac("escrow"),
            owner: a("investor"),
            domain: ListedReorgDomainV16::InvestorEscrow("i".into()),
            opening_whole_fen: 0,
        },
    ]);
    c.investors.push(investor(
        &c.calendar,
        ListedReorgReferenceWindowV16::Sessions20,
        20,
    ));
    let p = &mut c.plans[0];
    p.investors.push("i".into());
    p.capitalization.investor_shares = 10;
    p.capitalization.gratuitous_shares -= 10;
    p.ex_rights.actual_issuer_subscription_fen = q(1000);
    c
}
fn minted_subscription(c: &W16K3bConfigV16) -> W16K3bStateV16 {
    let s = approved_without_vote(c);
    let funded = step(
        c,
        &s,
        3,
        "investor",
        ListedReorgActionV16::Fund {
            offer_id: "i".into(),
        },
    )
    .unwrap();
    step(
        c,
        &funded,
        4,
        "admin",
        ListedReorgActionV16::Capitalize {
            capitalization_id: "cap".into(),
        },
    )
    .unwrap()
}
fn subscribe_shares(c: &mut W16K3bConfigV16, acquired_at: InstitutionalInstant, shares: i64) {
    let lock = ListedReorgLockupV16 {
        owner: a("investor"),
        security: sec(),
        original_shares: false,
        is_reorg_investor: true,
        approval_at: at(2),
        acquired_at,
        control: control(),
        commercial_role: ListedReorgInvestorRoleV16::Financial,
        contractual_months: 0,
        inclusive_last_day: true,
    };
    c.obligations.push(ListedReorgObligationV16 {
        id: "register".into(),
        plan: pid(),
        root: None,
        payer: ac("estate"),
        beneficiary: ac("i"),
        cash_fen: q(0),
        property: vec![ListedReorgPropertyV16 {
            security: sec(),
            interval: EbPropertyIntervalV10 {
                lot_id: "capitalization:3:cap".into(),
                start: 0,
                end: shares,
            },
            account: ac("i"),
            domain: ListedReorgDomainV16::Actor(a("investor")),
            registered_at: at(5),
            transferable_from: listed_reorg_lockup_v16(&lock, &c.calendar)
                .unwrap()
                .first_transfer_date,
            lockup: Some(lock),
        }],
        satisfaction_credit_fen: q(0),
        retired_bond_units: 0,
        due_at: at(5),
        cure_through: at(5).date,
        predecessors: BTreeSet::new(),
    });
}
#[test]
fn completion_requires_delivery_of_subscribed_shares_from_the_minted_lot() {
    for shares in [10, 0, 9] {
        let mut c = investor_case();
        if shares > 0 {
            subscribe_shares(&mut c, at(4), shares);
        }
        let mut s = minted_subscription(&c);
        if shares > 0 {
            s = step(
                &c,
                &s,
                5,
                "admin",
                ListedReorgActionV16::Perform {
                    obligation_id: "register".into(),
                },
            )
            .unwrap();
        }
        assert_eq!(
            step(&c, &s, 6, "admin", ListedReorgActionV16::Complete).is_ok(),
            shares == 10
        );
    }
}
#[test]
fn subscription_lock_starts_between_actual_mint_and_registration() {
    for acquired in [
        at(4),
        at(5),
        at(3),
        at(6),
        InstitutionalInstant {
            date: Date::from_ymd(2022, 1, 4).unwrap(),
            ..at(0)
        },
    ] {
        let mut c = investor_case();
        subscribe_shares(&mut c, acquired.clone(), 10);
        let s = minted_subscription(&c);
        let result = step(
            &c,
            &s,
            5,
            "admin",
            ListedReorgActionV16::Perform {
                obligation_id: "register".into(),
            },
        );
        assert_eq!(
            result.is_ok(),
            (at(4)..=at(5)).contains(&acquired),
            "{acquired:?}"
        );
    }
}
#[test]
fn prereorg_escrow_returns_once_at_open_settlement_and_preserves_paid_subscriptions() {
    let mut c = investor_case();
    c.investors[0].deposit_fen = q(100);
    let s = selected(&c);
    let deposited = step(
        &c,
        &s,
        1,
        "investor",
        ListedReorgActionV16::Deposit {
            offer_id: "i".into(),
        },
    )
    .unwrap();
    assert_eq!(deposited.snapshot().funded_fen["i"], q(100));
    let mut end = node(3);
    end.events
        .push(ListedReorgPublicEventV16::EndPreReorganization {
            at: at(3),
            authority: "termination".into(),
        });
    end.cash_open = false;
    assert!(advance_listed_prereorg_v16(&c, &deposited, &end, &[]).is_err());
    let paid = step(
        &c,
        &deposited,
        2,
        "investor",
        ListedReorgActionV16::Fund {
            offer_id: "i".into(),
        },
    )
    .unwrap();
    let settled = advance_listed_prereorg_v16(&c, &paid, &end, &[])
        .unwrap()
        .state;
    assert_eq!(settled.snapshot().funded_fen["i"], q(1000));
    assert_eq!(settled.snapshot().cash_fen[&ac("estate")], 1100);
    end.cash_open = true;
    let refunded = advance_listed_prereorg_v16(&c, &deposited, &end, &[])
        .unwrap()
        .state;
    assert_eq!(refunded.snapshot().cash_fen, s.snapshot().cash_fen);
    assert!(!refunded.snapshot().funded_fen.contains_key("i"));
    let mut replay = node(4);
    replay
        .events
        .push(ListedReorgPublicEventV16::EndPreReorganization {
            at: at(4),
            authority: "termination".into(),
        });
    assert!(advance_listed_prereorg_v16(&c, &refunded, &replay, &[]).is_err());
}
fn root(id: &str, creditor: &str, amount: u128) -> ListedReorgRootV16 {
    ListedReorgRootV16 {
        id: ListedReorgRootIdV16(id.into()),
        debtor: debtor(),
        creditor: a(creditor),
        principal_fen: q(amount),
        accepted_interest_fen: q(0),
        class: ReorgClassV11::Ordinary,
        root_participation_fen: q(amount),
        debtor_performed_fen: q(0),
        nonrecourse_satisfaction_fen: q(0),
        effective_discharge_fen: q(0),
        creditor_remaining_fen: q(amount),
        guarantor_slices_fen: BTreeMap::new(),
        guarantee_receipts_fen: q(0),
        estate_to_creditor_fen: q(0),
        estate_to_guarantor_fen: q(0),
        other_creditor_recovery_fen: q(0),
        refunded_to_guarantors_fen: q(0),
        same_estate_catchup_fen: q(0),
        bond_series: None,
        outstanding_bond_units: 0,
    }
}
fn treatment(id: &str, amount: u128, cash: u128) -> ListedReorgTreatmentV16 {
    ListedReorgTreatmentV16 {
        right: ListedReorgRightIdV16(id.into()),
        root: ListedReorgRootIdV16(id.into()),
        party: a("holder"),
        class: ReorgClassV11::Ordinary,
        voting_fen: q(amount),
        cash: vec![ListedReorgDueCashV16 {
            due_at: at(3),
            fen: q(cash),
        }],
        shares: 0,
        security: None,
        share_credit_fen: q(0),
        appraised_recovery_fen: q(cash),
        register_at: None,
        transferable_from: None,
        retained_fen: q(0),
        conditional_reduction_fen: q(amount - cash),
        guarantee_ids: BTreeSet::from(["g".into()]),
        collateral_ids: BTreeSet::new(),
        conditions: BTreeSet::new(),
        valuation_basis: "appraisal".into(),
    }
}
fn guaranteed(c: &mut W16K3bConfigV16) {
    c.opening.roots.push(root("r", "holder", 100));
    c.opening.guarantees.push(ListedReorgGuaranteeV16 {
        id: "g".into(),
        root: ListedReorgRootIdV16("r".into()),
        guarantor: a("guarantor"),
        account: ac("guarantor"),
        lifetime_cap_fen: q(100),
        actual_paid_fen: q(0),
        recovered_fen: q(0),
        recourse_survives_completion: false,
        authority_source: "guarantee".into(),
    });
}
#[test]
fn guarantee_payment_transfers_root_slice_not_new_debt() {
    let mut c = fixture();
    guaranteed(&mut c);
    let s = initialize_listed_prereorg_v16(&c).unwrap();
    let paid = step(
        &c,
        &s,
        0,
        "guarantor",
        ListedReorgActionV16::PayGuarantee {
            guarantee_id: "g".into(),
            fen: q(40),
        },
    )
    .unwrap();
    let root = &paid.snapshot().roots[&ListedReorgRootIdV16("r".into())];
    assert_eq!(root.creditor_remaining_fen, q(60));
    assert_eq!(root.guarantor_slices_fen["g"], q(40));
    assert_eq!(root.debtor_performed_fen, q(0));
    assert_eq!(paid.snapshot().cash_fen[&ac("guarantor")], 60);
    assert_eq!(paid.snapshot().cash_fen[&ac("holder")], 50);
    assert!(
        step(
            &c,
            &paid,
            1,
            "guarantor",
            ListedReorgActionV16::PayGuarantee {
                guarantee_id: "g".into(),
                fen: q(61)
            }
        )
        .is_err()
    );
}
#[test]
fn carry_consent_is_party_right_version_and_information_specific() {
    let mut c = fixture();
    empty_plan(&mut c);
    c.plans[0].treatments = vec![treatment("r", 100, 20)];
    let mut next = c.plans[0].clone();
    next.id = ListedReorgPlanIdV16("formal".into());
    next.disclosure_id = "formal-d".into();
    let mut d = c.disclosures[0].clone();
    d.id = "formal-d".into();
    d.plan = next.id.clone();
    c.disclosures.push(d);
    c.plans.push(next);
    let consent = ListedReorgConsentV16 {
        party: a("holder"),
        right: ListedReorgRightIdV16("r".into()),
        agreed_plan: pid(),
        disclosure_id: "d".into(),
        at: at(0),
        affirmative: true,
        authority_source: "authorization".into(),
    };
    let formal = c.plans[1].id.clone();
    assert!(
        carry_listed_prereorg_consent_v16(&c, &consent, &formal)
            .unwrap()
            .carried
    );
    c.plans[1].treatments[0].cash[0].due_at = at(4);
    assert!(
        !carry_listed_prereorg_consent_v16(&c, &consent, &formal)
            .unwrap()
            .carried
    );
    c.plans[1].treatments = c.plans[0].treatments.clone();
    c.disclosures[1].material_information_id = "new risk".into();
    assert!(
        !carry_listed_prereorg_consent_v16(&c, &consent, &formal)
            .unwrap()
            .carried
    );
}
fn debt_plan() -> W16K3bConfigV16 {
    let mut c = fixture();
    guaranteed(&mut c);
    empty_plan(&mut c);
    let p = &mut c.plans[0];
    p.capitalization.gratuitous_shares = 0;
    p.treatments = vec![treatment("r", 100, 20)];
    p.voting_register.push(ListedReorgVotingRowV16 {
        debtor: debtor(),
        plan: pid(),
        round: 1,
        class: ReorgClassV11::Ordinary,
        creditor: a("holder"),
        amount_or_equity_votes: q(100),
        rights: BTreeSet::from([ListedReorgRightIdV16("r".into())]),
        eligible: true,
        equity_recused: false,
    });
    c.acceptance_debts.push(ListedReorgAcceptanceDebtV16 {
        root: ListedReorgRootIdV16("r".into()),
        acceptance_at: at(1),
        principal_fen: q(100),
        interest_fen: q(0),
        source: "admission".into(),
        original_maturity: at(5).date,
        conversion_through: None,
    });
    c.obligations.push(ListedReorgObligationV16 {
        id: "pay".into(),
        plan: pid(),
        root: Some(ListedReorgRootIdV16("r".into())),
        payer: ac("estate"),
        beneficiary: ac("holder"),
        cash_fen: q(20),
        property: vec![],
        satisfaction_credit_fen: q(20),
        retired_bond_units: 0,
        due_at: at(3),
        cure_through: at(4).date,
        predecessors: BTreeSet::new(),
    });
    c
}
fn confirmed(c: &W16K3bConfigV16) -> W16K3bStateV16 {
    let s = selected(c);
    let s = advance_listed_prereorg_v16(c, &s, &acceptance(), &[])
        .unwrap()
        .state;
    let mut n = node(2);
    n.events.push(ListedReorgPublicEventV16::Approval {
        at: at(2),
        plan: pid(),
        cramdown: false,
        authority: "court".into(),
    });
    n.stages.push(ListedReorgStageV16 {
        actor: a("holder"),
        actions: vec![(
            "yes".into(),
            ListedReorgActionV16::Vote {
                debtor: debtor(),
                plan: pid(),
                round: 1,
                class: ReorgClassV11::Ordinary,
                attends: true,
                yes: true,
            },
        )],
    });
    advance_listed_prereorg_v16(
        c,
        &s,
        &n,
        &[ListedReorgChoiceV16 {
            stage: 0,
            action_id: "yes".into(),
        }],
    )
    .unwrap()
    .state
}
#[test]
fn actual_performance_completes_twenty_percent_without_erasing_guarantee() {
    let c = debt_plan();
    let s = confirmed(&c);
    assert!(step(&c, &s, 3, "admin", ListedReorgActionV16::Complete).is_err());
    let paid = step(
        &c,
        &s,
        3,
        "admin",
        ListedReorgActionV16::Perform {
            obligation_id: "pay".into(),
        },
    )
    .unwrap();
    assert!(
        step(
            &c,
            &paid,
            4,
            "admin",
            ListedReorgActionV16::Perform {
                obligation_id: "pay".into()
            }
        )
        .is_err()
    );
    let done = step(&c, &paid, 4, "admin", ListedReorgActionV16::Complete).unwrap();
    let after = step(
        &c,
        &done,
        5,
        "guarantor",
        ListedReorgActionV16::PayGuarantee {
            guarantee_id: "g".into(),
            fen: q(80),
        },
    )
    .unwrap();
    let r = &after.snapshot().roots[&ListedReorgRootIdV16("r".into())];
    assert_eq!(r.effective_discharge_fen, q(80));
    assert_eq!(r.debtor_performed_fen, q(20));
    assert!(r.guarantor_slices_fen.is_empty());
    assert_eq!(after.snapshot().cash_fen[&ac("holder")], 110);
}
#[test]
fn default_cb_deadline_chain_and_surviving_rights_are_not_silent() {
    let mut c = debt_plan();
    let series = ListedReorgSecurityIdV16("cb".into());
    c.opening.roots[0].bond_series = Some(series.clone());
    c.opening.roots[0].outstanding_bond_units = 1;
    c.opening.bond_issued_units.insert(series.clone(), 1);
    c.acceptance_debts[0].conversion_through = Some(at(4));
    c.cb_clocks.push(ListedReorgCbClockV16 {
        series,
        cb_trading_cutoff: at(3),
        conversion_cutoff: at(4),
        claim_filing_cutoff: at(2),
        special_prospectus_source: None,
        rights_resolved_at: at(0),
        resolution_source: "waiver".into(),
    });
    let s = selected(&c);
    assert!(advance_listed_prereorg_v16(&c, &s, &acceptance(), &[]).is_err());
    c.cb_clocks[0].claim_filing_cutoff = at(5);
    c.cb_clocks[0].rights_resolved_at = at(4);
    assert!(advance_listed_prereorg_v16(&c, &s, &acceptance(), &[]).is_err());
    c.cb_clocks[0].rights_resolved_at = at(0);
    assert!(advance_listed_prereorg_v16(&c, &s, &acceptance(), &[]).is_ok());
}

fn two_classes() -> W16K3bConfigV16 {
    let mut c = debt_plan();
    c.opening.accounts.push(ListedReorgAccountV16 {
        id: ac("employee"),
        owner: a("employee"),
        domain: ListedReorgDomainV16::Actor(a("employee")),
        opening_whole_fen: 0,
    });
    let mut employee = root("e", "employee", 50);
    employee.class = ReorgClassV11::Employee;
    c.opening.roots.push(employee);
    let mut t = treatment("e", 50, 10);
    t.party = a("employee");
    t.class = ReorgClassV11::Employee;
    t.guarantee_ids.clear();
    c.plans[0].treatments.push(t);
    let mut admission = c.acceptance_debts[0].clone();
    admission.root = ListedReorgRootIdV16("e".into());
    admission.principal_fen = q(50);
    c.acceptance_debts.push(admission);
    let mut o = c.obligations[0].clone();
    o.id = "employee-pay".into();
    o.root = Some(ListedReorgRootIdV16("e".into()));
    o.beneficiary = ac("employee");
    o.cash_fen = q(10);
    o.satisfaction_credit_fen = q(10);
    c.obligations.push(o);
    c.plans[0].voting_register.push(ListedReorgVotingRowV16 {
        debtor: debtor(),
        plan: pid(),
        round: 1,
        class: ReorgClassV11::Employee,
        creditor: a("employee"),
        amount_or_equity_votes: q(50),
        rights: BTreeSet::from([ListedReorgRightIdV16("e".into())]),
        eligible: true,
        equity_recused: false,
    });
    c.plans[0].failed_group_retry_sources.insert(
        (debtor(), ReorgClassV11::Ordinary),
        "refusal ordinary".into(),
    );
    c.plans[0].protections = vec![
        ListedReorgProtectionV16 {
            right: ListedReorgRightIdV16("r".into()),
            liquidation_floor_fen: q(10),
            protected_value_fen: q(0),
            promised_economic_value_fen: q(20),
            delay_compensation_required_fen: q(0),
            delay_compensation_fen: q(0),
        },
        ListedReorgProtectionV16 {
            right: ListedReorgRightIdV16("e".into()),
            liquidation_floor_fen: q(10),
            protected_value_fen: q(0),
            promised_economic_value_fen: q(10),
            delay_compensation_required_fen: q(0),
            delay_compensation_fen: q(0),
        },
    ];
    c
}
fn cramdown(
    c: &W16K3bConfigV16,
    employee_yes: bool,
) -> Result<W16K3bTransitionV16, CbPricingError> {
    let s = selected(c);
    let s = advance_listed_prereorg_v16(c, &s, &acceptance(), &[])
        .unwrap()
        .state;
    let mut n = node(2);
    n.events.push(ListedReorgPublicEventV16::Approval {
        at: at(2),
        plan: pid(),
        cramdown: true,
        authority: "court".into(),
    });
    for (actor, class, yes) in [
        ("holder", ReorgClassV11::Ordinary, false),
        ("employee", ReorgClassV11::Employee, employee_yes),
    ] {
        n.stages.push(ListedReorgStageV16 {
            actor: a(actor),
            actions: vec![(
                "vote".into(),
                ListedReorgActionV16::Vote {
                    debtor: debtor(),
                    plan: pid(),
                    round: 1,
                    class,
                    attends: true,
                    yes,
                },
            )],
        });
    }
    advance_listed_prereorg_v16(
        c,
        &s,
        &n,
        &[
            ListedReorgChoiceV16 {
                stage: 0,
                action_id: "vote".into(),
            },
            ListedReorgChoiceV16 {
                stage: 1,
                action_id: "vote".into(),
            },
        ],
    )
}
#[test]
fn cramdown_class_approval_alternative_does_not_waive_other_groups() {
    let c = two_classes();
    assert!(cramdown(&c, true).is_ok());
    let mut no_retry = c.clone();
    no_retry.plans[0].failed_group_retry_sources.clear();
    no_retry.plans[0].second_vote_or_refusal_source = Some("global is insufficient".into());
    assert!(cramdown(&no_retry, true).is_err());
    let mut no_creditor = c;
    no_creditor.plans[0]
        .failed_group_retry_sources
        .insert((debtor(), ReorgClassV11::Employee), "refusal".into());
    assert!(cramdown(&no_creditor, false).is_err());
}
#[test]
fn no_ballots_never_confirm_a_required_class() {
    let c = debt_plan();
    let s = selected(&c);
    let s = advance_listed_prereorg_v16(&c, &s, &acceptance(), &[])
        .unwrap()
        .state;
    let mut n = node(2);
    n.events.push(ListedReorgPublicEventV16::Approval {
        at: at(2),
        plan: pid(),
        cramdown: false,
        authority: "court".into(),
    });
    assert!(advance_listed_prereorg_v16(&c, &s, &n, &[]).is_err());
}
#[test]
fn reserve_basis_is_bound_to_existing_physical_title() {
    let mut c = fixture();
    empty_plan(&mut c);
    c.opening.property[0].interval.end = 999;
    assert!(initialize_listed_prereorg_v16(&c).is_err());
}

#[test]
fn whole_strategy_and_off_path_gains_use_complete_histories() {
    let c = fixture();
    let s = initialize_listed_prereorg_v16(&c).unwrap();
    let mut n = node(0);
    for ids in [["stay", "start"], ["abort", "finish"]] {
        n.stages.push(ListedReorgStageV16 {
            actor: a("admin"),
            actions: ids
                .into_iter()
                .map(|id| (id.into(), ListedReorgActionV16::Wait))
                .collect(),
        });
    }
    let mut continuation = BTreeMap::new();
    for first in ["stay", "start"] {
        for second in ["abort", "finish"] {
            let choices = [
                ListedReorgChoiceV16 {
                    stage: 0,
                    action_id: first.into(),
                },
                ListedReorgChoiceV16 {
                    stage: 1,
                    action_id: second.into(),
                },
            ];
            let out = advance_listed_prereorg_v16(&c, &s, &n, &choices)
                .unwrap()
                .state;
            let payoff = if first == "stay" {
                0
            } else if second == "abort" {
                -2
            } else {
                3
            };
            let mut values = ["admin", "court", "issuer", "holder", "guarantor"]
                .into_iter()
                .map(|id| (a(id), ExactValueV11::from_fen(0).unwrap()))
                .collect::<BTreeMap<_, _>>();
            values.insert(a("admin"), ExactValueV11::new(payoff, 1).unwrap());
            continuation.insert(out.history().clone(), values);
        }
    }
    n.exact_continuation_fen = Some(continuation);
    let solved = solve_listed_prereorg_game_v16(&c, &s, &[n.clone()]).unwrap();
    let mut bad = solved.policy.clone();
    for (key, id) in &mut bad.choices {
        *id = if key.stage == 0 {
            "stay".into()
        } else {
            "abort".into()
        };
    }
    let report = verify_listed_prereorg_deviation_v16(&c, &s, &[n.clone()], &bad).unwrap();
    let admin = report
        .certificate
        .actors
        .iter()
        .find(|r| r.actor == a("admin"))
        .unwrap();
    assert_eq!(admin.root_gain_fen, q(3));
    assert_eq!(admin.max_subgame_gain_fen, q(5));
    let mut bounded = c;
    bounded.limits.max_histories = 1;
    let incomplete = verify_listed_prereorg_deviation_v16(&bounded, &s, &[n], &bad).unwrap();
    assert_eq!(incomplete.max_unilateral_deviation_fen, None);
    assert_ne!(incomplete.certificate.epsilon_equilibrium, Some(true));
}

#[test]
fn integral_retained_title_export_requires_exact_mapping_and_target_validation() {
    let mut c = fixture();
    empty_plan(&mut c);
    c.plans[0].capitalization.gratuitous_shares = 0;
    c.opening.property[0].registered_at.date = Date::from_ymd(2023, 12, 29).unwrap();
    let s = selected(&c);
    let s = advance_listed_prereorg_v16(&c, &s, &acceptance(), &[])
        .unwrap()
        .state;
    let mut n = node(2);
    n.events.push(ListedReorgPublicEventV16::Approval {
        at: at(2),
        plan: pid(),
        cramdown: false,
        authority: "court".into(),
    });
    let s = advance_listed_prereorg_v16(&c, &s, &n, &[]).unwrap().state;
    let initial = ReorgStateV11 {
        last_processed: Some(at(2)),
        phase: ReorgPhaseV11::CourtDecision,
        domain_cash_fen: BTreeMap::new(),
        actor_cash_fen: BTreeMap::new(),
        claims: vec![],
        asset_realized: BTreeSet::new(),
        selected_plan_id: Some("plan".into()),
        ballots: vec![],
        voting_claims_fen: BTreeMap::new(),
        investment_escrow_fen: BTreeMap::new(),
        confirmed_plan_id: Some("plan".into()),
        issued_equity_units: BTreeMap::new(),
        extinguished_fen_by_claim: BTreeMap::new(),
    };
    let base = ReorgConfigV11 {
        initial,
        assets: vec![],
        plans: vec![ReorgPlanV11 {
            plan_id: "plan".into(),
            debtor_id: "debtor".into(),
            investor: a("holder"),
            new_money_fen: 0,
            investor_equity_units: 0,
            retained_equity_units: 1000,
            post_plan_equity_value_fen: q(1000),
            distributions: vec![],
            administrative_cost_fen: 0,
        }],
        debtor_id: "debtor".into(),
        proposer: a("holder"),
        ballot_record_at: BTreeMap::new(),
        trust_residual_owner: BTreeMap::new(),
        old_equity_votes: BTreeMap::from([(a("holder"), 1000)]),
        equity_pass_fraction: r(2, 3),
        liquidation_estate_cost_fen: 0,
        same_class_discrimination_authority: BTreeMap::new(),
        max_histories: 64,
        max_actions_per_stage: 4,
        max_depth: 32,
    };
    let lot = ReorgExecutionEquityLotV12 {
        lot_id: "old".into(),
        owner: a("holder"),
        units: 1000,
        retained: true,
        claim_id: None,
        satisfaction_credit_fen: 0,
        subscription_required_fen: 0,
        registration_at: c.opening.property[0].registered_at.clone(),
        locked_through: at(0).date.add_days(-1),
        transferable_from: at(0).date,
        registered: true,
    };
    let target = ReorgExecutionExtendedConfigV12 {
        base: ReorgExecutionConfigV12 {
            base,
            confirmed_plan_id: "plan".into(),
            regime: ReorgExecutionRegimeV12::GeneralEbl2018,
            installments: vec![],
            equity_lots: vec![lot],
            assets: vec![],
            securities: vec![],
            modifications: vec![],
            optional_investment: false,
            performance_actors: BTreeMap::new(),
            listed_reference_price_fen: None,
            listed_subscription_price_fen: None,
            listed_reserve_units: None,
            listed_original_shares: None,
            listed_control_actors: BTreeSet::new(),
            equity_recused: BTreeSet::new(),
            actors: vec![a("holder"), a("guarantor")],
            cost_recipient: a("holder"),
            max_histories: 64,
            max_actions_per_stage: 4,
            max_depth: 32,
        },
        prior_receipts: vec![],
        recourse: vec![],
    };
    let mut bindings = ListedReorgLegacyBindingsV16 {
        original_face_receipt_epoch: true,
        claims: BTreeMap::new(),
        accounts: BTreeMap::from([
            (EbReorgAccountV14::Estate("debtor".into()), ac("estate")),
            (EbReorgAccountV14::Actor(a("holder")), ac("holder")),
            (EbReorgAccountV14::Actor(a("guarantor")), ac("guarantor")),
        ]),
        securities: BTreeMap::from([("stock".into(), sec())]),
        recourse_to_security: BTreeMap::new(),
        interval_to_asset: BTreeMap::from([((sec(), "old".into(), 0, 1000), "old".into())]),
        escrow_investors: BTreeMap::new(),
    };
    let out = try_export_listed_prereorg_execution_v12(&c, &s, &target, &bindings).unwrap();
    assert_eq!(out.execution.equity_lots[0].units, 1000);
    assert_eq!(
        out.execution.cash.operating[&PropertyDomainV11::DebtorEstate("debtor".into())],
        100
    );
    bindings.interval_to_asset.clear();
    assert!(try_export_listed_prereorg_execution_v12(&c, &s, &target, &bindings).is_err());
}

#[test]
fn liquidation_allocates_once_per_root_and_routes_creditor_before_guarantor() {
    for guarantee in [40, 100] {
        let mut c = two_classes();
        c.opening.roots[1].class = ReorgClassV11::Ordinary;
        c.opening.roots[1].principal_fen = q(100);
        c.opening.roots[1].root_participation_fen = q(100);
        c.opening.roots[1].creditor_remaining_fen = q(100);
        c.acceptance_debts[1].principal_fen = q(100);
        c.plans[0].treatments[1].class = ReorgClassV11::Ordinary;
        c.plans[0].treatments[1].voting_fen = q(100);
        c.plans[0].treatments[1].conditional_reduction_fen = q(90);
        c.plans[0].voting_register[1].class = ReorgClassV11::Ordinary;
        c.plans[0].voting_register[1].amount_or_equity_votes = q(100);
        let s = selected(&c);
        let s = advance_listed_prereorg_v16(&c, &s, &acceptance(), &[])
            .unwrap()
            .state;
        let mut n = node(2);
        n.events.push(ListedReorgPublicEventV16::Approval {
            at: at(2),
            plan: pid(),
            cramdown: false,
            authority: "court".into(),
        });
        for actor in ["holder", "employee"] {
            n.stages.push(ListedReorgStageV16 {
                actor: a(actor),
                actions: vec![(
                    "yes".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Ordinary,
                        attends: true,
                        yes: true,
                    },
                )],
            });
        }
        let s = advance_listed_prereorg_v16(
            &c,
            &s,
            &n,
            &[
                ListedReorgChoiceV16 {
                    stage: 0,
                    action_id: "yes".into(),
                },
                ListedReorgChoiceV16 {
                    stage: 1,
                    action_id: "yes".into(),
                },
            ],
        )
        .unwrap()
        .state;
        let s = step(
            &c,
            &s,
            3,
            "guarantor",
            ListedReorgActionV16::PayGuarantee {
                guarantee_id: "g".into(),
                fen: q(guarantee),
            },
        )
        .unwrap();
        let mut n = node(4);
        n.events
            .push(ListedReorgPublicEventV16::TerminateAndDeclareBankruptcy {
                at: at(4),
                plan: pid(),
                authority: "court".into(),
            });
        let s = advance_listed_prereorg_v16(&c, &s, &n, &[]).unwrap().state;
        let mut n = node(5);
        n.pools.push(ListedReorgPoolV16 {
            id: "pool".into(),
            source: ac("estate"),
            domain: ListedReorgDomainV16::Estate(debtor()),
            available_fen: 100,
            ordered_root_ranks: vec![vec![
                ListedReorgRootIdV16("r".into()),
                ListedReorgRootIdV16("e".into()),
            ]],
        });
        n.stages.push(ListedReorgStageV16 {
            actor: a("admin"),
            actions: vec![(
                "pay".into(),
                ListedReorgActionV16::Liquidate {
                    pool_id: "pool".into(),
                },
            )],
        });
        let out = advance_listed_prereorg_v16(
            &c,
            &s,
            &n,
            &[ListedReorgChoiceV16 {
                stage: 0,
                action_id: "pay".into(),
            }],
        )
        .unwrap();
        let root = &out.state.snapshot().roots[&ListedReorgRootIdV16("r".into())];
        assert_eq!(root.debtor_performed_fen, q(50));
        assert_eq!(root.guarantee_receipts_fen, q(guarantee));
        assert_eq!(
            root.estate_to_guarantor_fen,
            q(if guarantee == 40 { 0 } else { 50 })
        );
        assert_eq!(out.state.snapshot().cash_fen[&ac("employee")], 50);
        assert_eq!(out.currency_residual.numerator, 0);
    }
}
