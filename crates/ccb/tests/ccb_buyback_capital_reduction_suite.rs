use ccb::*;
use std::collections::{BTreeMap, BTreeSet};

fn actor(id: &str) -> ActorIdV11 {
    ActorIdV11(id.to_owned())
}

fn date(year: i32, month: u8, day: u8) -> Date {
    Date::from_ymd(year, month, day).expect("valid test date")
}

fn at(year: i32, month: u8, day: u8) -> InstitutionalInstant {
    InstitutionalInstant {
        date: date(year, month, day),
        phase: 0,
        sequence: 0,
    }
}

fn limits() -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: ExactRatio::integer(0),
        max_histories: 64,
        max_action_evaluations: 128,
        max_depth: 32,
    }
}

fn fixture() -> (W15K3aConfigV15, W15K3aStateV15) {
    let issuer = actor("issuer");
    let board = actor("board");
    let creditor = actor("creditor");
    let holder = actor("holder");
    let clocks = W15K3aClocksV15 {
        issue_at: at(2024, 1, 2),
        issue_end: at(2024, 1, 3),
        resolution_at: at(2024, 1, 4),
        notice_by: date(2024, 1, 10),
        announcement_by: date(2024, 1, 20),
        creditor_notice_deadline: date(2024, 2, 9),
        creditor_announcement_deadline: date(2024, 3, 5),
        convert_open_at: at(2024, 7, 3),
        conversion_from: at(2024, 7, 3),
        conversion_through: at(2024, 7, 5),
        maturity: at(2025, 1, 3),
        last_convert_at: at(2024, 12, 31),
        call_cutoff_at: Some(at(2024, 12, 1)),
        vote_at: at(2024, 1, 21),
        buyback_at: at(2024, 1, 22),
        cancel_by: date(2024, 2, 1),
        treasury_dispose_by: date(2027, 1, 22),
        effective_at: at(2024, 1, 23),
        settlement_at: at(2024, 1, 24),
    };
    let actors = W15K3aActorsV15 {
        issuer: issuer.clone(),
        board: board.clone(),
        creditor: creditor.clone(),
        shareholders: BTreeMap::from([(holder.clone(), 100)]),
        cb_holders: BTreeMap::from([(holder.clone(), 2)]),
    };
    let calendar = ChinaExchangeCalendar::sse_2005_2035().expect("released calendar");
    let mut cash = BTreeMap::new();
    for id in [&issuer, &board, &creditor, &holder] {
        cash.insert(id.clone(), 10_000);
    }
    let config = W15K3aConfigV15 {
        calendar,
        venue: Venue::Sse,
        purpose: W15K3aPurposeV15::CbConversion,
        actors,
        clocks,
        initial_cb_units: 2,
        initial_registered_shares: BTreeMap::from([(holder.clone(), 100)]),
        initial_cash_fen: cash.clone(),
        initial_creditor_claim_fen: ExactRatio::integer(100),
        principal_per_cb_fen: ExactRatio::integer(100),
        initial_strike_fen: ExactRatio::integer(50),
        terminal_share_mark_fen: ExactRatio::integer(1),
        terminal_cb_mark_fen: ExactRatio::integer(50),
        limits: limits(),
        max_actions_per_stage: 4,
        issued_shares: 100,
        balance_sheet_fen: ExactRatio::integer(1_000),
        property_snapshot: BTreeMap::from([(String::from("cash"), ExactRatio::integer(1_000))]),
        reduction_target_shares: 0,
        reduction_denominator: 1,
        initial_treasury_lots: BTreeMap::new(),
        egm_resolution_id: String::from("egm"),
        csrc_filing_id: String::from("csrc"),
        exchange_filing_id: String::from("exchange"),
    };
    let state = W15K3aStateV15 {
        last_at: None,
        cash_fen: cash,
        cash_residual_fen: BTreeMap::new(),
        live_cb_units: BTreeMap::from([(holder.clone(), 2)]),
        retired_cb_units: 0,
        converted_cb_units: 0,
        registered_shares: BTreeMap::from([(holder, 100)]),
        treasury_shares: 0,
        treasury_lots: BTreeMap::new(),
        cancelled_shares: 0,
        conversion_delivered_shares: 0,
        conversion_treasury_shares: 0,
        conversion_new_shares: 0,
        strike_fen: ExactRatio::integer(50),
        pending_strike_fen: None,
        creditor_claim_fen: ExactRatio::integer(100),
        creditor_paid_fen: ExactRatio::integer(0),
        guarantee_fen: ExactRatio::integer(0),
        unresolved_claim_fen: ExactRatio::integer(100),
        guarantee_escrow_fen: ExactRatio::integer(0),
        guarantee_escrow: None,
        notice_sent: false,
        announcement_published: false,
        egm_resolved: false,
        csrc_filed: false,
        exchange_filed: false,
        shareholder_yes: 0,
        shareholder_attending: 0,
        cb_recused: BTreeSet::new(),
        record_shareholders: BTreeMap::new(),
        record_cb_holders: BTreeMap::new(),
        ballots: BTreeMap::new(),
        ballot_closed: false,
        creditor_choice: None,
        buyback_paid_fen: 0,
        cash_residual_by_holder: BTreeMap::new(),
    };
    (config, state)
}

fn k3a_step(
    config: &W15K3aConfigV15,
    state: &W15K3aStateV15,
    at: InstitutionalInstant,
    kind: W15K3aNodeKindV15,
    actor: ActorIdV11,
    action: W15K3aActionV15,
) -> Result<W15K3aStateV15, CbPricingError> {
    let node = W15K3aNodeV15 {
        at,
        kind,
        stages: vec![W15K3aStageV15 {
            actor: actor.clone(),
            actions: vec![(String::from("action"), action.clone())],
        }],
        successors: Vec::new(),
    };
    advance_w15_k3a(config, state, &node, &BTreeMap::from([(actor, action)]))
}

#[test]
fn binary_vote_boundary_and_attendance_are_exact() {
    let structure = ShareholderVoteStructure {
        controlling_stake: 1.0 / 3.0,
        controlling_holds_cb: false,
        minority_attending_stake: 2.0 / 3.0,
        minority_holds_cb_fraction: 0.0,
    };
    assert!(!structure.approves_reset(1.0, -1.0).expect("valid vote"));
    assert!(structure.approves_reset(1.0, 1.0).expect("valid vote"));
    let mut invalid = structure;
    invalid.controlling_stake = 0.75;
    invalid.minority_attending_stake = 0.25 + f64::EPSILON;
    assert!(invalid.approves_reset(1.0, 1.0).is_err());
}

#[test]
fn k3a_six_month_and_state_identities_validate() {
    let (config, state) = fixture();
    validate_w15_k3a_config(&config).expect("valid K3A config");
    validate_w15_k3a_state(&config, &state).expect("valid K3A state");
    let mut bad = config.clone();
    bad.clocks.conversion_from = at(2024, 1, 4);
    assert!(validate_w15_k3a_config(&bad).is_err());
}

#[test]
fn k3a_record_date_overlap_is_recused() {
    let (config, mut state) = fixture();
    state.record_shareholders = config.actors.shareholders.clone();
    state.record_cb_holders = config.actors.cb_holders.clone();
    let node = W15K3aNodeV15 {
        at: config.clocks.vote_at.clone(),
        kind: W15K3aNodeKindV15::Vote,
        stages: vec![W15K3aStageV15 {
            actor: actor("holder"),
            actions: vec![(
                String::from("vote"),
                W15K3aActionV15::VoteDownward { yes: true },
            )],
        }],
        successors: Vec::new(),
    };
    let choices = BTreeMap::from([(actor("holder"), W15K3aActionV15::VoteDownward { yes: true })]);
    assert!(advance_w15_k3a(&config, &state, &node, &choices).is_err());
}

#[test]
fn k3a_conversion_uses_principal_and_closes_title_identity() {
    let (config, state) = fixture();
    let node = W15K3aNodeV15 {
        at: config.clocks.conversion_from.clone(),
        kind: W15K3aNodeKindV15::Conversion,
        stages: vec![W15K3aStageV15 {
            actor: actor("holder"),
            actions: vec![(
                String::from("convert"),
                W15K3aActionV15::Convert {
                    holder: actor("holder"),
                    units: 1,
                    source: W15K3aConversionSourceV15::NewIssue,
                },
            )],
        }],
        successors: Vec::new(),
    };
    let choices = BTreeMap::from([(
        actor("holder"),
        W15K3aActionV15::Convert {
            holder: actor("holder"),
            units: 1,
            source: W15K3aConversionSourceV15::NewIssue,
        },
    )]);
    let next = advance_w15_k3a(&config, &state, &node, &choices).expect("lawful conversion");
    assert_eq!(next.conversion_new_shares, 2);
    assert_eq!(next.converted_cb_units, 1);
    assert_eq!(next.live_cb_units[&actor("holder")], 1);
}

#[test]
fn k3a_v11_tree_has_full_actor_union() {
    let (config, state) = fixture();
    let node = W15K3aNodeV15 {
        at: config.clocks.resolution_at.clone(),
        kind: W15K3aNodeKindV15::Resolution,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(
                String::from("resolve"),
                W15K3aActionV15::ResolveCapitalReduction,
            )],
        }],
        successors: Vec::new(),
    };
    let solved = solve_w15_k3a(&config, &state, &[node]).expect("finite exact game");
    assert!(solved.values_fen.contains_key(&actor("issuer")));
    assert!(solved.values_fen.contains_key(&actor("creditor")));
    assert!(solved.values_fen.contains_key(&actor("holder")));
}

#[test]
fn k3a_conversion_enforces_open_maturity_call_cutoff_and_chronology() {
    let (config, state) = fixture();
    let conversion = |at: InstitutionalInstant| W15K3aNodeV15 {
        at,
        kind: W15K3aNodeKindV15::Conversion,
        stages: vec![W15K3aStageV15 {
            actor: actor("holder"),
            actions: vec![(
                String::from("convert"),
                W15K3aActionV15::Convert {
                    holder: actor("holder"),
                    units: 1,
                    source: W15K3aConversionSourceV15::NewIssue,
                },
            )],
        }],
        successors: Vec::new(),
    };
    let choices = BTreeMap::from([(
        actor("holder"),
        W15K3aActionV15::Convert {
            holder: actor("holder"),
            units: 1,
            source: W15K3aConversionSourceV15::NewIssue,
        },
    )]);
    assert!(advance_w15_k3a(&config, &state, &conversion(at(2024, 7, 2)), &choices).is_err());
    assert!(advance_w15_k3a(&config, &state, &conversion(at(2024, 12, 2)), &choices).is_err());
    assert!(advance_w15_k3a(&config, &state, &conversion(at(2025, 1, 4)), &choices).is_err());
    let first = advance_w15_k3a(
        &config,
        &state,
        &conversion(config.clocks.conversion_from.clone()),
        &choices,
    )
    .expect("conversion at the released open session");
    assert!(
        advance_w15_k3a(
            &config,
            &first,
            &conversion(config.clocks.conversion_from.clone()),
            &choices,
        )
        .is_err()
    );
    let mut bad_issue = config.clone();
    bad_issue.clocks.issue_end = bad_issue.clocks.conversion_from.clone();
    bad_issue.clocks.issue_end.date = bad_issue.clocks.conversion_from.date.add_days(1);
    assert!(validate_w15_k3a_config(&bad_issue).is_err());
}

#[test]
fn k3a_creditor_deadlines_block_cancellation_and_early_repay_closes_cash() {
    let (config, mut state) = fixture();
    state.egm_resolved = true;
    state.notice_sent = true;
    state.announcement_published = true;
    let demand = W15K3aNodeV15 {
        at: at(2024, 1, 21),
        kind: W15K3aNodeKindV15::CreditorDemand,
        stages: vec![W15K3aStageV15 {
            actor: actor("creditor"),
            actions: vec![(
                String::from("demand-guarantee"),
                W15K3aActionV15::Demand(W15K3aCreditorChoiceV15::DemandGuarantee),
            )],
        }],
        successors: Vec::new(),
    };
    let demand_choice = BTreeMap::from([(
        actor("creditor"),
        W15K3aActionV15::Demand(W15K3aCreditorChoiceV15::DemandGuarantee),
    )]);
    let demanded = advance_w15_k3a(&config, &state, &demand, &demand_choice)
        .expect("creditor demand inside the 45-day window");
    let cancel = W15K3aNodeV15 {
        at: at(2024, 2, 1),
        kind: W15K3aNodeKindV15::Cancellation,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(
                String::from("cancel"),
                W15K3aActionV15::CancelTreasury { shares: 1 },
            )],
        }],
        successors: Vec::new(),
    };
    let cancel_choice = BTreeMap::from([(
        actor("board"),
        W15K3aActionV15::CancelTreasury { shares: 1 },
    )]);
    assert!(advance_w15_k3a(&config, &demanded, &cancel, &cancel_choice).is_err());

    let offer = W15K3aNodeV15 {
        at: at(2024, 2, 1),
        kind: W15K3aNodeKindV15::Cancellation,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(
                String::from("guarantee"),
                W15K3aActionV15::OfferGuarantee { fen: 40 },
            )],
        }],
        successors: Vec::new(),
    };
    let offer_choice =
        BTreeMap::from([(actor("board"), W15K3aActionV15::OfferGuarantee { fen: 40 })]);
    let guaranteed = advance_w15_k3a(&config, &demanded, &offer, &offer_choice)
        .expect("guarantee locks the exact protected slice");
    assert_eq!(guaranteed.guarantee_fen, ExactRatio::integer(40));
    assert_eq!(guaranteed.unresolved_claim_fen, ExactRatio::integer(60));
    let settle = W15K3aNodeV15 {
        at: at(2024, 2, 2),
        kind: W15K3aNodeKindV15::Settlement,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(String::from("early"), W15K3aActionV15::EarlyRepay)],
        }],
        successors: Vec::new(),
    };
    let settled = advance_w15_k3a(
        &config,
        &guaranteed,
        &settle,
        &BTreeMap::from([(actor("board"), W15K3aActionV15::EarlyRepay)]),
    )
    .expect("early repayment transfers the unresolved claim");
    assert_eq!(settled.creditor_paid_fen, ExactRatio::integer(60));
    assert_eq!(settled.unresolved_claim_fen, ExactRatio::integer(0));
    validate_w15_k3a_state(&config, &settled).expect("claim and cash conservation");
    assert_eq!(settled.cash_fen[&actor("issuer")], 9_900);
    assert_eq!(settled.cash_fen[&actor("creditor")], 10_060);
}

#[test]
fn k3a_buyback_is_issuer_to_owner_and_respects_treasury_cap() {
    let (config, mut state) = fixture();
    state.announcement_published = true;
    let node = W15K3aNodeV15 {
        at: config.clocks.buyback_at.clone(),
        kind: W15K3aNodeKindV15::Buyback,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(
                String::from("buy"),
                W15K3aActionV15::Buyback {
                    owner: actor("holder"),
                    shares: 1,
                    price_fen: 100,
                },
            )],
        }],
        successors: Vec::new(),
    };
    let next = advance_w15_k3a(
        &config,
        &state,
        &node,
        &BTreeMap::from([(
            actor("board"),
            W15K3aActionV15::Buyback {
                owner: actor("holder"),
                shares: 1,
                price_fen: 100,
            },
        )]),
    )
    .expect("board may execute an owner buyback");
    assert_eq!(next.cash_fen[&actor("issuer")], 9_900);
    assert_eq!(next.cash_fen[&actor("holder")], 10_100);
    assert_eq!(next.registered_shares[&actor("holder")], 99);
    assert_eq!(next.treasury_shares, 1);
    assert_eq!(next.buyback_paid_fen, 100);
    assert!(u128::from(next.treasury_shares) * 10 <= u128::from(config.issued_shares));
}

#[test]
fn k3a_largest_remainder_treasury_split_fractional_cash_and_antidilution_are_exact() {
    let (mut config, mut state) = fixture();
    let other = actor("other");
    config.purpose = W15K3aPurposeV15::CapitalReduction;
    config.actors.shareholders = BTreeMap::from([(actor("holder"), 50), (other.clone(), 49)]);
    config.initial_registered_shares = BTreeMap::from([(actor("holder"), 50), (other.clone(), 49)]);
    config.initial_treasury_lots = BTreeMap::from([(String::from("seed"), 1)]);
    config.reduction_target_shares = 5;
    config.reduction_denominator = 100;
    config.initial_cash_fen.insert(other.clone(), 10_000);
    state.cash_fen.insert(other.clone(), 10_000);
    state.registered_shares = BTreeMap::from([(actor("holder"), 50), (other.clone(), 49)]);
    state.treasury_shares = 1;
    state.treasury_lots = config.initial_treasury_lots.clone();
    state.announcement_published = true;
    validate_w15_k3a_state(&config, &state).expect("capital-reduction fixture");

    let buy = |at: InstitutionalInstant, owner: ActorIdV11, shares: u64| W15K3aNodeV15 {
        at,
        kind: W15K3aNodeKindV15::Buyback,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(
                format!("buy-{shares}"),
                W15K3aActionV15::Buyback {
                    owner,
                    shares,
                    price_fen: 1,
                },
            )],
        }],
        successors: Vec::new(),
    };
    let buy_one = W15K3aActionV15::Buyback {
        owner: actor("holder"),
        shares: 2,
        price_fen: 1,
    };
    state = advance_w15_k3a(
        &config,
        &state,
        &buy(config.clocks.buyback_at.clone(), actor("holder"), 2),
        &BTreeMap::from([(actor("board"), buy_one)]),
    )
    .expect("holder gets floor of 2.45");
    let buy_two = W15K3aActionV15::Buyback {
        owner: other.clone(),
        shares: 2,
        price_fen: 1,
    };
    state = advance_w15_k3a(
        &config,
        &state,
        &buy(at(2024, 1, 23), other.clone(), 2),
        &BTreeMap::from([(actor("board"), buy_two)]),
    )
    .expect("other receives the largest remainder");
    assert_eq!(state.treasury_shares, 5);

    let (mut treasury_config, mut treasury_state) = fixture();
    treasury_config.initial_registered_shares = BTreeMap::from([(actor("holder"), 99)]);
    treasury_config.initial_treasury_lots = BTreeMap::from([(String::from("lot-a"), 1)]);
    treasury_state.registered_shares = BTreeMap::from([(actor("holder"), 99)]);
    treasury_state.treasury_shares = 1;
    treasury_state.treasury_lots = treasury_config.initial_treasury_lots.clone();
    validate_w15_k3a_state(&treasury_config, &treasury_state).expect("partial treasury fixture");
    let conversion = W15K3aNodeV15 {
        at: treasury_config.clocks.conversion_from.clone(),
        kind: W15K3aNodeKindV15::Conversion,
        stages: vec![W15K3aStageV15 {
            actor: actor("holder"),
            actions: vec![(
                String::from("convert"),
                W15K3aActionV15::Convert {
                    holder: actor("holder"),
                    units: 1,
                    source: W15K3aConversionSourceV15::TreasuryFirst,
                },
            )],
        }],
        successors: Vec::new(),
    };
    treasury_state = advance_w15_k3a(
        &treasury_config,
        &treasury_state,
        &conversion,
        &BTreeMap::from([(
            actor("holder"),
            W15K3aActionV15::Convert {
                holder: actor("holder"),
                units: 1,
                source: W15K3aConversionSourceV15::TreasuryFirst,
            },
        )]),
    )
    .expect("TreasuryFirst issues only the shortfall");
    assert_eq!(treasury_state.conversion_treasury_shares, 1);
    assert_eq!(treasury_state.conversion_new_shares, 1);
    assert_eq!(treasury_state.treasury_shares, 0);

    let (mut anti_config, mut anti_state) = fixture();
    anti_config.purpose = W15K3aPurposeV15::CapitalReduction;
    anti_config.reduction_target_shares = 1;
    anti_config.reduction_denominator = 100;
    anti_state.announcement_published = true;
    anti_state.strike_fen = ExactRatio::integer(60);
    anti_state.registered_shares.insert(actor("holder"), 99);
    anti_state.cancelled_shares = 1;
    anti_state.buyback_paid_fen = 30;
    let adjust = W15K3aNodeV15 {
        at: anti_config.clocks.effective_at.clone(),
        kind: W15K3aNodeKindV15::Vote,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(
                String::from("adjust"),
                W15K3aActionV15::AdjustStrike {
                    movement: W15K3aStrikeMoveV15::Upward,
                },
            )],
        }],
        successors: Vec::new(),
    };
    anti_state = advance_w15_k3a(
        &anti_config,
        &anti_state,
        &adjust,
        &BTreeMap::from([(
            actor("board"),
            W15K3aActionV15::AdjustStrike {
                movement: W15K3aStrikeMoveV15::Upward,
            },
        )]),
    )
    .expect("mechanical accretive anti-dilution adjustment");
    assert_eq!(anti_state.strike_fen, ExactRatio::new(5970, 99).unwrap());
    let fractional_conversion = W15K3aNodeV15 {
        at: anti_config.clocks.conversion_from.clone(),
        kind: W15K3aNodeKindV15::Conversion,
        stages: vec![W15K3aStageV15 {
            actor: actor("holder"),
            actions: vec![(
                String::from("convert"),
                W15K3aActionV15::Convert {
                    holder: actor("holder"),
                    units: 1,
                    source: W15K3aConversionSourceV15::NewIssue,
                },
            )],
        }],
        successors: Vec::new(),
    };
    anti_state = advance_w15_k3a(
        &anti_config,
        &anti_state,
        &fractional_conversion,
        &BTreeMap::from([(
            actor("holder"),
            W15K3aActionV15::Convert {
                holder: actor("holder"),
                units: 1,
                source: W15K3aConversionSourceV15::NewIssue,
            },
        )]),
    )
    .expect("fractional conversion cash-in-lieu");
    assert!(anti_state.cash_residual_fen.values().all(|value| {
        value.numerator >= 0
            && value
                .checked_cmp(&ExactValueV11::from_fen(1).unwrap())
                .unwrap()
                .is_lt()
    }));
    assert_eq!(
        anti_state.cash_residual_by_holder[&actor("holder")],
        ExactValueV11::new(1310, 33).unwrap()
    );
}

#[test]
fn k3a_record_date_recusal_and_two_thirds_boundary_are_exact() {
    let (mut config, mut state) = fixture();
    let voter_a = actor("voter-a");
    let voter_b = actor("voter-b");
    config.actors.shareholders = BTreeMap::from([
        (actor("holder"), 1),
        (voter_a.clone(), 1),
        (voter_b.clone(), 2),
    ]);
    config.initial_registered_shares = BTreeMap::from([
        (actor("holder"), 50),
        (voter_a.clone(), 25),
        (voter_b.clone(), 25),
    ]);
    for id in [&voter_a, &voter_b] {
        config.initial_cash_fen.insert(id.clone(), 10_000);
        state.cash_fen.insert(id.clone(), 10_000);
    }
    state.registered_shares = config.initial_registered_shares.clone();
    state.record_shareholders = config.actors.shareholders.clone();
    state.record_cb_holders = config.actors.cb_holders.clone();
    let recused = W15K3aNodeV15 {
        at: config.clocks.vote_at.clone(),
        kind: W15K3aNodeKindV15::Vote,
        stages: vec![W15K3aStageV15 {
            actor: actor("holder"),
            actions: vec![(
                String::from("vote"),
                W15K3aActionV15::VoteDownward { yes: true },
            )],
        }],
        successors: Vec::new(),
    };
    assert!(
        advance_w15_k3a(
            &config,
            &state,
            &recused,
            &BTreeMap::from([(actor("holder"), W15K3aActionV15::VoteDownward { yes: true })]),
        )
        .is_err()
    );
    let ballots = W15K3aNodeV15 {
        at: config.clocks.vote_at.clone(),
        kind: W15K3aNodeKindV15::Vote,
        stages: vec![
            W15K3aStageV15 {
                actor: voter_a.clone(),
                actions: vec![(
                    String::from("vote"),
                    W15K3aActionV15::VoteDownward { yes: false },
                )],
            },
            W15K3aStageV15 {
                actor: voter_b.clone(),
                actions: vec![(
                    String::from("vote"),
                    W15K3aActionV15::VoteDownward { yes: true },
                )],
            },
        ],
        successors: Vec::new(),
    };
    state = advance_w15_k3a(
        &config,
        &state,
        &ballots,
        &BTreeMap::from([
            (
                voter_a.clone(),
                W15K3aActionV15::VoteDownward { yes: false },
            ),
            (voter_b.clone(), W15K3aActionV15::VoteDownward { yes: true }),
        ]),
    )
    .expect("non-recused ballots are recorded");
    let adjust = W15K3aNodeV15 {
        at: config.clocks.effective_at.clone(),
        kind: W15K3aNodeKindV15::Vote,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(
                String::from("adjust"),
                W15K3aActionV15::AdjustStrike {
                    movement: W15K3aStrikeMoveV15::Downward,
                },
            )],
        }],
        successors: Vec::new(),
    };
    state = advance_w15_k3a(
        &config,
        &state,
        &adjust,
        &BTreeMap::from([(
            actor("board"),
            W15K3aActionV15::AdjustStrike {
                movement: W15K3aStrikeMoveV15::Downward,
            },
        )]),
    )
    .expect("3*yes == 2*attending passes exactly");
    assert_eq!(state.shareholder_yes, 2);
    assert_eq!(state.shareholder_attending, 3);
    assert_eq!(state.strike_fen, ExactRatio::integer(10));
}

#[test]
fn k3a_deferred_failed_ballot_prunes_adjustment_and_dead_stage_prefixes() {
    let (mut config, mut state) = fixture();
    config.actors.shareholders = BTreeMap::from([(actor("voter"), 100)]);
    config.initial_registered_shares = config.actors.shareholders.clone();
    config.initial_cash_fen.insert(actor("voter"), 10_000);
    state.cash_fen.insert(actor("voter"), 10_000);
    state.registered_shares = config.initial_registered_shares.clone();
    let adjustment = W15K3aActionV15::AdjustStrike {
        movement: W15K3aStrikeMoveV15::Downward,
    };
    // Exercise both a dead later-stage menu and a failed last-stage adjustment.
    for issuer_first in [true, false] {
        let mut stages = vec![
            W15K3aStageV15 {
                actor: actor("issuer"),
                actions: vec![
                    ("adjust".into(), adjustment.clone()),
                    ("wait".into(), W15K3aActionV15::Wait),
                ],
            },
            W15K3aStageV15 {
                actor: actor("voter"),
                actions: vec![("no".into(), W15K3aActionV15::VoteDownward { yes: false })],
            },
        ];
        if !issuer_first {
            stages.reverse();
        }
        let mut nodes = vec![
            W15K3aNodeV15 {
                at: config.clocks.resolution_at.clone(),
                kind: W15K3aNodeKindV15::Resolution,
                stages: vec![],
                successors: vec![ExactEdgeV11 {
                    child: 1,
                    probability: ExactRatio::integer(1),
                    discount: ExactRatio::integer(1),
                }],
            },
            W15K3aNodeV15 {
                at: config.clocks.effective_at.clone(),
                kind: W15K3aNodeKindV15::Vote,
                stages,
                successors: vec![],
            },
        ];
        let direct = advance_w15_k3a(
            &config,
            &state,
            &nodes[1],
            &BTreeMap::from([
                (actor("issuer"), adjustment.clone()),
                (actor("voter"), W15K3aActionV15::VoteDownward { yes: false }),
            ]),
        )
        .unwrap_err();
        assert!(
            direct.to_string().contains("strike vote is not approved"),
            "{direct}"
        );
        let solved = solve_w15_k3a(&config, &state, &nodes).unwrap();
        assert_eq!(solved.policy.choices.len(), 2);
        assert!(solved.policy.choices.iter().all(|(key, action)| {
            action
                == if key.actor == actor("issuer") {
                    "wait"
                } else {
                    "no"
                }
        }));
        let report = verify_w15_k3a_deviation(&config, &state, &nodes, &solved.policy).unwrap();
        assert_eq!(report.certificate.coverage, ExactCoverageV11::Complete);
        assert_eq!(report.certificate.epsilon_equilibrium, Some(true));
        let issuer_stage = usize::from(!issuer_first);
        nodes[1].stages[issuer_stage].actions.truncate(1);
        assert!(
            solve_w15_k3a(&config, &state, &nodes)
                .unwrap_err()
                .to_string()
                .contains("empty feasible menu")
        );
        // A surviving ballot combination must not be discarded with the failed one.
        nodes[1].stages[1 - issuer_stage]
            .actions
            .push(("yes".into(), W15K3aActionV15::VoteDownward { yes: true }));
        let solved = solve_w15_k3a(&config, &state, &nodes).unwrap();
        assert_eq!(solved.policy.choices.len(), 2);
        assert_eq!(
            verify_w15_k3a_deviation(&config, &state, &nodes, &solved.policy)
                .unwrap()
                .certificate
                .epsilon_equilibrium,
            Some(true)
        );
    }
}

#[test]
fn k3a_node_menus_require_sorted_ids_and_actor_union_is_stable() {
    let (config, state) = fixture();
    let unsorted = W15K3aNodeV15 {
        at: config.clocks.resolution_at.clone(),
        kind: W15K3aNodeKindV15::Resolution,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![
                (String::from("z"), W15K3aActionV15::ResolveCapitalReduction),
                (String::from("a"), W15K3aActionV15::ResolveCapitalReduction),
            ],
        }],
        successors: Vec::new(),
    };
    assert!(solve_w15_k3a(&config, &state, &[unsorted]).is_err());
    let sorted = W15K3aNodeV15 {
        at: config.clocks.resolution_at.clone(),
        kind: W15K3aNodeKindV15::Resolution,
        stages: vec![W15K3aStageV15 {
            actor: actor("board"),
            actions: vec![(
                String::from("resolve"),
                W15K3aActionV15::ResolveCapitalReduction,
            )],
        }],
        successors: Vec::new(),
    };
    let solved = solve_w15_k3a(&config, &state, &[sorted]).expect("sorted menu");
    assert!(solved.values_fen.contains_key(&actor("issuer")));
    assert!(solved.values_fen.contains_key(&actor("board")));
    assert!(solved.values_fen.contains_key(&actor("creditor")));
    assert!(solved.values_fen.contains_key(&actor("holder")));
}

#[test]
fn k3a_equilibrium_has_zero_deviation_and_suboptimal_buyback_is_rejected() {
    let (config, mut state) = fixture();
    state.announcement_published = false;
    let nodes = vec![
        W15K3aNodeV15 {
            at: config.clocks.resolution_at.clone(),
            kind: W15K3aNodeKindV15::Resolution,
            stages: vec![W15K3aStageV15 {
                actor: actor("board"),
                actions: vec![(
                    String::from("resolve"),
                    W15K3aActionV15::ResolveCapitalReduction,
                )],
            }],
            successors: vec![ExactEdgeV11 {
                child: 1,
                probability: ExactRatio::integer(1),
                discount: ExactRatio::integer(1),
            }],
        },
        W15K3aNodeV15 {
            at: at(2024, 1, 5),
            kind: W15K3aNodeKindV15::CreditorNotice,
            stages: vec![W15K3aStageV15 {
                actor: actor("board"),
                actions: vec![(String::from("notice"), W15K3aActionV15::SendCreditorNotice)],
            }],
            successors: vec![ExactEdgeV11 {
                child: 2,
                probability: ExactRatio::integer(1),
                discount: ExactRatio::integer(1),
            }],
        },
        W15K3aNodeV15 {
            at: at(2024, 1, 6),
            kind: W15K3aNodeKindV15::Announcement,
            stages: vec![W15K3aStageV15 {
                actor: actor("board"),
                actions: vec![(
                    String::from("announcement"),
                    W15K3aActionV15::PublishAnnouncement,
                )],
            }],
            successors: vec![ExactEdgeV11 {
                child: 3,
                probability: ExactRatio::integer(1),
                discount: ExactRatio::integer(1),
            }],
        },
        W15K3aNodeV15 {
            at: at(2024, 1, 7),
            kind: W15K3aNodeKindV15::CreditorDemand,
            stages: vec![W15K3aStageV15 {
                actor: actor("creditor"),
                actions: vec![
                    (
                        String::from("a-wait"),
                        W15K3aActionV15::Demand(W15K3aCreditorChoiceV15::Wait),
                    ),
                    (
                        String::from("z-waive"),
                        W15K3aActionV15::Demand(W15K3aCreditorChoiceV15::Waive),
                    ),
                ],
            }],
            successors: vec![ExactEdgeV11 {
                child: 4,
                probability: ExactRatio::integer(1),
                discount: ExactRatio::integer(1),
            }],
        },
        W15K3aNodeV15 {
            at: config.clocks.buyback_at.clone(),
            kind: W15K3aNodeKindV15::Buyback,
            stages: vec![W15K3aStageV15 {
                actor: actor("holder"),
                actions: vec![
                    (
                        String::from("a-low"),
                        W15K3aActionV15::Buyback {
                            owner: actor("holder"),
                            shares: 1,
                            price_fen: 10,
                        },
                    ),
                    (
                        String::from("b-high"),
                        W15K3aActionV15::Buyback {
                            owner: actor("holder"),
                            shares: 1,
                            price_fen: 20,
                        },
                    ),
                ],
            }],
            successors: Vec::new(),
        },
    ];
    let solved = solve_w15_k3a(&config, &state, &nodes).expect("finite exact buyback game");
    let report = verify_w15_k3a_deviation(&config, &state, &nodes, &solved.policy)
        .expect("solver policy is an exact equilibrium");
    assert_eq!(report.max_unilateral_deviation_fen, ExactRatio::integer(0));
    let mut suboptimal = solved.policy.clone();
    for action in suboptimal.choices.values_mut() {
        if action == "b-high" {
            *action = String::from("a-low");
        }
    }
    assert!(verify_w15_k3a_deviation(&config, &state, &nodes, &suboptimal).is_err());
}

#[test]
fn dyadic_votes_preserve_subnormal_boundaries_and_recusal_products() {
    let tiny = f64::from_bits(1);
    for unit in [
        tiny,
        f64::from_bits((1u64 << 52) - 1),
        f64::MIN_POSITIVE,
        2.0f64.powi(-700),
        2.0f64.powi(-64),
        0.25,
    ] {
        let mut vote = ShareholderVoteStructure {
            controlling_stake: 2.0 * unit,
            controlling_holds_cb: false,
            minority_attending_stake: unit,
            minority_holds_cb_fraction: 0.0,
        };
        assert!(vote.approves_reset(1.0, -1.0).unwrap(), "{unit:e}");
        assert!(!vote.approves_reset(-1.0, 1.0).unwrap(), "{unit:e}");
        vote.controlling_stake = f64::from_bits((2.0 * unit).to_bits() - 1);
        assert!(!vote.approves_reset(1.0, -1.0).unwrap(), "{unit:e}");

        vote.controlling_stake = unit;
        vote.minority_attending_stake = 2.0 * unit;
        assert!(vote.approves_reset(-1.0, 1.0).unwrap(), "{unit:e}");
        // Even the smallest CB ownership fraction breaks exact two-thirds.
        vote.minority_holds_cb_fraction = tiny;
        assert!(!vote.approves_reset(-1.0, 1.0).unwrap(), "{unit:e}");

        vote.controlling_holds_cb = true;
        vote.minority_holds_cb_fraction = f64::from_bits(1.0f64.to_bits() - 1);
        assert!(vote.approves_reset(-1.0, 1.0).unwrap(), "{unit:e}");
        assert!(!vote.approves_reset(1.0, 0.0).unwrap(), "{unit:e}");
        vote.minority_holds_cb_fraction = 1.0;
        assert!(!vote.approves_reset(1.0, 1.0).unwrap(), "{unit:e}");
    }
}

#[test]
fn dyadic_attendance_rejects_hidden_excess_and_handles_full_limb_carries() {
    for excess in [f64::from_bits(1), f64::MIN_POSITIVE, 1.0] {
        for (controlling, minority) in [(1.0, excess), (excess, 1.0)] {
            let vote = ShareholderVoteStructure {
                controlling_stake: controlling,
                controlling_holds_cb: false,
                minority_attending_stake: minority,
                minority_holds_cb_fraction: 0.0,
            };
            assert!(vote.approves_reset(1.0, 1.0).is_err());
        }
    }
    let below_one = f64::from_bits(1.0f64.to_bits() - 1);
    let gap = 2.0f64.powi(-53);
    for (controlling, minority, approves) in [
        (1.0, 0.0, true),
        (0.0, 1.0, true),
        (0.0, 0.0, false),
        (below_one, gap, true),
        (gap, below_one, true),
    ] {
        let vote = ShareholderVoteStructure {
            controlling_stake: controlling,
            controlling_holds_cb: false,
            minority_attending_stake: minority,
            minority_holds_cb_fraction: 0.0,
        };
        assert_eq!(vote.approves_reset(1.0, 1.0).unwrap(), approves);
    }
}

#[test]
fn k3a_statutory_records_are_separate_ordered_and_one_shot() {
    let (mut config, mut state) = fixture();
    config.purpose = W15K3aPurposeV15::CapitalReduction;
    config.reduction_target_shares = 1;
    config.reduction_denominator = 100;
    let resolution = W15K3aNodeKindV15::Resolution;
    let records = [
        W15K3aActionV15::ResolveCapitalReduction,
        W15K3aActionV15::FileCsrcCapitalReduction,
        W15K3aActionV15::FileExchangeCapitalReduction,
    ];
    for (i, action) in records.iter().enumerate() {
        let when = at(2024, 1, 4 + i as u8);
        for later in &records[i + 1..] {
            assert!(
                k3a_step(
                    &config,
                    &state,
                    when.clone(),
                    resolution,
                    actor("board"),
                    later.clone(),
                )
                .is_err()
            );
        }
        assert!(
            k3a_step(
                &config,
                &state,
                when.clone(),
                resolution,
                actor("holder"),
                action.clone(),
            )
            .is_err()
        );
        assert!(
            k3a_step(
                &config,
                &state,
                when.clone(),
                W15K3aNodeKindV15::Vote,
                actor("board"),
                action.clone(),
            )
            .is_err()
        );
        state = k3a_step(
            &config,
            &state,
            when,
            resolution,
            actor("board"),
            action.clone(),
        )
        .expect("each statutory record has its own transition");
        assert_eq!(
            (state.egm_resolved, state.csrc_filed, state.exchange_filed),
            (true, i >= 1, i >= 2),
        );
        assert!(
            k3a_step(
                &config,
                &state,
                at(2024, 1, 5 + i as u8),
                resolution,
                actor("board"),
                action.clone(),
            )
            .is_err()
        );
    }
    for (egm, csrc, exchange) in [(false, true, false), (true, false, true)] {
        let mut invalid = state.clone();
        invalid.egm_resolved = egm;
        invalid.csrc_filed = csrc;
        invalid.exchange_filed = exchange;
        assert!(validate_w15_k3a_state(&config, &invalid).is_err());
    }
}

#[test]
fn k3a_cancellation_requires_all_records_and_the_full_creditor_window() {
    let (mut config, mut state) = fixture();
    config.purpose = W15K3aPurposeV15::CapitalReduction;
    config.reduction_target_shares = 1;
    config.reduction_denominator = 100;
    config.clocks.buyback_at = at(2024, 3, 1);
    config.clocks.cancel_by = config.clocks.buyback_at.date.add_days(10);
    for (when, kind, action) in [
        (
            at(2024, 1, 4),
            W15K3aNodeKindV15::Resolution,
            W15K3aActionV15::ResolveCapitalReduction,
        ),
        (
            at(2024, 1, 5),
            W15K3aNodeKindV15::Resolution,
            W15K3aActionV15::FileCsrcCapitalReduction,
        ),
        (
            at(2024, 1, 6),
            W15K3aNodeKindV15::Resolution,
            W15K3aActionV15::FileExchangeCapitalReduction,
        ),
        (
            at(2024, 1, 10),
            W15K3aNodeKindV15::CreditorNotice,
            W15K3aActionV15::SendCreditorNotice,
        ),
        (
            at(2024, 1, 20),
            W15K3aNodeKindV15::Announcement,
            W15K3aActionV15::PublishAnnouncement,
        ),
        (
            config.clocks.buyback_at.clone(),
            W15K3aNodeKindV15::Buyback,
            W15K3aActionV15::Buyback {
                owner: actor("holder"),
                shares: 1,
                price_fen: 1,
            },
        ),
    ] {
        state = k3a_step(&config, &state, when, kind, actor("board"), action).unwrap();
    }
    let cancel = |state: &W15K3aStateV15, when| {
        k3a_step(
            &config,
            state,
            when,
            W15K3aNodeKindV15::Cancellation,
            actor("board"),
            W15K3aActionV15::CancelTreasury { shares: 1 },
        )
    };
    assert_eq!(
        config.clocks.creditor_announcement_deadline,
        config.clocks.announcement_by.add_days(45),
    );
    for when in [at(2024, 3, 4), at(2024, 3, 5)] {
        assert!(cancel(&state, when).is_err(), "creditors may still demand");
    }
    for (egm, csrc, exchange) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
    ] {
        let mut missing = state.clone();
        missing.egm_resolved = egm;
        missing.csrc_filed = csrc;
        missing.exchange_filed = exchange;
        validate_w15_k3a_state(&config, &missing).unwrap();
        assert!(cancel(&missing, at(2024, 3, 6)).is_err());
    }
    let mut demanded = state.clone();
    demanded.creditor_choice = Some(W15K3aCreditorChoiceV15::DemandRepayment);
    assert!(cancel(&demanded, at(2024, 3, 6)).is_err());
    assert!(cancel(&state, at(2024, 3, 12)).is_err());
    for when in [at(2024, 3, 6), at(2024, 3, 11)] {
        let cancelled = cancel(&state, when).expect("protected cancellation before its deadline");
        assert_eq!(cancelled.cancelled_shares, 1);
        assert_eq!(cancelled.treasury_shares, 0);
        validate_w15_k3a_state(&config, &cancelled).unwrap();
    }
}

#[test]
fn k3a_cash_in_lieu_is_funded_conserved_and_valued_once_per_holder() {
    let (mut config, mut initial) = fixture();
    let holder = actor("holder");
    let other = actor("other");
    config.initial_cb_units = 3;
    config.actors.cb_holders.insert(other.clone(), 1);
    config.initial_cash_fen.insert(other.clone(), 10_000);
    config.initial_strike_fen = ExactRatio::new(151, 3).unwrap();
    initial.cash_fen.insert(other.clone(), 10_000);
    initial.live_cb_units = config.actors.cb_holders.clone();
    initial.strike_fen = config.initial_strike_fen.clone();
    initial.cash_fen.insert(holder.clone(), 9_999);
    initial
        .cash_residual_fen
        .insert(holder.clone(), ExactValueV11::new(1, 3).unwrap());
    initial
        .cash_residual_fen
        .insert(actor("issuer"), ExactValueV11::new(2, 3).unwrap());
    validate_w15_k3a_state(&config, &initial).unwrap();

    let mut nodes = vec![W15K3aNodeV15 {
        at: config.clocks.resolution_at.clone(),
        kind: W15K3aNodeKindV15::Resolution,
        stages: Vec::new(),
        successors: Vec::new(),
    }];
    let mut state = initial.clone();
    for (sequence, owner) in [&holder, &holder, &other].into_iter().enumerate() {
        let mut when = config.clocks.conversion_from.clone();
        when.sequence = sequence as u32;
        let action = W15K3aActionV15::Convert {
            holder: owner.clone(),
            units: 1,
            source: W15K3aConversionSourceV15::NewIssue,
        };
        let node = W15K3aNodeV15 {
            at: when,
            kind: W15K3aNodeKindV15::Conversion,
            stages: vec![W15K3aStageV15 {
                actor: owner.clone(),
                actions: vec![(String::from("convert"), action.clone())],
            }],
            successors: Vec::new(),
        };
        state = advance_w15_k3a(
            &config,
            &state,
            &node,
            &BTreeMap::from([(owner.clone(), action)]),
        )
        .expect("fractional cash-in-lieu remains in its own funded ledger");
        nodes.push(node);
    }
    let nonterminal_nodes = nodes.len() - 1;
    for (index, node) in nodes.iter_mut().enumerate().take(nonterminal_nodes) {
        node.successors = vec![ExactEdgeV11 {
            child: index + 1,
            probability: ExactRatio::integer(1),
            discount: ExactRatio::integer(1),
        }];
    }
    assert_eq!(
        state.cash_residual_by_holder,
        BTreeMap::from([
            (holder.clone(), ExactValueV11::new(298, 3).unwrap()),
            (other.clone(), ExactValueV11::new(149, 3).unwrap()),
        ]),
    );
    assert_eq!(state.cash_fen[&holder], 9_999);
    assert_eq!(
        state.cash_residual_fen[&holder],
        ExactValueV11::new(1, 3).unwrap()
    );
    assert_eq!(state.cash_fen[&other], 10_000);
    assert_eq!(state.cash_fen[&actor("issuer")], 9_851);
    assert_eq!(
        state.cash_residual_fen[&actor("issuer")],
        ExactValueV11::new(2, 3).unwrap(),
    );
    validate_w15_k3a_state(&config, &state).unwrap();
    let mut missing = state.clone();
    missing.cash_residual_by_holder.remove(&holder);
    assert!(validate_w15_k3a_state(&config, &missing).is_err());
    let mut duplicated = state.clone();
    *duplicated.cash_fen.get_mut(&holder).unwrap() += 1;
    assert!(validate_w15_k3a_state(&config, &duplicated).is_err());

    let solved = solve_w15_k3a(&config, &initial, &nodes).unwrap();
    assert_eq!(
        solved.values_fen[&holder],
        ExactValueV11::new(30_602, 3).unwrap()
    );
    assert_eq!(
        solved.values_fen[&other],
        ExactValueV11::new(30_152, 3).unwrap()
    );
    assert_eq!(
        solved.values_fen[&actor("issuer")],
        ExactValueV11::new(29_255, 3).unwrap(),
    );
    let total = solved
        .values_fen
        .values()
        .fold(ExactValueV11::from_fen(0).unwrap(), |total, value| {
            total.checked_add(value).unwrap()
        });
    assert_eq!(total, ExactValueV11::from_fen(50_103).unwrap());
    verify_w15_k3a_deviation(&config, &initial, &nodes, &solved.policy)
        .expect("terminal wealth and deviations use the same exact balances");

    config.initial_cash_fen.insert(actor("issuer"), 1);
    initial.cash_fen.insert(actor("issuer"), 1);
    assert!(
        k3a_step(
            &config,
            &initial,
            config.clocks.conversion_from.clone(),
            W15K3aNodeKindV15::Conversion,
            holder.clone(),
            W15K3aActionV15::Convert {
                holder,
                units: 1,
                source: W15K3aConversionSourceV15::NewIssue,
            },
        )
        .is_err(),
    );
}

#[test]
fn ah_actor_union_includes_all_configured_rights_payers_and_withholding_owners() {
    let opening = AhConnectStateV14 {
        last_at: None,
        cash: BTreeMap::new(),
        stock: Vec::new(),
        units: BTreeMap::new(),
        retired_units: BTreeMap::new(),
        strikes: BTreeMap::new(),
        deliveries: Vec::new(),
        fruits: Vec::new(),
        loans: Vec::new(),
        pending_cash: BTreeMap::new(),
        pending_stock: BTreeMap::new(),
        rights: BTreeMap::new(),
        windows: BTreeMap::new(),
        record_votes: BTreeMap::new(),
        recused: BTreeSet::new(),
        ballots: BTreeMap::new(),
        proposals: BTreeSet::new(),
        announced_calls: BTreeSet::new(),
        waived_calls: BTreeSet::new(),
        used_quote_shares: BTreeMap::new(),
        processed: BTreeSet::new(),
    };
    let session = AhConnectSessionV14 {
        at: at(2024, 7, 1),
        open: BTreeSet::new(),
        published_source_id: String::from("session"),
    };
    let mut config = AhConnectConfigV14 {
        calendar_regime: AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        mainland_venue: Venue::Sse,
        sessions: vec![session.clone()],
        roles: BTreeMap::new(),
        allowed_routes: BTreeMap::new(),
        series: Vec::new(),
        dividends: Vec::new(),
        rights: Vec::new(),
        antidilution: Vec::new(),
        fx: Vec::new(),
        windows: Vec::new(),
        meetings: Vec::new(),
        calls: Vec::new(),
        loan_offers: Vec::new(),
        opening,
        limits: limits(),
        max_actions_per_stage: 1,
    };
    for suffix in ["a", "b"] {
        config.rights.push(AhConnectRightsV14 {
            event_id: format!("rights-{suffix}"),
            line: AhConnectLineV14::MainlandA,
            record_at: at(2024, 7, 2),
            ex_at: at(2024, 7, 2),
            rights_per_old_share: ExactRatio::integer(1),
            subscription_currency: AhConnectCurrencyV14::CnyFen,
            subscription_per_new_share: ExactRatio::integer(1),
            instruction_deadline: at(2024, 7, 3),
            delivery_at: at(2024, 7, 4),
            sale_from: at(2024, 7, 4),
            issuer_payer: actor(&format!("rights-only-{suffix}")),
            source_id: String::from("rights-source"),
        });
        config.dividends.push(AhConnectDividendV14 {
            event_id: format!("dividend-{suffix}"),
            line: AhConnectLineV14::MainlandA,
            record_at: at(2024, 7, 2),
            ex_at: at(2024, 7, 2),
            issuer_pay_at: at(2024, 7, 3),
            nominee_credit_at: at(2024, 7, 3),
            investor_available_at: at(2024, 7, 4),
            currency: AhConnectCurrencyV14::CnyFen,
            gross_per_share: ExactRatio::integer(1),
            withholding_by_owner: BTreeMap::from([
                (
                    actor(&format!("withholding-only-{suffix}")),
                    ExactRatio::new(1, 5).unwrap(),
                ),
                (actor("shared-owner"), ExactRatio::integer(0)),
            ]),
            issuer_payer: actor("dividend-payer"),
            tax_recipient: actor("tax-recipient"),
            fx_fixing_id: None,
            source_id: String::from("dividend-source"),
        });
    }
    let nodes = [AhConnectNodeV14 {
        session,
        event_ids: Vec::new(),
        observed_closes: BTreeMap::new(),
        quotes: Vec::new(),
        stages: Vec::new(),
        successors: Vec::new(),
        terminal_marks_cny_fen: BTreeMap::new(),
        terminal_hkd_cent_in_cny_fen: ExactRatio::integer(1),
    }];
    let expected = [
        "dividend-payer",
        "rights-only-a",
        "rights-only-b",
        "shared-owner",
        "tax-recipient",
        "withholding-only-a",
        "withholding-only-b",
    ]
    .map(actor);
    for _ in 0..2 {
        let initial = initialize_ah_connect_governance_v14(&config).unwrap();
        let solved = solve_ah_connect_governance_game_v14(&config, &initial, &nodes).unwrap();
        assert_eq!(
            solved.values_fen.keys().cloned().collect::<Vec<_>>(),
            expected,
        );
        assert!(
            solved
                .values_fen
                .values()
                .all(|value| *value == ExactValueV11::from_fen(0).unwrap()),
        );
        let certificate = verify_ah_connect_governance_deviation_v14(
            &config,
            &initial,
            &nodes,
            &solved.policy,
            &config.limits,
        )
        .unwrap();
        assert_eq!(certificate.coverage, ExactCoverageV11::Complete);
        assert_eq!(certificate.epsilon_equilibrium, Some(true));
        assert_eq!(
            certificate
                .actors
                .iter()
                .map(|row| row.actor.clone())
                .collect::<Vec<_>>(),
            expected,
        );
        config.rights.reverse();
        config.dividends.reverse();
    }
}

#[test]
fn w16_attendance_escrow_and_wait_repairs_are_transactional() {
    let (mut c, mut s) = fixture();
    c.actors.shareholders = BTreeMap::from([(actor("holder"), 60), (actor("other"), 40)]);
    c.initial_registered_shares = c.actors.shareholders.clone();
    s.registered_shares = c.initial_registered_shares.clone();
    c.initial_cash_fen.insert(actor("other"), 100);
    s.cash_fen.insert(actor("other"), 100);
    s.live_cb_units.insert(actor("holder"), 0);
    s.live_cb_units.insert(actor("other"), 2);
    let mut n = W15K3aNodeV15 {
        at: c.clocks.vote_at.clone(),
        kind: W15K3aNodeKindV15::Vote,
        stages: vec![W15K3aStageV15 {
            actor: actor("holder"),
            actions: vec![("yes".into(), W15K3aActionV15::VoteDownward { yes: true })],
        }],
        successors: vec![],
    };
    let s = advance_w15_k3a(
        &c,
        &s,
        &n,
        &BTreeMap::from([(actor("holder"), W15K3aActionV15::VoteDownward { yes: true })]),
    )
    .unwrap();
    n.at = c.clocks.effective_at.clone();
    n.stages.clear();
    n.kind = W15K3aNodeKindV15::Settlement;
    let s = advance_w15_k3a(&c, &s, &n, &BTreeMap::new()).unwrap();
    assert_eq!(s.shareholder_attending, 60);
    assert_eq!(s.shareholder_yes, 60);
    assert!(!s.cb_recused.contains(&actor("holder")));
    let mut bad = s.clone();
    bad.guarantee_fen = ExactRatio::integer(10);
    bad.unresolved_claim_fen = ExactRatio::integer(90);
    assert!(validate_w15_k3a_state(&c, &bad).is_err());
    let mut bad = s.clone();
    bad.strike_fen = ExactRatio::integer(0);
    assert!(validate_w15_k3a_state(&c, &bad).is_err());
    let mut bad = s;
    bad.pending_strike_fen = Some(ExactRatio {
        numerator: 1,
        denominator: 0,
    });
    assert!(validate_w15_k3a_state(&c, &bad).is_err());
}
#[test]
fn w16_binding_demand_never_resurrects_principal_or_waives_exercised_protection() {
    let (c, mut s) = fixture();
    s.announcement_published = true;
    let mut n = W15K3aNodeV15 {
        at: at(2024, 1, 22),
        kind: W15K3aNodeKindV15::CreditorDemand,
        stages: vec![],
        successors: vec![],
    };
    let demand = W15K3aActionV15::Demand(W15K3aCreditorChoiceV15::DemandRepayment);
    n.stages = vec![W15K3aStageV15 {
        actor: actor("creditor"),
        actions: vec![("demand".into(), demand.clone())],
    }];
    let s = advance_w15_k3a(&c, &s, &n, &BTreeMap::from([(actor("creditor"), demand)])).unwrap();
    n.at = at(2024, 1, 23);
    let waive = W15K3aActionV15::Demand(W15K3aCreditorChoiceV15::Waive);
    n.stages[0].actions = vec![("waive".into(), waive.clone())];
    assert!(advance_w15_k3a(&c, &s, &n, &BTreeMap::from([(actor("creditor"), waive)])).is_err());
    n.stages[0].actions = vec![("wait".into(), W15K3aActionV15::Wait)];
    assert!(
        advance_w15_k3a(
            &c,
            &s,
            &n,
            &BTreeMap::from([(actor("creditor"), W15K3aActionV15::Wait)])
        )
        .is_ok()
    );
}
#[test]
fn w16_cancellation_formula_uses_live_event_supply_and_only_cancelled_cost() {
    let mut event = W15K3aCancellationContextV16 {
        at: at(2024, 3, 6),
        before_shares: 200,
        cancelled_shares: 10,
        before_strike_fen: ExactRatio::integer(100),
        attributable_cost_fen: ExactRatio::integer(1200),
        adjusted: false,
    };
    assert_eq!(
        cancellation_strike_with_context_v16(&event).unwrap(),
        ExactRatio::new(1880, 19).unwrap()
    );
    event.before_shares = 100;
    event.cancelled_shares = 5;
    event.attributable_cost_fen = ExactRatio::integer(1050);
    assert_eq!(
        cancellation_strike_with_context_v16(&event).unwrap(),
        ExactRatio::new(1790, 19).unwrap()
    );
}
#[test]
fn w16_notice_clock_is_receipt_based_before_publication() {
    let (c, s) = fixture();
    let x = W15K3aContextV16 {
        notice_received_on: Some(date(2024, 1, 5)),
        ..Default::default()
    };
    let action = W15K3aActionV15::Demand(W15K3aCreditorChoiceV15::DemandRepayment);
    let n = W15K3aNodeV15 {
        at: at(2024, 1, 6),
        kind: W15K3aNodeKindV15::CreditorDemand,
        stages: vec![W15K3aStageV15 {
            actor: actor("creditor"),
            actions: vec![("demand".into(), action.clone())],
        }],
        successors: vec![],
    };
    let (s, _) = advance_w15_k3a_with_context_v16(
        &c,
        &s,
        &x,
        &n,
        &BTreeMap::from([(actor("creditor"), action)]),
    )
    .unwrap();
    assert_eq!(
        s.creditor_choice,
        Some(W15K3aCreditorChoiceV15::DemandRepayment)
    );
    assert!(!s.announcement_published);
}
#[test]
fn w16_treasury_opening_supply_and_issue_completion_clock() {
    let (mut c, mut s) = fixture();
    c.initial_registered_shares.insert(actor("holder"), 90);
    c.initial_treasury_lots.insert("opening".into(), 10);
    s.registered_shares = c.initial_registered_shares.clone();
    s.treasury_lots = c.initial_treasury_lots.clone();
    s.treasury_shares = 10;
    validate_w15_k3a_state(&c, &s).unwrap();
    s.registered_shares.insert(actor("holder"), 89);
    assert!(validate_w15_k3a_state(&c, &s).is_err());
    c.clocks.issue_end = at(2024, 1, 10);
    assert!(validate_w15_k3a_config(&c).is_err());
}

fn strict_step(
    c: &W15K3aConfigV15,
    s: &W15K3aStateV15,
    context: &W15K3aContextV16,
    when: InstitutionalInstant,
    kind: W15K3aNodeKindV15,
    owner: &str,
    a: W15K3aActionV15,
) -> Result<(W15K3aStateV15, W15K3aContextV16), CbPricingError> {
    let owner = actor(owner);
    let n = W15K3aNodeV15 {
        at: when,
        kind,
        stages: vec![W15K3aStageV15 {
            actor: owner.clone(),
            actions: vec![("act".into(), a.clone())],
        }],
        successors: vec![],
    };
    advance_w15_k3a_with_context_v16(c, s, context, &n, &BTreeMap::from([(owner, a)]))
}
#[test]
fn dated_actions_cannot_bypass_authority_or_node_kind_by_substituting_wait() {
    let (c, s) = fixture();
    let x = W15K3aContextV16 {
        notice_received_on: Some(date(2024, 1, 5)),
        ..Default::default()
    };
    let demand = W15K3aActionV15::Demand(W15K3aCreditorChoiceV15::DemandRepayment);
    let go = |kind, who| strict_step(&c, &s, &x, at(2024, 1, 6), kind, who, demand.clone());
    assert!(go(W15K3aNodeKindV15::Terminal, "creditor").is_err());
    assert!(go(W15K3aNodeKindV15::CreditorDemand, "board").is_err());
    assert!(go(W15K3aNodeKindV15::CreditorDemand, "creditor").is_ok());
}
#[test]
fn notice_and_publication_are_one_shot_and_the_actual_publication_starts_the_clock() {
    use W15K3aActionV15 as A;
    use W15K3aNodeKindV15 as N;
    let (c, mut s) = fixture();
    s.egm_resolved = true;
    let (s, x) = strict_step(
        &c,
        &s,
        &W15K3aContextV16::default(),
        at(2024, 1, 5),
        N::CreditorNotice,
        "board",
        A::SendCreditorNotice,
    )
    .unwrap();
    assert!(x.notice_received_on.is_none());
    assert!(
        strict_step(
            &c,
            &s,
            &x,
            at(2024, 1, 6),
            N::CreditorNotice,
            "board",
            A::SendCreditorNotice
        )
        .is_err()
    );
    let (s, x) = strict_step(
        &c,
        &s,
        &x,
        at(2024, 1, 8),
        N::Announcement,
        "board",
        A::PublishAnnouncement,
    )
    .unwrap();
    assert_eq!(x.publication_on, Some(date(2024, 1, 8)));
    assert!(
        strict_step(
            &c,
            &s,
            &x,
            at(2024, 1, 9),
            N::Announcement,
            "board",
            A::PublishAnnouncement
        )
        .is_err()
    );
    let deadline = date(2024, 1, 8).add_days(45);
    for days in [0, 1] {
        let q = strict_step(
            &c,
            &s,
            &x,
            InstitutionalInstant {
                date: deadline.add_days(days),
                phase: 0,
                sequence: 0,
            },
            N::CreditorDemand,
            "creditor",
            A::Demand(W15K3aCreditorChoiceV15::DemandRepayment),
        );
        assert_eq!(q.is_ok(), days == 0);
    }
}
#[test]
fn closed_ballot_tally_cannot_be_forged_to_authorize_another_strike() {
    let (c, mut s) = fixture();
    s.last_at = Some(c.clocks.effective_at.clone());
    s.ballot_closed = true;
    s.shareholder_attending = 100;
    s.shareholder_yes = 100;
    assert!(validate_w15_k3a_state(&c, &s).is_err());
    let result = k3a_step(
        &c,
        &s,
        at(2024, 1, 24),
        W15K3aNodeKindV15::Vote,
        actor("board"),
        W15K3aActionV15::AdjustStrike {
            movement: W15K3aStrikeMoveV15::Downward,
        },
    );
    assert!(result.is_err());
}
#[test]
fn malformed_time_id_and_empty_cancellation_inputs_fail_before_mutation() {
    let (c, mut s) = fixture();
    s.announcement_published = true;
    assert!(
        k3a_step(
            &c,
            &s,
            c.clocks.buyback_at.clone(),
            W15K3aNodeKindV15::Cancellation,
            actor("board"),
            W15K3aActionV15::CancelTreasury { shares: 0 }
        )
        .is_err()
    );
    let mut invalid = c.clone();
    invalid.clocks.notice_by = invalid.clocks.resolution_at.date.add_days(-1);
    invalid.clocks.creditor_notice_deadline = invalid.clocks.notice_by.add_days(30);
    assert!(validate_w15_k3a_config(&invalid).is_err());
    let mut invalid = c.clone();
    invalid.purpose = W15K3aPurposeV15::CapitalReduction;
    invalid.reduction_target_shares = 1;
    invalid.reduction_denominator = 100;
    invalid.exchange_filing_id = invalid.egm_resolution_id.clone();
    assert!(validate_w15_k3a_config(&invalid).is_err());
}
fn reduction_fixture() -> (W15K3aConfigV15, W15K3aStateV15, W15K3aContextV16) {
    let (mut c, mut s) = fixture();
    c.purpose = W15K3aPurposeV15::CapitalReduction;
    c.reduction_target_shares = 1;
    c.reduction_denominator = 100;
    c.clocks.buyback_at = at(2024, 3, 1);
    c.clocks.cancel_by = c.clocks.buyback_at.date.add_days(10);
    c.initial_registered_shares.insert(actor("holder"), 98);
    c.initial_treasury_lots.insert("lot".into(), 2);
    s.registered_shares = c.initial_registered_shares.clone();
    s.treasury_shares = 2;
    s.treasury_lots = c.initial_treasury_lots.clone();
    s.egm_resolved = true;
    s.csrc_filed = true;
    s.exchange_filed = true;
    s.notice_sent = true;
    s.announcement_published = true;
    s.creditor_paid_fen = ExactRatio::integer(100);
    s.unresolved_claim_fen = ExactRatio::integer(0);
    s.cash_fen.insert(actor("creditor"), 10100);
    s.cash_fen.insert(actor("issuer"), 9900);
    s.last_at = Some(c.clocks.buyback_at.clone());
    let x = W15K3aContextV16 {
        reduction_authorization: "authorized".into(),
        treasury: BTreeMap::from([(
            "lot".into(),
            W15K3aTreasuryLotContextV16 {
                purpose: c.purpose,
                acquired_at: c.clocks.buyback_at.date,
                shares: 2,
                cost_fen: ExactRatio::integer(160),
            },
        )]),
        publication_on: Some(c.clocks.announcement_by),
        ..Default::default()
    };
    (c, s, x)
}
#[test]
fn strict_cancellation_applies_only_the_authorized_count_and_cost_once() {
    use W15K3aActionV15 as A;
    use W15K3aNodeKindV15 as N;
    let (c, s, x) = reduction_fixture();
    let cancel = |shares| {
        strict_step(
            &c,
            &s,
            &x,
            at(2024, 3, 6),
            N::Cancellation,
            "board",
            A::CancelTreasury { shares },
        )
    };
    assert!(cancel(2).is_err());
    let (s, x) = cancel(1).unwrap();
    assert_eq!((s.treasury_shares, s.cancelled_shares), (1, 1));
    assert_eq!(x.treasury["lot"].cost_fen, ExactRatio::integer(80));
    let adjust = A::AdjustStrike {
        movement: W15K3aStrikeMoveV15::Downward,
    };
    let (s, x) = strict_step(&c, &s, &x, at(2024, 3, 7), N::Vote, "board", adjust.clone()).unwrap();
    assert_eq!(s.strike_fen, ExactRatio::new(4920, 99).unwrap());
    assert!(strict_step(&c, &s, &x, at(2024, 3, 8), N::Vote, "board", adjust).is_err());
}
#[test]
fn fictitious_cancellation_cannot_reset_an_unchanged_register() {
    let (c, s, mut x) = reduction_fixture();
    x.cancellations.push(W15K3aCancellationContextV16 {
        at: c.clocks.buyback_at.clone(),
        before_shares: 100,
        cancelled_shares: 1,
        before_strike_fen: s.strike_fen.clone(),
        attributable_cost_fen: ExactRatio::integer(80),
        adjusted: false,
    });
    let r = strict_step(
        &c,
        &s,
        &x,
        at(2024, 3, 7),
        W15K3aNodeKindV15::Vote,
        "board",
        W15K3aActionV15::AdjustStrike {
            movement: W15K3aStrikeMoveV15::Downward,
        },
    );
    assert!(r.is_err());
}
#[test]
fn dated_reset_uses_the_previous_twenty_sessions_even_for_a_weekend_vote() {
    use W15K3aActionV15 as A;
    use W15K3aNodeKindV15 as N;
    let (mut c, mut s) = fixture();
    c.actors.shareholders = BTreeMap::from([(actor("voter"), 100)]);
    c.initial_registered_shares = c.actors.shareholders.clone();
    c.initial_cash_fen.insert(actor("voter"), 1000);
    s.cash_fen = c.initial_cash_fen.clone();
    s.registered_shares = c.initial_registered_shares.clone();
    let mut x = W15K3aContextV16 {
        contractual_reset_floor_fen: Some(ExactRatio::integer(20)),
        ..Default::default()
    };
    let mut d = c.clocks.vote_at.date;
    assert!(!c.calendar.is_business_day(d).unwrap());
    while x.reset_observations.len() < 20 {
        d = d.add_days(-1);
        if c.calendar.is_business_day(d).unwrap() {
            x.reset_observations.push(ShortSwingObservationV16 {
                date: d,
                turnover_fen: ExactRatio::integer(10),
                volume_shares: 1,
            });
        }
    }
    x.reset_observations.reverse();
    x.reset_observations[0].volume_shares = 20;
    x.reset_observations[0].turnover_fen = ExactRatio::integer(800);
    let (s, mut x) = strict_step(
        &c,
        &s,
        &x,
        c.clocks.vote_at.clone(),
        N::Vote,
        "voter",
        A::VoteDownward { yes: true },
    )
    .unwrap();
    let adjust = |context: &W15K3aContextV16| {
        strict_step(
            &c,
            &s,
            context,
            c.clocks.effective_at.clone(),
            N::Vote,
            "board",
            A::AdjustStrike {
                movement: W15K3aStrikeMoveV15::Downward,
            },
        )
    };
    assert_eq!(
        adjust(&x).unwrap().0.strike_fen,
        ExactRatio::new(990, 39).unwrap()
    );
    x.reset_observations[19].turnover_fen = ExactRatio::integer(44);
    assert_eq!(adjust(&x).unwrap().0.strike_fen, ExactRatio::integer(44));
    x.contractual_reset_floor_fen = Some(ExactRatio::integer(45));
    assert_eq!(adjust(&x).unwrap().0.strike_fen, ExactRatio::integer(45));
    for field in 0..5 {
        let mut bad = x.clone();
        let o = &mut bad.reset_observations[4];
        match field {
            0 => o.turnover_fen = ExactRatio::integer(0),
            1 => o.volume_shares = 0,
            2 => o.date = x.reset_observations[3].date,
            3 => {
                bad.reset_observations.remove(12);
            }
            _ => bad.contractual_reset_floor_fen = Some(ExactRatio::integer(51)),
        }
        assert!(adjust(&bad).is_err());
    }
}

#[test]
fn forged_pending_adjustment_and_votes_without_record_ownership_are_rejected() {
    let (c, mut s) = fixture();
    s.last_at = Some(c.clocks.vote_at.clone());
    s.pending_strike_fen = Some(ExactRatio::integer(1));
    assert!(validate_w15_k3a_state(&c, &s).is_err());
    s.pending_strike_fen = None;
    s.record_cb_holders = c.actors.cb_holders.clone();
    assert!(
        k3a_step(
            &c,
            &s,
            at(2024, 1, 22),
            W15K3aNodeKindV15::Vote,
            actor("holder"),
            W15K3aActionV15::VoteDownward { yes: true }
        )
        .is_err()
    );
    s.ballots.insert(actor("holder"), true);
    assert!(validate_w15_k3a_state(&c, &s).is_err());
    s.record_shareholders = c.actors.shareholders.clone();
    assert!(validate_w15_k3a_state(&c, &s).is_err());
}
#[test]
fn legacy_adjustment_applies_once_in_its_declared_window() {
    use W15K3aActionV15 as A;
    use W15K3aNodeKindV15 as N;
    let (mut c, mut s) = fixture();
    c.purpose = W15K3aPurposeV15::CapitalReduction;
    c.reduction_target_shares = 1;
    c.reduction_denominator = 100;
    s.registered_shares.insert(actor("holder"), 99);
    s.cancelled_shares = 1;
    s.buyback_paid_fen = 80;
    let adjust = |s: &W15K3aStateV15, when| {
        k3a_step(
            &c,
            s,
            when,
            N::Vote,
            actor("board"),
            A::AdjustStrike {
                movement: W15K3aStrikeMoveV15::Downward,
            },
        )
    };
    let s = adjust(&s, c.clocks.vote_at.clone()).unwrap();
    assert_eq!(s.strike_fen, ExactRatio::integer(50));
    assert_eq!(
        s.pending_strike_fen,
        Some(ExactRatio::new(4920, 99).unwrap())
    );
    assert!(adjust(&s, at(2024, 1, 22)).is_err());
    assert!(adjust(&s, c.clocks.effective_at.clone()).is_err());
    let mut bad = s.clone();
    bad.pending_strike_fen = Some(ExactRatio::integer(1));
    assert!(validate_w15_k3a_state(&c, &bad).is_err());
    let s = k3a_step(
        &c,
        &s,
        c.clocks.effective_at.clone(),
        N::Vote,
        actor("board"),
        A::Wait,
    )
    .unwrap();
    assert_eq!(s.strike_fen, ExactRatio::new(4920, 99).unwrap());
    assert!(adjust(&s, at(2024, 1, 24)).is_err());
}

#[test]
fn converted_shares_do_not_restore_a_sellers_reduction_quota() {
    use W15K3aActionV15 as A;
    use W15K3aNodeKindV15 as N;
    let (mut c, mut s) = fixture();
    c.purpose = W15K3aPurposeV15::CapitalReduction;
    c.reduction_target_shares = 1;
    c.reduction_denominator = 100;
    c.clocks.buyback_at = at(2024, 7, 2);
    c.clocks.cancel_by = c.clocks.buyback_at.date.add_days(10);
    s.announcement_published = true;
    let buy = |s: &W15K3aStateV15, when| {
        k3a_step(
            &c,
            s,
            when,
            N::Buyback,
            actor("board"),
            A::Buyback {
                owner: actor("holder"),
                shares: 1,
                price_fen: 20,
            },
        )
    };
    let s = buy(&s, c.clocks.buyback_at.clone()).unwrap();
    let s = k3a_step(
        &c,
        &s,
        c.clocks.convert_open_at.clone(),
        N::Conversion,
        actor("holder"),
        A::Convert {
            holder: actor("holder"),
            units: 1,
            source: W15K3aConversionSourceV15::NewIssue,
        },
    )
    .unwrap();
    assert_eq!(s.registered_shares[&actor("holder")], 101);
    assert!(buy(&s, at(2024, 7, 4)).is_err());
}
#[test]
fn unfunded_or_overlarge_transfers_do_not_erase_a_feasible_wait() {
    use W15K3aActionV15 as A;
    use W15K3aNodeKindV15 as N;
    let (mut c, mut s) = fixture();
    c.initial_cash_fen.insert(actor("issuer"), 10);
    s.cash_fen = c.initial_cash_fen.clone();
    let nodes = vec![
        W15K3aNodeV15 {
            at: c.clocks.resolution_at.clone(),
            kind: N::Resolution,
            stages: vec![],
            successors: vec![ExactEdgeV11 {
                child: 1,
                probability: ExactRatio::integer(1),
                discount: ExactRatio::integer(1),
            }],
        },
        W15K3aNodeV15 {
            at: c.clocks.settlement_at.clone(),
            kind: N::Settlement,
            stages: vec![W15K3aStageV15 {
                actor: actor("board"),
                actions: vec![
                    ("excess".into(), A::PayCreditor { fen: 101 }),
                    ("unfunded".into(), A::PayCreditor { fen: 11 }),
                    ("wait".into(), A::Wait),
                ],
            }],
            successors: vec![],
        },
    ];
    let result = solve_w15_k3a(&c, &s, &nodes).unwrap();
    assert_eq!(result.policy.choices.values().next().unwrap(), "wait");
    verify_w15_k3a_deviation(&c, &s, &nodes, &result.policy).unwrap();
}
#[test]
fn dated_cancellation_rounds_only_at_the_published_quote_and_uses_its_live_basis() {
    // 2025-07-22 Yake convertible adjustment. Use fen throughout.
    let e = W15K3aCancellationContextV16 {
        at: at(2025, 7, 22),
        before_shares: 1_251_700_032,
        cancelled_shares: 3_570_000,
        before_strike_fen: ExactRatio::integer(538),
        attributable_cost_fen: ExactRatio::integer(3_570_000 * 447 / 2),
        adjusted: false,
    };
    let price = cancellation_strike_with_context_v16(&e).unwrap();
    // Independently apply the published negative new-issue ratio in half-fen units.
    let expected = (
        538 * 2 * 1_251_700_032u128 - 447 * 3_570_000,
        2 * (1_251_700_032u128 - 3_570_000),
    );
    assert_eq!(price, ExactRatio::new(expected.0, expected.1).unwrap());
    assert_eq!(
        (2 * price.numerator + price.denominator) / (2 * price.denominator),
        539
    );
}
#[test]
fn strict_partial_cancellations_conserve_lot_cost_and_chain_event_supply() {
    use W15K3aActionV15 as A;
    use W15K3aNodeKindV15 as N;
    let (mut c, s, mut x) = reduction_fixture();
    c.reduction_target_shares = 2;
    x.treasury.get_mut("lot").unwrap().cost_fen = ExactRatio::integer(161);
    let cancel = A::CancelTreasury { shares: 1 };
    let adjust = A::AdjustStrike {
        movement: W15K3aStrikeMoveV15::Downward,
    };
    let (s, x) = strict_step(
        &c,
        &s,
        &x,
        at(2024, 3, 6),
        N::Cancellation,
        "board",
        cancel.clone(),
    )
    .unwrap();
    assert_eq!(
        x.cancellations[0].attributable_cost_fen,
        ExactRatio::new(161, 2).unwrap()
    );
    assert_eq!(
        x.treasury["lot"].cost_fen,
        x.cancellations[0].attributable_cost_fen
    );
    assert!(
        strict_step(
            &c,
            &s,
            &x,
            at(2024, 3, 7),
            N::Cancellation,
            "board",
            cancel.clone()
        )
        .is_err()
    );
    let (s, x) = strict_step(&c, &s, &x, at(2024, 3, 7), N::Vote, "board", adjust.clone()).unwrap();
    let (s, x) = strict_step(
        &c,
        &s,
        &x,
        at(2024, 3, 11),
        N::Cancellation,
        "board",
        cancel,
    )
    .unwrap();
    assert_eq!(x.cancellations[1].before_shares, 99);
    assert_eq!(x.treasury["lot"].cost_fen, ExactRatio::integer(0));
    let (s, x) = strict_step(&c, &s, &x, at(2024, 3, 12), N::Vote, "board", adjust).unwrap();
    assert_eq!(s.strike_fen, ExactRatio::new(5000 - 161, 98).unwrap());
    for field in 0..5 {
        let mut bad = x.clone();
        match field {
            0 => bad.cancellations[0].before_shares = 101,
            1 => bad.cancellations[1].at = bad.cancellations[0].at.clone(),
            2 => bad.cancellations[0].adjusted = false,
            3 => bad.cancellations[0].attributable_cost_fen = ExactRatio::integer(1),
            _ => bad.treasury.get_mut("lot").unwrap().cost_fen = ExactRatio::integer(1),
        }
        assert!(strict_step(&c, &s, &bad, at(2024, 3, 13), N::Terminal, "board", A::Wait).is_err());
    }
}

#[test]
fn treasury_and_converted_shares_cannot_be_fabricated_by_balancing_the_register() {
    let (c, s) = fixture();
    let mut invalid = s.clone();
    invalid.registered_shares.insert(actor("holder"), 101);
    invalid.conversion_new_shares = 1;
    invalid.conversion_delivered_shares = 1;
    assert!(validate_w15_k3a_state(&c, &invalid).is_err());
    let mut invalid = s;
    invalid.registered_shares.insert(actor("holder"), 99);
    invalid.treasury_shares = 1;
    invalid.treasury_lots.insert("gift".into(), 1);
    assert!(validate_w15_k3a_state(&c, &invalid).is_err());
}

#[test]
fn treasury_eligibility_checked_before_delivery_and_not_backdated_to_checkpoint() {
    use W15K3aActionV15 as A;
    use W15K3aNodeKindV15 as N;
    let (mut c, mut s) = fixture();
    c.initial_registered_shares.insert(actor("holder"), 99);
    c.initial_treasury_lots.insert("lot".into(), 1);
    c.clocks.treasury_dispose_by = c.clocks.convert_open_at.date;
    s.registered_shares = c.initial_registered_shares.clone();
    s.treasury_lots = c.initial_treasury_lots.clone();
    s.treasury_shares = 1;
    s.last_at = Some(c.clocks.buyback_at.clone());
    let a = A::Convert {
        holder: actor("holder"),
        units: 1,
        source: W15K3aConversionSourceV15::TreasuryFirst,
    };
    assert!(
        k3a_step(
            &c,
            &s,
            at(2024, 7, 4),
            N::Conversion,
            actor("holder"),
            a.clone()
        )
        .is_err()
    );
    let mut x = W15K3aContextV16 {
        treasury: BTreeMap::from([(
            "lot".into(),
            W15K3aTreasuryLotContextV16 {
                purpose: c.purpose,
                acquired_at: date(2024, 1, 23),
                shares: 1,
                cost_fen: ExactRatio::integer(39),
            },
        )]),
        ..Default::default()
    };
    assert!(
        strict_step(
            &c,
            &s,
            &x,
            c.clocks.convert_open_at.clone(),
            N::Conversion,
            "holder",
            a.clone()
        )
        .is_err()
    );
    x.treasury.get_mut("lot").unwrap().acquired_at = c.clocks.buyback_at.date;
    let (s, x) = strict_step(
        &c,
        &s,
        &x,
        c.clocks.convert_open_at.clone(),
        N::Conversion,
        "holder",
        a,
    )
    .unwrap();
    assert_eq!(
        (s.conversion_treasury_shares, s.conversion_new_shares),
        (1, 1)
    );
    assert_eq!(x.treasury["lot"].cost_fen, ExactRatio::integer(0));
}
