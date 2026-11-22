use ccb::*;
use std::collections::{BTreeMap, BTreeSet};

fn at(y: i32, m: u8, d: u8, phase: u16) -> InstitutionalInstant {
    InstitutionalInstant {
        date: Date::from_ymd(y, m, d).unwrap(),
        phase,
        sequence: 0,
    }
}
fn limits() -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::Root,
        epsilon_fen: ExactRatio::integer(0),
        max_histories: 1000,
        max_action_evaluations: 1000,
        max_depth: 16,
    }
}
fn base_config(meeting: bool) -> W17K3aConfigV17 {
    let issue = at(2024, 1, 2, 0);
    let terms = W17K3aTermsV17 {
        series_id: BondSeriesIdV17("S".into()),
        issue_end: issue.clone(),
        principal_per_unit_fen: ExactRatio::integer(100),
        conversion_from: at(2024, 7, 2, 0),
        conversion_through: at(2024, 7, 3, 0),
        maturity_at: at(2024, 7, 4, 0),
        put_from: at(2024, 7, 5, 0),
        put_through: at(2024, 7, 8, 0),
        put_reschedule_floor: at(2024, 7, 9, 0),
        settlement_at: at(2024, 7, 10, 0),
        conversion_price_fen: ExactRatio::integer(30),
        share_par_fen: ExactRatio::integer(100),
    };
    let mut meetings = vec![];
    if meeting {
        meetings.push(W17K3aMeetingV17 {
            meeting_id: BondMeetingIdV17("M".into()),
            series_id: BondSeriesIdV17("S".into()),
            notice_at: at(2024, 1, 3, 0),
            record_at: at(2024, 1, 4, 0),
            vote_open_at: at(2024, 1, 5, 0),
            vote_close_at: at(2024, 1, 8, 0),
            effective_at: at(2024, 1, 9, 0),
            proposer: ActorIdV11("issuer".into()),
            resolution: W17K3aResolutionKindV17::Ordinary,
            threshold: ExactRatio::new(1, 2).unwrap(),
            threshold_base: W17K3aThresholdBaseV17::EligibleOutstanding,
            quorum: ExactRatio::new(1, 2).unwrap(),
            source: "contract".into(),
            emergency_notice_source: None,
        });
    }
    W17K3aConfigV17 {
        issuer: ActorIdV11("issuer".into()),
        trustee: ActorIdV11("trustee".into()),
        guarantors: BTreeSet::new(),
        credit_providers: BTreeSet::new(),
        affiliates: BTreeSet::new(),
        related_parties: BTreeSet::new(),
        debt_successors: BTreeSet::new(),
        venue: Venue::Sse,
        calendar: ChinaExchangeCalendar::sse_2005_2026().unwrap(),
        terms: vec![terms],
        lots: vec![
            W17K3aBondLotV17 {
                lot_id: "A".into(),
                series_id: BondSeriesIdV17("S".into()),
                holder: ActorIdV11("A".into()),
                units: 2,
                registered_at: issue.clone(),
                issuer_or_affiliate: false,
                issuer_treasury: false,
                related_party: false,
                guarantor_or_credit_provider: false,
                debt_successor: false,
                trustee_conflicted: false,
                other_conflict: false,
            },
            W17K3aBondLotV17 {
                lot_id: "I".into(),
                series_id: BondSeriesIdV17("S".into()),
                holder: ActorIdV11("issuer".into()),
                units: 1,
                registered_at: issue,
                issuer_or_affiliate: true,
                issuer_treasury: false,
                related_party: false,
                guarantor_or_credit_provider: false,
                debt_successor: false,
                trustee_conflicted: false,
                other_conflict: false,
            },
        ],
        meetings,
        guarantees: vec![],
        defaults: vec![],
        opening_cash_fen: BTreeMap::new(),
        opening_claims: vec![],
        terminal_marks_fen: BTreeMap::new(),
        limits: limits(),
        max_actions_per_stage: 8,
        opening_shares: BTreeMap::new(),
        external_enforcement_funding_fen: BTreeMap::new(),
    }
}

#[test]
fn v17_record_recusal_quorum_and_threshold_are_exact() {
    let c = base_config(true);
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let notice = W17K3aNodeV17 {
        index: 0,
        kind: W17K3aNodeKindV17::Notice,
        at: at(2024, 1, 3, 0),
        stages: vec![W17K3aStageV17 {
            actor: ActorIdV11("issuer".into()),
            actions: vec![(
                "call".into(),
                W17K3aActionV17::CallMeeting {
                    meeting_id: BondMeetingIdV17("M".into()),
                },
            )],
        }],
        successors: vec![],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    let s = advance_w17_k3a_v17(
        &c,
        &s,
        &notice,
        &[W17K3aChoiceV17 {
            stage: 0,
            action_id: "call".into(),
        }],
    )
    .unwrap()
    .state;
    let record = W17K3aNodeV17 {
        index: 1,
        kind: W17K3aNodeKindV17::Record,
        at: at(2024, 1, 4, 0),
        stages: vec![],
        successors: vec![],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    let s = advance_w17_k3a_v17(&c, &s, &record, &[]).unwrap().state;
    let vote = W17K3aNodeV17 {
        index: 2,
        kind: W17K3aNodeKindV17::Vote,
        at: at(2024, 1, 5, 0),
        stages: vec![W17K3aStageV17 {
            actor: ActorIdV11("A".into()),
            actions: vec![
                (
                    "attend".into(),
                    W17K3aActionV17::Attend {
                        meeting_id: BondMeetingIdV17("M".into()),
                        lot_id: "A".into(),
                    },
                ),
                (
                    "yes".into(),
                    W17K3aActionV17::Vote {
                        meeting_id: BondMeetingIdV17("M".into()),
                        lot_id: "A".into(),
                        yes: true,
                    },
                ),
            ],
        }],
        successors: vec![],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    let s = advance_w17_k3a_v17(
        &c,
        &s,
        &vote,
        &[W17K3aChoiceV17 {
            stage: 0,
            action_id: "attend".into(),
        }],
    )
    .unwrap()
    .state;
    let vote2 = W17K3aNodeV17 {
        index: 3,
        kind: W17K3aNodeKindV17::Vote,
        at: at(2024, 1, 5, 1),
        stages: vec![W17K3aStageV17 {
            actor: ActorIdV11("A".into()),
            actions: vec![(
                "yes".into(),
                W17K3aActionV17::Vote {
                    meeting_id: BondMeetingIdV17("M".into()),
                    lot_id: "A".into(),
                    yes: true,
                },
            )],
        }],
        successors: vec![],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    let s = advance_w17_k3a_v17(
        &c,
        &s,
        &vote2,
        &[W17K3aChoiceV17 {
            stage: 0,
            action_id: "yes".into(),
        }],
    )
    .unwrap()
    .state;
    let close = W17K3aNodeV17 {
        index: 4,
        kind: W17K3aNodeKindV17::Resolution,
        at: at(2024, 1, 8, 0),
        stages: vec![W17K3aStageV17 {
            actor: ActorIdV11("A".into()),
            actions: vec![(
                "close".into(),
                W17K3aActionV17::CloseMeeting {
                    meeting_id: BondMeetingIdV17("M".into()),
                },
            )],
        }],
        successors: vec![],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    let s = advance_w17_k3a_v17(
        &c,
        &s,
        &close,
        &[W17K3aChoiceV17 {
            stage: 0,
            action_id: "close".into(),
        }],
    )
    .unwrap()
    .state;
    let r = s.resolutions.get(&BondMeetingIdV17("M".into())).unwrap();
    assert!(r.passed && r.binding);
    assert_eq!(
        (r.eligible_units, r.attending_units, r.yes_units),
        (2, 2, 2)
    );
}

#[test]
fn v17_conversion_creates_next_session_entitlement_and_tail() {
    let c = base_config(false);
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let n = W17K3aNodeV17 {
        index: 0,
        kind: W17K3aNodeKindV17::Settlement,
        at: at(2024, 7, 2, 0),
        stages: vec![W17K3aStageV17 {
            actor: ActorIdV11("A".into()),
            actions: vec![(
                "convert".into(),
                W17K3aActionV17::ElectConversion {
                    series_id: BondSeriesIdV17("S".into()),
                    units: 2,
                },
            )],
        }],
        successors: vec![],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    let t = advance_w17_k3a_v17(
        &c,
        &s,
        &n,
        &[W17K3aChoiceV17 {
            stage: 0,
            action_id: "convert".into(),
        }],
    )
    .unwrap();
    assert_eq!(t.share_entitlement_residual.numerator, 0);
    assert_eq!(
        t.state
            .pending_share_entitlements
            .values()
            .next()
            .unwrap()
            .1,
        6
    );
    assert_eq!(
        t.state
            .conversion_cash_tails_fen
            .values()
            .next()
            .unwrap()
            .numerator,
        20
    );
}

fn step_node(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
    index: usize,
    kind: W17K3aNodeKindV17,
    when: InstitutionalInstant,
    actor: &str,
    action: W17K3aActionV17,
) -> Result<W17K3aTransitionV17, CbPricingError> {
    let node = W17K3aNodeV17 {
        index,
        kind,
        at: when,
        stages: vec![W17K3aStageV17 {
            actor: ActorIdV11(actor.into()),
            actions: vec![("act".into(), action)],
        }],
        successors: vec![],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    advance_w17_k3a_v17(
        c,
        s,
        &node,
        &[W17K3aChoiceV17 {
            stage: 0,
            action_id: "act".into(),
        }],
    )
}

#[test]
fn csrc180_material_resolutions_require_two_thirds_threshold_and_vote() {
    for kind in [
        W17K3aResolutionKindV17::MaturityExtension,
        W17K3aResolutionKindV17::PutReschedule,
        W17K3aResolutionKindV17::GuaranteeSubstitution,
        W17K3aResolutionKindV17::Enforcement,
    ] {
        let mut bad = base_config(true);
        bad.meetings[0].resolution = kind;
        bad.meetings[0].threshold = ExactRatio::new(66, 100).unwrap();
        let err = initialize_w17_k3a_v17(&bad).unwrap_err();
        assert!(err.to_string().contains("two-thirds"));
    }

    let run_tally = |b_votes_yes: bool| {
        let mut c = base_config(true);
        c.meetings[0].resolution = W17K3aResolutionKindV17::MaturityExtension;
        c.meetings[0].threshold = ExactRatio::new(2, 3).unwrap();
        c.meetings[0].threshold_base = W17K3aThresholdBaseV17::Attending;
        c.lots[0].units = 1;
        c.lots.push(W17K3aBondLotV17 {
            lot_id: "B".into(),
            series_id: BondSeriesIdV17("S".into()),
            holder: ActorIdV11("B".into()),
            units: 2,
            registered_at: at(2024, 1, 2, 0),
            issuer_or_affiliate: false,
            issuer_treasury: false,
            related_party: false,
            guarantor_or_credit_provider: false,
            debt_successor: false,
            trustee_conflicted: false,
            other_conflict: false,
        });
        let s = initialize_w17_k3a_v17(&c).unwrap();
        let s = step_node(
            &c,
            &s,
            0,
            W17K3aNodeKindV17::Notice,
            at(2024, 1, 3, 0),
            "issuer",
            W17K3aActionV17::CallMeeting {
                meeting_id: BondMeetingIdV17("M".into()),
            },
        )
        .unwrap()
        .state;
        let record = W17K3aNodeV17 {
            index: 1,
            kind: W17K3aNodeKindV17::Record,
            at: at(2024, 1, 4, 0),
            stages: vec![],
            successors: vec![],
            terminal_cash_fen: BTreeMap::new(),
            terminal_marks_fen: BTreeMap::new(),
            terminal: false,
        };
        let s = advance_w17_k3a_v17(&c, &s, &record, &[]).unwrap().state;
        let s = step_node(
            &c,
            &s,
            2,
            W17K3aNodeKindV17::Vote,
            at(2024, 1, 5, 0),
            "A",
            W17K3aActionV17::Attend {
                meeting_id: BondMeetingIdV17("M".into()),
                lot_id: "A".into(),
            },
        )
        .unwrap()
        .state;
        let s = step_node(
            &c,
            &s,
            3,
            W17K3aNodeKindV17::Vote,
            at(2024, 1, 5, 1),
            "B",
            W17K3aActionV17::Attend {
                meeting_id: BondMeetingIdV17("M".into()),
                lot_id: "B".into(),
            },
        )
        .unwrap()
        .state;
        let s = step_node(
            &c,
            &s,
            4,
            W17K3aNodeKindV17::Vote,
            at(2024, 1, 5, 2),
            "A",
            W17K3aActionV17::Vote {
                meeting_id: BondMeetingIdV17("M".into()),
                lot_id: "A".into(),
                yes: !b_votes_yes,
            },
        )
        .unwrap()
        .state;
        let s = step_node(
            &c,
            &s,
            5,
            W17K3aNodeKindV17::Vote,
            at(2024, 1, 5, 3),
            "B",
            W17K3aActionV17::Vote {
                meeting_id: BondMeetingIdV17("M".into()),
                lot_id: "B".into(),
                yes: b_votes_yes,
            },
        )
        .unwrap()
        .state;
        let s = step_node(
            &c,
            &s,
            6,
            W17K3aNodeKindV17::Resolution,
            at(2024, 1, 8, 0),
            "A",
            W17K3aActionV17::CloseMeeting {
                meeting_id: BondMeetingIdV17("M".into()),
            },
        )
        .unwrap()
        .state;
        s.resolutions[&BondMeetingIdV17("M".into())].clone()
    };

    let one_third = run_tally(false);
    assert!(!one_third.passed && !one_third.binding);
    assert_eq!(
        (
            one_third.eligible_units,
            one_third.attending_units,
            one_third.yes_units
        ),
        (3, 3, 1)
    );

    let two_thirds = run_tally(true);
    assert!(two_thirds.passed && two_thirds.binding);
    assert_eq!(
        (
            two_thirds.eligible_units,
            two_thirds.attending_units,
            two_thirds.yes_units
        ),
        (3, 3, 2)
    );
}

#[test]
fn csrc180_conflicted_holder_mislabeled_lot_is_rejected() {
    let mut mislabeled_guarantor = base_config(false);
    mislabeled_guarantor
        .guarantors
        .insert(ActorIdV11("G".into()));
    mislabeled_guarantor.lots.push(W17K3aBondLotV17 {
        lot_id: "G-lot".into(),
        series_id: BondSeriesIdV17("S".into()),
        holder: ActorIdV11("G".into()),
        units: 5,
        registered_at: at(2024, 1, 2, 0),
        issuer_or_affiliate: false,
        issuer_treasury: false,
        related_party: false,
        guarantor_or_credit_provider: false,
        debt_successor: false,
        trustee_conflicted: false,
        other_conflict: false,
    });
    assert!(
        initialize_w17_k3a_v17(&mislabeled_guarantor)
            .unwrap_err()
            .to_string()
            .contains("conflicted lot")
    );

    let mut mislabeled_related = base_config(false);
    mislabeled_related
        .related_parties
        .insert(ActorIdV11("A".into()));
    assert!(initialize_w17_k3a_v17(&mislabeled_related).is_err());

    let mut conflicted_trustee = base_config(false);
    conflicted_trustee
        .credit_providers
        .insert(ActorIdV11("trustee".into()));
    assert!(initialize_w17_k3a_v17(&conflicted_trustee).is_err());

    mislabeled_guarantor.lots[2].guarantor_or_credit_provider = true;
    assert!(initialize_w17_k3a_v17(&mislabeled_guarantor).is_ok());
}

#[test]
fn csrc180_guarantee_substitution_validates_resolution_cap_and_security() {
    let make_cfg = |cap_fen: u128, security_fen: u128| {
        let mut c = base_config(true);
        c.guarantors.insert(ActorIdV11("G".into()));
        c.meetings[0].resolution = W17K3aResolutionKindV17::GuaranteeSubstitution;
        c.meetings[0].threshold = ExactRatio::new(2, 3).unwrap();
        c.guarantees.push(W17K3aGuaranteeV17 {
            guarantee_id: BondGuaranteeIdV17("G1".into()),
            guarantor: ActorIdV11("G".into()),
            cap_fen: ExactRatio::integer(cap_fen),
            security_fen: ExactRatio::integer(security_fen),
            effective_at: at(2024, 1, 9, 0),
            source: "counter-guarantee".into(),
        });
        c
    };

    // Without a passed resolution, trustee acceptance is rejected at effective_at.
    let c_unpassed = make_cfg(200, 200);
    let mut s_unpassed = initialize_w17_k3a_v17(&c_unpassed).unwrap();
    s_unpassed.last_at = Some(at(2024, 1, 9, 0));
    let err = step_node(
        &c_unpassed,
        &s_unpassed,
        0,
        W17K3aNodeKindV17::Resolution,
        at(2024, 1, 9, 1),
        "trustee",
        W17K3aActionV17::AcceptGuarantee {
            guarantee_id: BondGuaranteeIdV17("G1".into()),
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("binding resolution"));

    let pass_resolution = |c: &W17K3aConfigV17| {
        let s = initialize_w17_k3a_v17(c).unwrap();
        let s = step_node(
            c,
            &s,
            0,
            W17K3aNodeKindV17::Notice,
            at(2024, 1, 3, 0),
            "issuer",
            W17K3aActionV17::CallMeeting {
                meeting_id: BondMeetingIdV17("M".into()),
            },
        )
        .unwrap()
        .state;
        let record = W17K3aNodeV17 {
            index: 1,
            kind: W17K3aNodeKindV17::Record,
            at: at(2024, 1, 4, 0),
            stages: vec![],
            successors: vec![],
            terminal_cash_fen: BTreeMap::new(),
            terminal_marks_fen: BTreeMap::new(),
            terminal: false,
        };
        let s = advance_w17_k3a_v17(c, &s, &record, &[]).unwrap().state;
        let s = step_node(
            c,
            &s,
            2,
            W17K3aNodeKindV17::Vote,
            at(2024, 1, 5, 0),
            "A",
            W17K3aActionV17::Attend {
                meeting_id: BondMeetingIdV17("M".into()),
                lot_id: "A".into(),
            },
        )
        .unwrap()
        .state;
        let s = step_node(
            c,
            &s,
            3,
            W17K3aNodeKindV17::Vote,
            at(2024, 1, 5, 1),
            "A",
            W17K3aActionV17::Vote {
                meeting_id: BondMeetingIdV17("M".into()),
                lot_id: "A".into(),
                yes: true,
            },
        )
        .unwrap()
        .state;
        step_node(
            c,
            &s,
            4,
            W17K3aNodeKindV17::Resolution,
            at(2024, 1, 8, 0),
            "A",
            W17K3aActionV17::CloseMeeting {
                meeting_id: BondMeetingIdV17("M".into()),
            },
        )
        .unwrap()
        .state
    };

    for (cap_fen, security_fen) in [(199, 200), (200, 199)] {
        let c_under = make_cfg(cap_fen, security_fen);
        let s_under = pass_resolution(&c_under);
        let err = step_node(
            &c_under,
            &s_under,
            5,
            W17K3aNodeKindV17::Settlement,
            at(2024, 1, 9, 0),
            "trustee",
            W17K3aActionV17::AcceptGuarantee {
                guarantee_id: BondGuaranteeIdV17("G1".into()),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("below outstanding claim"));
    }

    let c_ok = make_cfg(200, 200);
    let s_ok = pass_resolution(&c_ok);
    let s_ok = step_node(
        &c_ok,
        &s_ok,
        5,
        W17K3aNodeKindV17::Settlement,
        at(2024, 1, 9, 0),
        "G",
        W17K3aActionV17::OfferGuarantee {
            guarantee_id: BondGuaranteeIdV17("G1".into()),
        },
    )
    .unwrap()
    .state;
    let t = step_node(
        &c_ok,
        &s_ok,
        6,
        W17K3aNodeKindV17::Settlement,
        at(2024, 1, 9, 1),
        "trustee",
        W17K3aActionV17::AcceptGuarantee {
            guarantee_id: BondGuaranteeIdV17("G1".into()),
        },
    )
    .unwrap();
    assert!(
        t.state
            .active_guarantees
            .contains(&BondGuaranteeIdV17("G1".into()))
    );
    assert_eq!(t.guarantee_residual_fen.numerator, 0);
}

#[test]
fn csrc180_enforcement_waterfall_pays_trustee_costs_before_pari_passu() {
    let mut c = base_config(false);
    c.opening_claims = vec![
        W17K3aClaimV17 {
            claim_id: "cost".into(),
            holder: ActorIdV11("counsel".into()),
            series_id: BondSeriesIdV17("S".into()),
            principal_fen: ExactRatio::integer(30),
            interest_fen: ExactRatio::integer(0),
            admitted_fen: ExactRatio::integer(30),
            priority: W17K3aClaimPriorityV17::EnforcementCost,
        },
        W17K3aClaimV17 {
            claim_id: "bond".into(),
            holder: ActorIdV11("A".into()),
            series_id: BondSeriesIdV17("S".into()),
            principal_fen: ExactRatio::integer(200),
            interest_fen: ExactRatio::integer(0),
            admitted_fen: ExactRatio::integer(200),
            priority: W17K3aClaimPriorityV17::PariPassu,
        },
    ];
    c.defaults.push(W17K3aDefaultFactV17 {
        default_id: "D1".into(),
        at: at(2024, 1, 3, 0),
        evidence: "missed coupon".into(),
        mandate: "indenture enforcement".into(),
        claim_ids: vec!["cost".into(), "bond".into()],
    });
    c.external_enforcement_funding_fen
        .insert("D1".into(), ExactRatio::integer(150));

    let s = initialize_w17_k3a_v17(&c).unwrap();
    let s = step_node(
        &c,
        &s,
        0,
        W17K3aNodeKindV17::Default,
        at(2024, 1, 3, 0),
        "trustee",
        W17K3aActionV17::DeclareDefault {
            default_id: "D1".into(),
        },
    )
    .unwrap()
    .state;
    let s = step_node(
        &c,
        &s,
        1,
        W17K3aNodeKindV17::Enforcement,
        at(2024, 1, 4, 0),
        "trustee",
        W17K3aActionV17::TrusteeEnforce {
            default_id: "D1".into(),
        },
    )
    .unwrap()
    .state;
    assert_eq!(s.trustee_escrow_fen, ExactRatio::integer(150));

    // Pari-passu distribution before full cost satisfaction must fail.
    let err = step_node(
        &c,
        &s,
        2,
        W17K3aNodeKindV17::Enforcement,
        at(2024, 1, 5, 0),
        "trustee",
        W17K3aActionV17::Pay {
            claim_id: "bond".into(),
            fen: ExactRatio::integer(10),
        },
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("enforcement costs must be paid first")
    );

    let s = step_node(
        &c,
        &s,
        2,
        W17K3aNodeKindV17::Enforcement,
        at(2024, 1, 5, 0),
        "trustee",
        W17K3aActionV17::Pay {
            claim_id: "cost".into(),
            fen: ExactRatio::integer(29),
        },
    )
    .unwrap()
    .state;
    assert!(
        step_node(
            &c,
            &s,
            3,
            W17K3aNodeKindV17::Enforcement,
            at(2024, 1, 5, 1),
            "trustee",
            W17K3aActionV17::Pay {
                claim_id: "bond".into(),
                fen: ExactRatio::integer(1),
            },
        )
        .is_err()
    );

    let s = step_node(
        &c,
        &s,
        3,
        W17K3aNodeKindV17::Enforcement,
        at(2024, 1, 5, 1),
        "trustee",
        W17K3aActionV17::Pay {
            claim_id: "cost".into(),
            fen: ExactRatio::integer(1),
        },
    )
    .unwrap()
    .state;
    let t = step_node(
        &c,
        &s,
        4,
        W17K3aNodeKindV17::Enforcement,
        at(2024, 1, 8, 0),
        "trustee",
        W17K3aActionV17::Pay {
            claim_id: "bond".into(),
            fen: ExactRatio::integer(120),
        },
    )
    .unwrap();
    assert_eq!(t.state.trustee_cost_fen, ExactRatio::integer(30));
    assert_eq!(
        t.state.holder_recoveries_fen[&ActorIdV11("A".into())],
        ExactRatio::integer(120)
    );
    assert_eq!(t.state.trustee_escrow_fen, ExactRatio::integer(0));
    assert_eq!(t.state.residual_cash_fen, ExactRatio::integer(0));
}

#[test]
fn cliff_stock_loan_open_partial_full_return_zero_residual_and_corrupted_lot_rejected() {
    let d = |day: u8| Date::from_ymd(2024, 1, day).unwrap();
    let cliff_at = |day: u8, minute: u16| CbCliffInstantV12 {
        date: d(day),
        minute,
        phase_order: 0,
        sequence: 0,
    };
    let cb_spec = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("cliff-cb").unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: d(2),
        accrual_start_date: None,
        listing_date: d(3),
        maturity_date: d(16),
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: d(8),
            window_end: d(16),
            initial_ratio: 10.0,
            initial_price: 10.0,
            minimum_units: 1.0,
            fractional_cash_in_lieu: true,
            settlement_lag_days: 0,
            accrued_interest: false,
            mandatory_conversion_date: None,
            suspension_windows: vec![],
        },
        issuer_calls: vec![],
        holder_puts: vec![],
        resets: vec![],
        make_whole: None,
        corporate_actions: vec![],
        default_terms: DefaultTerms::default(),
        maturity_redemption_pct: 100.0,
        final_coupon_included_in_redemption: false,
    };
    let contract = resolve_contract(
        cb_spec.validate().unwrap(),
        &ChinaExchangeCalendar::sse_2024().unwrap(),
        d(8),
        None,
    )
    .unwrap();
    let rules = CbCliffTradingRulesV12 {
        regime: CbCliffRegimeV12::SsePublic2025,
        listing_date: d(3),
        issue_price_fen: ExactRatio::integer(10_000),
        reference_price_fen: ExactRatio::integer(12_500),
        cb_tick_fen: ExactRatio::new(1, 10).unwrap(),
        stock_tick_fen: ExactRatio::integer(1),
        bond_buy_lot: 10,
        odd_lot_sale: true,
        conversion_lot: 1,
        allow_broker_inventory: true,
        allow_historical_csf: false,
        deterministic_halts: true,
    };
    let schedule = build_cb_redemption_cliff_schedule_v12(
        &contract.calendar,
        &rules,
        cliff_at(12, 900),
        cliff_at(15, 900),
        cliff_at(15, 900),
    )
    .unwrap();
    let cash_acct = |free: u128| CbCliffCashAccountV12 {
        free: ExactRatio::integer(free),
        ..Default::default()
    };
    let initial = CbCliffStateV12 {
        last_at: None,
        issued_bond_units: 10,
        active_units: BTreeMap::from([(ActorIdV11("H".into()), 10)]),
        conversions: vec![],
        redemptions: vec![],
        retired_converted: 0,
        retired_redeemed: 0,
        original_shares: 100,
        committed_new_shares: 0,
        share_lots: vec![CbCliffShareLotV12 {
            lot_id: "lender-pool".into(),
            owner: ActorIdV11("L".into()),
            beneficial_owner: ActorIdV11("L".into()),
            shares: 100,
            source: "initial".into(),
            registered_at: cliff_at(8, 900),
            sale_eligible_at: cliff_at(9, 0),
            return_eligible_at: cliff_at(9, 0),
            encumbered: false,
        }],
        loans: vec![],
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
        cash: BTreeMap::from([
            (ActorIdV11("H".into()), cash_acct(50_000)),
            (ActorIdV11("L".into()), cash_acct(10_000)),
            (ActorIdV11("issuer".into()), cash_acct(500_000)),
            (ActorIdV11("service".into()), cash_acct(0)),
        ]),
        processed_events: Default::default(),
        passive_loss_fen: Default::default(),
        unresolved: Default::default(),
    };
    let offer = CbCliffLoanV12 {
        loan_id: "L1".into(),
        borrower: ActorIdV11("H".into()),
        lender: ActorIdV11("L".into()),
        source: CbLenderSource::BrokerInventory,
        shares: 100,
        returned: 0,
        restricted_proceeds_fen: ExactRatio::integer(0),
        margin_fen: ExactRatio::integer(0),
        earliest_return: cliff_at(9, 600),
        maturity_at: cliff_at(15, 900),
        decision_at: cliff_at(10, 790),
        recall_due: cliff_at(11, 900),
        extension_due: cliff_at(15, 900),
        extension_fee_fen: ExactRatio::integer(1_000),
        service_actor: ActorIdV11("service".into()),
        extension_service_fee_fen: ExactRatio::integer(500),
        buyin_charge_fen: ExactRatio::integer(2_000),
        recalled: false,
        extended: false,
        forced_buyin: false,
        defaulted: false,
    };
    let cfg = CbCliffConfigV12 {
        initial: initial.clone(),
        rules,
        schedule,
        issuer: ActorIdV11("issuer".into()),
        fee_recipient: ActorIdV11("service".into()),
        actors: vec![ActorIdV11("H".into()), ActorIdV11("L".into())],
        passive_blocks: vec![],
        principal_per_unit_fen: ExactRatio::integer(10_000),
        strike_fen: ExactRatio::integer(1_000),
        redemption_per_unit_fen: ExactRatio::integer(10_000),
        redemption_tax_fee_per_unit_fen: ExactRatio::integer(0),
        conversion_clocks: Default::default(),
        loan_offers: vec![offer],
        credit_lines: Default::default(),
        max_histories: 64,
        max_actions_per_stage: 4,
        max_depth: 16,
    };
    let make_node = |day: u8, minute: u16| CbCliffNodeV12 {
        at: cliff_at(day, minute),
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
        stock_mark_fen: ExactRatio::integer(1_000),
        stages: vec![],
        successors: vec![],
    };

    // 1. Open loan (0% returned): loan_residual == 0.
    let open = advance_cb_redemption_cliff_state_v12(
        &contract,
        &cfg,
        &initial,
        &make_node(9, 600),
        &[(
            ActorIdV11("H".into()),
            CbCliffActionV12::Borrow {
                loan_id: "L1".into(),
            },
        )],
    )
    .unwrap();
    assert_eq!(open.state.loans[0].returned, 0);
    assert_eq!(
        (open.title_residual, open.bond_residual, open.loan_residual),
        (0, 0, 0)
    );

    // 2. Partial return (40% returned): loan_residual == 0.
    let partial = advance_cb_redemption_cliff_state_v12(
        &contract,
        &cfg,
        &open.state,
        &make_node(10, 600),
        &[(
            ActorIdV11("H".into()),
            CbCliffActionV12::Return {
                loan_id: "L1".into(),
                shares: 40,
            },
        )],
    )
    .unwrap();
    assert_eq!(partial.state.loans[0].returned, 40);
    assert_eq!(
        (
            partial.title_residual,
            partial.bond_residual,
            partial.loan_residual
        ),
        (0, 0, 0)
    );

    // 3. Full return (100% returned): loan_residual == 0.
    let full = advance_cb_redemption_cliff_state_v12(
        &contract,
        &cfg,
        &partial.state,
        &make_node(11, 600),
        &[(
            ActorIdV11("H".into()),
            CbCliffActionV12::Return {
                loan_id: "L1".into(),
                shares: 60,
            },
        )],
    )
    .unwrap();
    assert_eq!(full.state.loans[0].returned, 100);
    assert_eq!(
        (full.title_residual, full.bond_residual, full.loan_residual),
        (0, 0, 0)
    );

    // 4. Corrupted loan-sourced lot mismatch (total shares still 100 so title_residual == 0,
    //    but only 99 carry `loan:L1` provenance -> loan_residual == 1 -> rejected).
    let mut corrupted = partial.state.clone();
    let (owner, beneficial_owner) = {
        let backed_lot = corrupted
            .share_lots
            .iter_mut()
            .find(|lot| lot.source == "loan:L1" && lot.shares > 0)
            .unwrap();
        backed_lot.shares -= 1;
        (
            backed_lot.owner.clone(),
            backed_lot.beneficial_owner.clone(),
        )
    };
    corrupted.share_lots.push(CbCliffShareLotV12 {
        lot_id: "corrupted-split".into(),
        owner,
        beneficial_owner,
        shares: 1,
        source: "tampered".into(),
        registered_at: cliff_at(9, 600),
        sale_eligible_at: cliff_at(10, 0),
        return_eligible_at: cliff_at(9, 600),
        encumbered: false,
    });
    let err = advance_cb_redemption_cliff_state_v12(
        &contract,
        &cfg,
        &corrupted,
        &make_node(11, 600),
        &[],
    )
    .unwrap_err();
    assert!(err.to_string().contains("conservation"));
}
