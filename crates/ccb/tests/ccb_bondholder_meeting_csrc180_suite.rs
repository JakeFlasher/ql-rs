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

fn election(series_id: &BondSeriesIdV17, units: u64) -> W17K3aActionV17 {
    W17K3aActionV17::ElectConversion {
        series_id: series_id.clone(),
        units,
    }
}

#[test]
fn registered_lot_eligibility_and_large_book_are_checked_before_election() {
    let mut c = base_config(false);
    c.lots[0].registered_at = at(2024, 7, 3, 0);
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let t = &c.terms[0];
    assert!(
        step_node(
            &c,
            &s,
            0,
            W17K3aNodeKindV17::Settlement,
            t.conversion_from.clone(),
            "A",
            election(&t.series_id, 1)
        )
        .is_err()
    );
    c.lots[0].units = u64::MAX;
    c.lots.push(W17K3aBondLotV17 {
        lot_id: "B".into(),
        units: 1,
        registered_at: t.issue_end.clone(),
        ..c.lots[0].clone()
    });
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let q = step_node(
        &c,
        &s,
        0,
        W17K3aNodeKindV17::Settlement,
        t.conversion_from.clone(),
        "A",
        election(&t.series_id, 1),
    )
    .unwrap()
    .state;
    assert_eq!(q.bond_lots[0].units, u64::MAX);
    assert_eq!(q.bond_lots[2].units, 0);
    let q = step_node(
        &c,
        &s,
        0,
        W17K3aNodeKindV17::Settlement,
        t.conversion_through.clone(),
        "A",
        election(&t.series_id, 1),
    )
    .unwrap()
    .state;
    assert_eq!(q.bond_lots[0].units, u64::MAX - 1);
}

#[test]
fn conversion_rounding_is_combined_within_each_session_only() {
    let mut c = base_config(false);
    c.terms[0].conversion_price_fen = ExactRatio::integer(60);
    c.terms[0].conversion_through = at(2024, 7, 3, 4);
    c.lots[0].units = 4;
    let t = &c.terms[0];
    let sid = &t.series_id;
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let key = (sid.clone(), ActorIdV11("A".into()));
    for (days, expected_shares, tail) in [([2, 2, 2], 5, 0), ([2, 2, 3], 4, 60), ([2, 3, 3], 4, 60)]
    {
        let mut s = s.clone();
        for (i, day) in days.into_iter().enumerate() {
            s = step_node(
                &c,
                &s,
                i,
                W17K3aNodeKindV17::Settlement,
                at(2024, 7, day, i as u16),
                "A",
                election(sid, 1),
            )
            .unwrap()
            .state;
        }
        let s = step_node(
            &c,
            &s,
            3,
            W17K3aNodeKindV17::Settlement,
            at(2024, 7, 4, 0),
            "A",
            W17K3aActionV17::Wait,
        )
        .unwrap()
        .state;
        assert!(s.pending_share_entitlements.is_empty());
        assert_eq!(s.registered_shares[&key], expected_shares);
        assert_eq!(s.conversion_cash_tails_fen[&key], ExactRatio::integer(tail));
        assert_eq!(u128::from(expected_shares) * 60 + tail, 300);
    }
}

fn claim_config() -> W17K3aConfigV17 {
    let mut c = base_config(false);
    for (name, amount) in [("A:one", 75), ("A:two", 125)] {
        c.opening_claims.push(W17K3aClaimV17 {
            claim_id: name.into(),
            holder: ActorIdV11("A".into()),
            series_id: c.terms[0].series_id.clone(),
            principal_fen: ExactRatio::integer(amount),
            interest_fen: ExactRatio::integer(0),
            admitted_fen: ExactRatio::integer(amount),
            priority: W17K3aClaimPriorityV17::PariPassu,
        });
    }
    c.defaults.push(W17K3aDefaultFactV17 {
        default_id: "D".into(),
        at: at(2024, 1, 3, 0),
        evidence: "missed".into(),
        mandate: "terms".into(),
        claim_ids: vec!["A:one".into(), "A:two".into()],
    });
    c.external_enforcement_funding_fen
        .insert("D".into(), ExactRatio::integer(200));
    c
}
fn enforce(c: &W17K3aConfigV17) -> W17K3aStateV17 {
    let s = initialize_w17_k3a_v17(c).unwrap();
    let s = step_node(
        c,
        &s,
        0,
        W17K3aNodeKindV17::Default,
        at(2024, 1, 3, 0),
        "trustee",
        W17K3aActionV17::DeclareDefault {
            default_id: "D".into(),
        },
    )
    .unwrap()
    .state;
    step_node(
        c,
        &s,
        1,
        W17K3aNodeKindV17::Enforcement,
        at(2024, 1, 4, 0),
        "trustee",
        W17K3aActionV17::TrusteeEnforce {
            default_id: "D".into(),
        },
    )
    .unwrap()
    .state
}
fn payment(name: &str, amount: u128) -> W17K3aActionV17 {
    W17K3aActionV17::Pay {
        claim_id: name.into(),
        fen: ExactRatio::integer(amount),
    }
}
#[test]
fn same_holder_recoveries_are_capped_by_claim_and_conserve_the_funded_pool() {
    let c = claim_config();
    for order in [
        [("A:one", 75), ("A:two", 125)],
        [("A:two", 125), ("A:one", 75)],
    ] {
        let mut s = enforce(&c);
        for (i, (name, amount)) in order.iter().enumerate() {
            s = step_node(
                &c,
                &s,
                2 + i,
                W17K3aNodeKindV17::Enforcement,
                at(2024, 1, 5, i as u16),
                "trustee",
                payment(name, *amount),
            )
            .unwrap()
            .state;
            assert!(
                step_node(
                    &c,
                    &s,
                    4 + i,
                    W17K3aNodeKindV17::Enforcement,
                    at(2024, 1, 8, 0),
                    "trustee",
                    payment(name, 1)
                )
                .is_err()
            );
        }
        assert_eq!(
            s.holder_recoveries_fen[&ActorIdV11("A".into())],
            ExactRatio::integer(200)
        );
        assert_eq!(s.trustee_escrow_fen, ExactRatio::integer(0));
        assert_eq!(s.residual_cash_fen, ExactRatio::integer(0));
    }
}
#[test]
fn declared_default_cannot_borrow_another_mandates_enforcement_or_funding() {
    let mut c = claim_config();
    c.defaults[0].claim_ids = vec!["A:one".into()];
    c.defaults.push(W17K3aDefaultFactV17 {
        default_id: "E".into(),
        claim_ids: vec!["A:two".into()],
        ..c.defaults[0].clone()
    });
    let s = enforce(&c);
    let s = step_node(
        &c,
        &s,
        2,
        W17K3aNodeKindV17::Default,
        at(2024, 1, 5, 0),
        "trustee",
        W17K3aActionV17::DeclareDefault {
            default_id: "E".into(),
        },
    )
    .unwrap()
    .state;
    let pay = |s| {
        step_node(
            &c,
            s,
            4,
            W17K3aNodeKindV17::Enforcement,
            at(2024, 1, 8, 0),
            "trustee",
            payment("A:two", 10),
        )
    };
    assert!(pay(&s).is_err());
    let s = step_node(
        &c,
        &s,
        3,
        W17K3aNodeKindV17::Enforcement,
        at(2024, 1, 5, 1),
        "trustee",
        W17K3aActionV17::TrusteeEnforce {
            default_id: "E".into(),
        },
    )
    .unwrap()
    .state;
    assert!(pay(&s).is_err());
}
#[test]
fn tampering_with_title_escrow_tail_or_recovery_invalidates_the_public_state() {
    let c = claim_config();
    let s = enforce(&c);
    for field in 0..7 {
        let mut q = s.clone();
        match field {
            0 => q.bond_lots[0].holder = ActorIdV11("B".into()),
            1 => q.trustee_escrow_fen = ExactRatio::integer(1000),
            2 => {
                q.cash_fen
                    .insert(ActorIdV11("A".into()), ExactRatio::integer(50));
            }
            3 => {
                q.holder_recoveries_fen
                    .insert(ActorIdV11("A".into()), ExactRatio::integer(10));
            }
            4 => q.recovery_fen = ExactRatio::integer(1),
            5 => q.trustee_cost_fen = ExactRatio::integer(1),
            _ => {
                q.conversion_cash_tails_fen.insert(
                    (c.terms[0].series_id.clone(), ActorIdV11("B".into())),
                    ExactRatio::integer(1),
                );
            }
        }
        q.residual_cash_fen = q.trustee_escrow_fen.clone();
        assert!(validate_w17_k3a_state_v17(&c, &q).is_err(), "field {field}");
    }
}

fn meeting_step(
    c: &W17K3aConfigV17,
    s: &W17K3aStateV17,
    day: u8,
    phase: u16,
    kind: W17K3aNodeKindV17,
    actor: &str,
    a: W17K3aActionV17,
) -> Result<W17K3aStateV17, CbPricingError> {
    step_node(c, s, day as usize, kind, at(2024, 1, day, phase), actor, a).map(|t| t.state)
}
#[test]
fn self_convening_requires_the_noticed_series_and_real_registered_par() {
    use W17K3aNodeKindV17 as N;
    let mut c = base_config(true);
    c.meetings[0].emergency_notice_source = Some("trustee default".into());
    c.lots.push(W17K3aBondLotV17 {
        lot_id: "B".into(),
        holder: ActorIdV11("B".into()),
        units: 18,
        ..c.lots[0].clone()
    });
    c.terms.push(W17K3aTermsV17 {
        series_id: BondSeriesIdV17("other".into()),
        ..c.terms[0].clone()
    });
    c.lots.push(W17K3aBondLotV17 {
        lot_id: "other".into(),
        holder: ActorIdV11("other".into()),
        series_id: c.terms[1].series_id.clone(),
        units: 50,
        ..c.lots[0].clone()
    });
    let start = |cfg: &W17K3aConfigV17, actor: &str, day: u8, par: u128| {
        let s = initialize_w17_k3a_v17(cfg).unwrap();
        meeting_step(
            cfg,
            &s,
            day,
            0,
            N::Notice,
            actor,
            W17K3aActionV17::SelfConvene {
                meeting_id: cfg.meetings[0].meeting_id.clone(),
                caller_par: ExactRatio::integer(par),
            },
        )
    };
    assert!(start(&c, "A", 3, 200).is_ok());
    for (actor, day, par) in [
        ("A", 3, 100),
        ("A", 3, 300),
        ("A", 2, 200),
        ("other", 3, 5000),
        ("issuer", 3, 300),
        ("trustee", 3, 500),
    ] {
        assert!(start(&c, actor, day, par).is_err(), "{actor}/{day}/{par}");
    }
    c.lots[0].registered_at = at(2024, 1, 4, 0);
    assert!(start(&c, "A", 3, 200).is_err());
}
#[test]
fn wide_threshold_and_frozen_record_are_verified_against_the_actual_ballots() {
    use W17K3aActionV17 as A;
    use W17K3aNodeKindV17 as N;
    let mut c = base_config(true);
    let mid = c.meetings[0].meeting_id.clone();
    c.meetings[0].threshold = ExactRatio::new(u128::MAX - 1, u128::MAX).unwrap();
    c.meetings[0].quorum = c.meetings[0].threshold.clone();
    let mut s = initialize_w17_k3a_v17(&c).unwrap();
    let close = || A::CloseMeeting {
        meeting_id: mid.clone(),
    };
    let vote = || A::Vote {
        meeting_id: mid.clone(),
        lot_id: "A".into(),
        yes: true,
    };
    s = meeting_step(
        &c,
        &s,
        3,
        0,
        N::Notice,
        "issuer",
        A::CallMeeting {
            meeting_id: mid.clone(),
        },
    )
    .unwrap();
    s = meeting_step(&c, &s, 4, 0, N::Record, "issuer", A::Wait).unwrap();
    let mut bad = s.clone();
    bad.frozen_record_lots
        .get_mut(&mid)
        .unwrap()
        .insert("A".into(), 3);
    assert!(validate_w17_k3a_state_v17(&c, &bad).is_err());
    let attend = A::Attend {
        meeting_id: mid.clone(),
        lot_id: "A".into(),
    };
    assert!(meeting_step(&c, &s, 5, 0, N::Settlement, "A", attend.clone()).is_err());
    s = meeting_step(&c, &s, 5, 0, N::Vote, "A", attend).unwrap();
    s = meeting_step(&c, &s, 5, 1, N::Vote, "A", vote()).unwrap();
    assert!(meeting_step(&c, &s, 5, 2, N::Resolution, "A", close()).is_err());
    assert!(meeting_step(&c, &s, 8, 0, N::Resolution, "outsider", close()).is_err());
    s = meeting_step(&c, &s, 8, 0, N::Resolution, "A", close()).unwrap();
    assert!(s.resolutions[&mid].binding);
    s.resolutions.get_mut(&mid).unwrap().yes_units = 1;
    assert!(validate_w17_k3a_state_v17(&c, &s).is_err());
}
fn meeting_terminal(date: InstitutionalInstant) -> W17K3aNodeV17 {
    W17K3aNodeV17 {
        index: 0,
        kind: W17K3aNodeKindV17::Terminal,
        at: date,
        terminal: true,
        stages: vec![],
        successors: vec![],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
    }
}
#[test]
fn solver_and_transition_observe_the_same_mandatory_dates_and_registered_title() {
    let c = base_config(true);
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let node = meeting_terminal(at(2024, 1, 9, 0));
    assert!(advance_w17_k3a_v17(&c, &s, &node, &[]).is_err());
    assert!(solve_w17_k3a_game_v17(&c, &s, &[node]).is_err());
}
#[test]
fn terminal_values_include_cash_recoveries_and_reject_double_counted_defaulted_bonds() {
    use W17K3aNodeKindV17 as N;
    let mut c = claim_config();
    let holder = ActorIdV11("A".into());
    c.opening_cash_fen
        .insert(holder.clone(), ExactRatio::integer(2));
    c.opening_cash_fen
        .insert(ActorIdV11("observer".into()), ExactRatio::integer(11));
    let s = enforce(&c);
    let s = meeting_step(
        &c,
        &s,
        5,
        0,
        N::Enforcement,
        "trustee",
        payment("A:one", 75),
    )
    .unwrap();
    let mut node = meeting_terminal(at(2024, 1, 8, 0));
    node.terminal_cash_fen
        .insert(holder.clone(), ExactRatio::integer(7));
    node.terminal_marks_fen
        .insert(c.terms[0].series_id.clone(), ExactRatio::integer(105));
    let result = solve_w17_k3a_game_v17(&c, &s, std::slice::from_ref(&node)).unwrap();
    assert_eq!(
        result.values_fen[&holder],
        ExactValueV11::from_fen(82).unwrap()
    );
    assert_eq!(
        result.values_fen[&c.trustee],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(
        result.values_fen[&ActorIdV11("observer".into())],
        ExactValueV11::from_fen(11).unwrap()
    );
    let verified = verify_w17_k3a_deviation_v17(&c, &s, &[node], &result.policy).unwrap();
    assert_eq!(
        verified.max_unilateral_deviation_fen,
        Some(ExactRatio::integer(0))
    );
}
#[test]
fn conversion_game_uses_one_mark_per_remaining_bond_and_entitlements_once() {
    use W17K3aActionV17 as A;
    let mut c = base_config(false);
    let sid = c.terms[0].series_id.clone();
    let holder = c.lots[0].holder.clone();
    c.terminal_marks_fen
        .insert(sid.clone(), ExactRatio::integer(120));
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let terminal = W17K3aNodeV17 {
        index: 1,
        terminal_marks_fen: BTreeMap::from([(sid.clone(), ExactRatio::integer(105))]),
        ..meeting_terminal(at(2024, 7, 3, 0))
    };
    let elect = W17K3aNodeV17 {
        index: 0,
        kind: W17K3aNodeKindV17::Settlement,
        at: c.terms[0].conversion_from.clone(),
        stages: vec![W17K3aStageV17 {
            actor: holder.clone(),
            actions: vec![
                ("a wait".into(), A::Wait),
                ("b convert".into(), election(&sid, 1)),
            ],
        }],
        successors: vec![ExactEdgeV11 {
            child: 1,
            probability: ExactRatio::integer(1),
            discount: ExactRatio::integer(1),
        }],
        terminal_cash_fen: BTreeMap::new(),
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    let nodes = [elect, terminal];
    let result = solve_w17_k3a_game_v17(&c, &s, &nodes).unwrap();
    // A unit converts to three shares at par 100, a tail of ten and one bond marked 105 remains.
    assert_eq!(
        result.values_fen[&holder],
        ExactValueV11::from_fen(415).unwrap()
    );
    assert_eq!(result.policy.choices.values().next().unwrap(), "b convert");
    verify_w17_k3a_deviation_v17(&c, &s, &nodes, &result.policy).unwrap();
}

#[test]
fn same_instant_elections_pool_and_stage_menus_must_be_unambiguous() {
    let mut c = base_config(false);
    c.terms[0].conversion_price_fen = ExactRatio::integer(60);
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let t = &c.terms[0];
    let actor = c.lots[0].holder.clone();
    let actions = vec![("elect".into(), election(&t.series_id, 1))];
    let mut n = W17K3aNodeV17 {
        kind: W17K3aNodeKindV17::Settlement,
        terminal: false,
        stages: vec![
            W17K3aStageV17 {
                actor: actor.clone(),
                actions
            };
            2
        ],
        ..meeting_terminal(t.conversion_from.clone())
    };
    let choice = |stage| W17K3aChoiceV17 {
        stage,
        action_id: "elect".into(),
    };
    assert!(advance_w17_k3a_v17(&c, &s, &n, &[choice(1), choice(0)]).is_err());
    assert!(advance_w17_k3a_v17(&c, &s, &n, &[choice(1)]).is_err());
    let q = advance_w17_k3a_v17(&c, &s, &n, &[choice(0), choice(1)])
        .unwrap()
        .state;
    let key = (t.series_id.clone(), actor);
    assert_eq!(q.pending_share_entitlements[&key].1, 3);
    assert_eq!(q.conversion_cash_tails_fen[&key], ExactRatio::integer(20));
    n.stages[0]
        .actions
        .push(("elect".into(), W17K3aActionV17::Wait));
    assert!(advance_w17_k3a_v17(&c, &s, &n, &[choice(0), choice(1)]).is_err());
}

#[test]
fn settlement_of_remaining_bonds_does_not_depend_on_election_order() {
    let mut c = base_config(false);
    let t = &mut c.terms[0];
    t.put_from = t.conversion_from.clone();
    let id = t.series_id.clone();
    let actor = c.lots[0].holder.clone();
    let key = (id.clone(), actor.clone());
    let put = W17K3aActionV17::ElectPut {
        series_id: id.clone(),
        units: 1,
    };
    let conversion = election(&id, 1);
    let initial = initialize_w17_k3a_v17(&c).unwrap();
    for actions in [[put.clone(), conversion.clone()], [conversion, put]] {
        let mut s = initial.clone();
        for (i, a) in actions.into_iter().enumerate() {
            s = step_node(
                &c,
                &s,
                i,
                W17K3aNodeKindV17::Settlement,
                at(2024, 7, 2, i as u16),
                "A",
                a,
            )
            .unwrap()
            .state;
        }
        assert_eq!(s.put_claims[&key], ExactRatio::integer(100));
        assert_eq!(s.conversion_claims[&key], ExactRatio::integer(100));
        assert_eq!(s.bond_lots[0].units, 0);
        let q = solve_w17_k3a_game_v17(&c, &s, &[meeting_terminal(at(2024, 7, 2, 2))]).unwrap();
        assert_eq!(q.values_fen[&actor], ExactValueV11::from_fen(410).unwrap());
    }
}

#[test]
fn malformed_claim_and_payment_references_are_rejected() {
    let c = claim_config();
    for field in 0..4 {
        let mut bad = c.clone();
        match field {
            0 => bad.opening_claims[0].series_id.0 = "other".into(),
            1 => bad.opening_claims[0].holder.0.clear(),
            2 => {
                bad.terminal_marks_fen
                    .insert(BondSeriesIdV17("other".into()), ExactRatio::integer(100));
            }
            _ => {
                bad.opening_cash_fen
                    .insert(ActorIdV11(String::new()), ExactRatio::integer(1));
            }
        }
        assert!(initialize_w17_k3a_v17(&bad).is_err());
    }
    let s = enforce(&c);
    for marker in [
        "paid:1:0:A:one",
        "paid:01:1:A:one",
        "paid:1:1:missing",
        "paid:1:1:A:two",
        "convert:999:0:1:1:A",
    ] {
        let mut bad = s.clone();
        bad.processed_ids.insert(marker.into());
        assert!(validate_w17_k3a_state_v17(&c, &bad).is_err());
    }
}
#[test]
fn elected_principal_cannot_also_support_recovery_on_the_same_bonds() {
    use W17K3aActionV17 as A;
    use W17K3aNodeKindV17 as N;
    let mut c = claim_config();
    c.defaults[0].at = at(2024, 7, 3, 0);
    for conversion in [true, false] {
        c.terms[0].put_from = at(2024, 7, 2, 0);
        let id = &c.terms[0].series_id;
        let s = initialize_w17_k3a_v17(&c).unwrap();
        let action = if conversion {
            election(id, 2)
        } else {
            A::ElectPut {
                series_id: id.clone(),
                units: 2,
            }
        };
        let s = step_node(&c, &s, 0, N::Settlement, at(2024, 7, 2, 0), "A", action)
            .unwrap()
            .state;
        assert_eq!(s.bond_lots[0].units, 0);
        assert!(
            step_node(
                &c,
                &s,
                1,
                N::Default,
                c.defaults[0].at.clone(),
                "trustee",
                A::DeclareDefault {
                    default_id: "D".into()
                }
            )
            .is_err()
        );
    }
}

#[test]
fn infeasible_convening_does_not_prevent_wait_in_a_valid_game() {
    use W17K3aActionV17 as A;
    let mut c = base_config(true);
    c.meetings[0].emergency_notice_source = Some("trustee failure".into());
    let m = &c.meetings[0];
    c.terminal_marks_fen
        .insert(m.series_id.clone(), ExactRatio::integer(100));
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let terminal = W17K3aNodeV17 {
        index: 1,
        ..meeting_terminal(m.record_at.clone())
    };
    let notice = W17K3aNodeV17 {
        kind: W17K3aNodeKindV17::Notice,
        terminal: false,
        stages: vec![W17K3aStageV17 {
            actor: c.lots[0].holder.clone(),
            actions: vec![
                (
                    "excess".into(),
                    A::SelfConvene {
                        meeting_id: m.meeting_id.clone(),
                        caller_par: ExactRatio::integer(300),
                    },
                ),
                ("wait".into(), A::Wait),
            ],
        }],
        successors: vec![ExactEdgeV11 {
            child: 1,
            probability: ExactRatio::integer(1),
            discount: ExactRatio::integer(1),
        }],
        ..meeting_terminal(m.notice_at.clone())
    };
    let nodes = [notice, terminal];
    let result = solve_w17_k3a_game_v17(&c, &s, &nodes).unwrap();
    assert_eq!(result.policy.choices.values().next().unwrap(), "wait");
    verify_w17_k3a_deviation_v17(&c, &s, &nodes, &result.policy).unwrap();
}
#[test]
fn shifting_an_election_to_a_later_lot_is_not_a_valid_checkpoint() {
    let mut c = base_config(false);
    c.lots.push(W17K3aBondLotV17 {
        lot_id: "B:second".into(),
        ..c.lots[0].clone()
    });
    let s = initialize_w17_k3a_v17(&c).unwrap();
    let mut s = step_node(
        &c,
        &s,
        0,
        W17K3aNodeKindV17::Settlement,
        at(2024, 7, 2, 0),
        "A",
        election(&c.terms[0].series_id, 1),
    )
    .unwrap()
    .state;
    s.bond_lots[0].units += 1;
    s.bond_lots[2].units -= 1;
    let marker = s.processed_ids.pop_first().unwrap();
    let prefix = marker.strip_suffix(":A").unwrap();
    s.processed_ids.insert(format!("{prefix}:B:second"));
    assert!(validate_w17_k3a_state_v17(&c, &s).is_err());
}
#[test]
fn explicit_claims_for_an_unlisted_holder_are_paid_only_from_their_mandate() {
    let mut c = claim_config();
    for claim in &mut c.opening_claims {
        claim.holder = ActorIdV11("outside".into());
    }
    let s = enforce(&c);
    let s = meeting_step(
        &c,
        &s,
        5,
        0,
        W17K3aNodeKindV17::Enforcement,
        "trustee",
        payment("A:one", 75),
    )
    .unwrap();
    let mut n = meeting_terminal(at(2024, 1, 8, 0));
    n.terminal_marks_fen
        .insert(c.terms[0].series_id.clone(), ExactRatio::integer(99));
    let v = solve_w17_k3a_game_v17(&c, &s, &[n]).unwrap().values_fen;
    assert_eq!(
        v[&ActorIdV11("A".into())],
        ExactValueV11::from_fen(198).unwrap()
    );
    assert_eq!(
        v[&ActorIdV11("outside".into())],
        ExactValueV11::from_fen(75).unwrap()
    );
    assert_eq!(v[&c.trustee], ExactValueV11::from_fen(0).unwrap());
}
#[test]
fn same_clock_checkpoint_continuation_preserves_the_original_lot_order_and_frozen_record() {
    use W17K3aActionV17 as A;
    use W17K3aNodeKindV17 as N;
    let mut c = base_config(true);
    let id = c.terms[0].series_id.clone();
    c.terms[0].conversion_price_fen = ExactRatio::integer(60);
    let m = &mut c.meetings[0];
    m.notice_at = at(2024, 7, 1, 0);
    m.record_at = at(2024, 7, 2, 0);
    m.vote_open_at = at(2024, 7, 3, 0);
    m.vote_close_at = at(2024, 7, 4, 0);
    m.effective_at = at(2024, 7, 5, 0);
    let m = &c.meetings[0];
    let start = initialize_w17_k3a_v17(&c).unwrap();
    let called = step_node(
        &c,
        &start,
        0,
        N::Notice,
        m.notice_at.clone(),
        "issuer",
        A::CallMeeting {
            meeting_id: m.meeting_id.clone(),
        },
    )
    .unwrap()
    .state;
    let first = step_node(
        &c,
        &called,
        1,
        N::Settlement,
        m.record_at.clone(),
        "A",
        election(&id, 1),
    )
    .unwrap()
    .state;
    let second = step_node(
        &c,
        &first,
        2,
        N::Settlement,
        m.record_at.clone(),
        "A",
        election(&id, 1),
    )
    .unwrap()
    .state;
    assert_eq!(second.frozen_record_lots[&m.meeting_id]["A"], 2);
    let key = (id, c.lots[0].holder.clone());
    assert_eq!(second.pending_share_entitlements[&key].1, 3);
    assert_eq!(
        second.conversion_cash_tails_fen[&key],
        ExactRatio::integer(20)
    );
    let terminal = meeting_terminal(m.record_at.clone());
    let solved = solve_w17_k3a_game_v17(&c, &second, &[terminal]).unwrap();
    assert_eq!(
        solved.values_fen[&key.1],
        ExactValueV11::from_fen(320).unwrap()
    );
    assert!(
        step_node(
            &c,
            &second,
            3,
            N::Settlement,
            m.notice_at.clone(),
            "A",
            A::Wait
        )
        .is_err()
    );
}
