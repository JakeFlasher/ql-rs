use ccb::*;
use std::collections::{BTreeMap, BTreeSet};
fn date(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}
fn at(m: u8, d: u8) -> InstitutionalInstant {
    InstitutionalInstant {
        date: date(2026, m, d),
        phase: 1,
        sequence: 0,
    }
}
fn a(s: &str) -> ActorIdV11 {
    ActorIdV11(s.into())
}
fn acct(s: &str) -> ShortSwingAccountIdV16 {
    ShortSwingAccountIdV16(s.into())
}
fn sec(s: &str) -> ShortSwingSecurityIdV16 {
    ShortSwingSecurityIdV16(s.into())
}
fn who(s: &str) -> ShortSwingSubjectIdV16 {
    ShortSwingSubjectIdV16(s.into())
}
fn q(n: u128) -> ExactRatio {
    ExactRatio::integer(n)
}
fn r(n: u128, d: u128) -> ExactRatio {
    ExactRatio::new(n, d).unwrap()
}
fn fixture() -> W16K3aConfigV16 {
    let names = ["issuer", "trader", "market", "shareholder", "fee"];
    W16K3aConfigV16 {
        matching: MatchingProfileV16::PrcSameVariety,
        pairing: ShortSwingPairingV16::FeasibleHighSellLowBuy,
        calculation_basis:
            "Resolved highest-sell/lowest-buy, feasible priority, pairwise no-loss offset".into(),
        effective_from: date(2026, 4, 7),
        window: ShortSwingWindowV16 {
            legal_basis:
                "Civil Code 200-204: corresponding date inclusive, no unresolved holiday extension"
                    .into(),
            inclusive_corresponding_day: true,
            holiday_extensions: BTreeMap::new(),
        },
        board_demand_holiday_extensions: BTreeMap::new(),
        reassessment_refund_authority: "resolved restitution order".into(),
        calendar: ChinaExchangeCalendar::for_horizon(
            Venue::Sse,
            2026,
            2026,
            CalendarHorizonPolicy::StrictReleasedOnly,
        )
        .unwrap(),
        accounts: names
            .iter()
            .map(|s| ShortSwingAccountV16 {
                id: acct(s),
                beneficial_owner: a(s),
                decision_actor: a(s),
                registered_holder: a(s),
                product: None,
                nominee_only: false,
            })
            .collect(),
        products: vec![],
        issuers: vec![ShortSwingIssuerV16 {
            issuer: a("issuer"),
            board: a("board"),
            cash_account: acct("issuer"),
            opening_issued_shares: 100,
        }],
        securities: vec![ShortSwingSecurityV16 {
            id: sec("stock"),
            obligor: a("issuer"),
            art44_issuer: a("issuer"),
            underlying: None,
            variety: ShortSwingVarietyV16::Stock,
            currency: ShortSwingCurrencyV16::CnyFen,
            comparable_unit_basis: "one ordinary share".into(),
            opening_units: 100,
            bond_terms: None,
        }],
        attribution: names
            .iter()
            .map(|s| ShortSwingAttributionV16 {
                account: acct(s),
                issuer: a("issuer"),
                subject: who(s),
                valid_from: at(4, 7),
                valid_through: at(12, 31),
                authority_source: "resolved beneficial/borrowed-account register".into(),
                foreign_investor_id: None,
                product_ring_fence: false,
            })
            .collect(),
        identities: names
            .iter()
            .map(|s| ShortSwingIdentityV16 {
                subject: who(s),
                issuer: a("issuer"),
                valid_from: at(4, 7),
                valid_through: at(12, 31),
                insider: false,
                external_registered_shares: 0,
                source: "dated identity register".into(),
            })
            .collect(),
        offers: vec![],
        cash_flows: vec![],
        earnings: vec![],
        resets: vec![],
        calls: vec![],
        judgments: vec![],
        collection_authorities: vec![],
        utilities: vec![],
        opening: ShortSwingOpeningV16 {
            at: at(7, 1),
            cash: names
                .iter()
                .map(|s| ((acct(s), ShortSwingCurrencyV16::CnyFen), q(1000)))
                .collect(),
            lots: [("trader", 50), ("market", 49), ("shareholder", 1)]
                .into_iter()
                .map(|(name, units)| ShortSwingTitleLotV16 {
                    id: format!("opening:{name}"),
                    account: acct(name),
                    security: sec("stock"),
                    units,
                    registered_at: at(4, 7),
                    sale_from: date(2026, 4, 7),
                })
                .collect(),
            history: vec![],
            seeded_cash_flows: vec![],
            recovery_checkpoints: vec![],
        },
        limits: ExactVerifyConfigV11 {
            scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
            epsilon_fen: q(0),
            max_histories: 64,
            max_action_evaluations: 128,
            max_depth: 32,
        },
        max_actions_per_stage: 8,
    }
}
fn trade(
    id: &str,
    side: ShortSwingSideV16,
    when: InstitutionalInstant,
    price: u128,
) -> ShortSwingTradeV16 {
    ShortSwingTradeV16 {
        id: ShortSwingTradeIdV16(id.into()),
        account: acct("trader"),
        counterparty: acct("market"),
        security: sec("stock"),
        side,
        executed_at: when.clone(),
        registered_at: when,
        native_units: 1,
        consideration_minor: q(price),
        currency: ShortSwingCurrencyV16::CnyFen,
        subject: who("trader"),
        covered_at_registration: true,
        same_variety_units_per_native: q(1),
        frozen_share_equivalents_per_native: q(1),
        comparison_fen_per_minor: q(1),
        price_includes_accrual: false,
        exclusion: None,
    }
}
fn pair(c: &mut W16K3aConfigV16, gain: u128) {
    c.opening.history = vec![
        trade("buy", ShortSwingSideV16::Buy, at(5, 1), 1),
        trade("sell", ShortSwingSideV16::Sell, at(6, 1), 1 + gain),
    ];
}
fn node(when: InstitutionalInstant) -> ShortSwingNodeV16 {
    ShortSwingNodeV16 {
        index: 0,
        at: when,
        stages: vec![],
        successors: vec![],
        judgment_ids: vec![],
        terminal_prices_fen: BTreeMap::from([(
            sec("stock"),
            ShortSwingMarkV16::FixedPerUnitFen(q(10)),
        )]),
        terminal_fx_fen: BTreeMap::new(),
        exact_continuation_fen: None,
    }
}
fn advance(
    c: &W16K3aConfigV16,
    s: &W16K3aStateV16,
    when: InstitutionalInstant,
    actor: &str,
    action: ShortSwingActionV16,
) -> W16K3aStateV16 {
    let mut n = node(when);
    n.stages.push(ShortSwingStageV16 {
        actor: a(actor),
        actions: vec![("do".into(), action)],
    });
    let t = advance_short_swing_v16(
        c,
        s,
        &n,
        &[ShortSwingChoiceV16 {
            stage: 0,
            action_id: "do".into(),
        }],
    )
    .unwrap();
    assert!(t.currency_residual.values().all(|x| x.numerator == 0));
    assert!(t.share_residual.values().all(|x| *x == 0));
    assert!(t.bond_residual.values().all(|x| *x == 0));
    assert_eq!(t.claim_residual_fen.numerator, 0);
    t.state
}
fn root(s: &W16K3aStateV16) -> ShortSwingRecoveryIdV16 {
    s.snapshot().recoveries.keys().next().unwrap().clone()
}
fn bond(c: &mut W16K3aConfigV16, variety: ShortSwingVarietyV16) {
    c.securities.push(ShortSwingSecurityV16 {
        id: sec("bond"),
        obligor: a("issuer"),
        art44_issuer: a("issuer"),
        underlying: Some(sec("stock")),
        variety,
        currency: ShortSwingCurrencyV16::CnyFen,
        comparable_unit_basis: "one face-100 bond".into(),
        opening_units: 2,
        bond_terms: Some(ShortSwingBondTermsV16 {
            principal_per_unit: q(100),
            opening_strike: q(50),
            issue_end: date(2025, 12, 1),
            conversion_from: at(6, 1),
            conversion_through: at(12, 31),
            issuer_account: acct("issuer"),
            exchange_source_account: Some(acct("market")),
            delivery_schedule: BTreeMap::from([
                (at(7, 1), (at(7, 6), date(2026, 7, 7))),
                (at(7, 2), (at(7, 6), date(2026, 7, 7))),
            ]),
            put_schedule: BTreeMap::from([(at(7, 1), (q(100), at(7, 2)))]),
        }),
    });
    c.opening.lots.push(ShortSwingTitleLotV16 {
        id: "bond-title".into(),
        account: acct("trader"),
        security: sec("bond"),
        units: 2,
        registered_at: at(4, 7),
        sale_from: date(2026, 4, 7),
    });
}
#[test]
fn calendar_months_are_not_sessions_or_180_days() {
    let mut w = fixture().window;
    for (first, end) in [
        (date(2023, 8, 31), date(2024, 2, 29)),
        (date(2024, 8, 31), date(2025, 2, 28)),
        (date(2026, 4, 7), date(2026, 10, 7)),
    ] {
        assert!(within_short_swing_window_v16(first, end, &w).unwrap());
        assert!(!within_short_swing_window_v16(first, end.add_days(1), &w).unwrap());
        w.inclusive_corresponding_day = false;
        assert!(!within_short_swing_window_v16(first, end, &w).unwrap());
        w.inclusive_corresponding_day = true;
    }
    assert!(within_short_swing_window_v16(date(2026, 4, 7), date(2026, 4, 7), &w).unwrap());
    let calendar = ChinaExchangeCalendar::for_horizon(
        Venue::Sse,
        2026,
        2026,
        CalendarHorizonPolicy::StrictReleasedOnly,
    )
    .unwrap();
    calendar.validate_exchange_only_v16().unwrap();
}
#[test]
fn statutory_varieties_are_separate_and_hypothetical_units_stay_frozen() {
    let mut c = fixture();
    bond(&mut c, ShortSwingVarietyV16::ConvertibleBond);
    pair(&mut c, 10);
    c.opening.history[0].security = sec("bond");
    let s = initialize_short_swing_v16(&c).unwrap();
    assert!(assess_short_swing_v16(&c, &s).unwrap().pairs.is_empty());
    c.matching = MatchingProfileV16::HypotheticalCrossSecurity;
    c.opening.history[0].frozen_share_equivalents_per_native = q(2);
    let s = initialize_short_swing_v16(&c).unwrap();
    let p = assess_short_swing_v16(&c, &s).unwrap();
    assert_eq!(p.pairs[0].quantity, q(1));
    assert_eq!(p.pairs[0].gain_fen, r(21, 2));
    assert_eq!(p.unmatched[&ShortSwingTradeIdV16("buy".into())], q(1));
}
#[test]
fn high_low_priority_is_stable_and_never_reuses_capacity() {
    let mut c = fixture();
    c.opening.at = at(12, 1);
    c.opening.history = vec![
        trade("new-buy", ShortSwingSideV16::Buy, at(6, 1), 1),
        trade("old-buy", ShortSwingSideV16::Buy, at(4, 7), 2),
        trade("high", ShortSwingSideV16::Sell, at(6, 15), 10),
        trade("late", ShortSwingSideV16::Sell, at(11, 1), 9),
    ];
    let first = assess_short_swing_v16(&c, &initialize_short_swing_v16(&c).unwrap()).unwrap();
    assert_eq!(first.by_subject_fen[&(a("issuer"), who("trader"))], q(9));
    assert_eq!(first.pairs.len(), 1);
    c.opening.history.reverse();
    let second = assess_short_swing_v16(&c, &initialize_short_swing_v16(&c).unwrap()).unwrap();
    assert_eq!(first.pairs[0].buy, second.pairs[0].buy);
    assert_eq!(first.unmatched, second.unmatched);
}
#[test]
fn registration_identity_is_asymmetric_and_five_percent_exact() {
    let mut c = fixture();
    pair(&mut c, 10);
    c.opening.lots[0].units = 4;
    c.opening.lots[1].units = 95;
    initialize_short_swing_v16(&c).unwrap();
    c.opening.lots[0].units = 3;
    c.opening.lots[1].units = 96;
    assert!(initialize_short_swing_v16(&c).is_err());
    for buy_first in [true, false] {
        for buy_covered in [false, true] {
            for sell_covered in [false, true] {
                let (buy, sell) = if buy_first {
                    (at(5, 1), at(6, 1))
                } else {
                    (at(6, 1), at(5, 1))
                };
                c.opening.history = vec![
                    trade("buy", ShortSwingSideV16::Buy, buy, 1),
                    trade("sell", ShortSwingSideV16::Sell, sell, 11),
                ];
                c.identities.retain(|x| x.subject != who("trader"));
                for (t, covered) in c
                    .opening
                    .history
                    .iter_mut()
                    .zip([buy_covered, sell_covered])
                {
                    t.covered_at_registration = covered;
                    c.identities.push(ShortSwingIdentityV16 {
                        subject: who("trader"),
                        issuer: a("issuer"),
                        valid_from: t.registered_at.clone(),
                        valid_through: t.registered_at.clone(),
                        insider: covered,
                        external_registered_shares: 0,
                        source: "dated appointment".into(),
                    });
                }
                let s = initialize_short_swing_v16(&c).unwrap();
                let result = assess_short_swing_v16(&c, &s).unwrap();
                assert_eq!(
                    result.pairs.len(),
                    usize::from(sell_covered),
                    "buy first {buy_first}, buy covered {buy_covered}, sell covered {sell_covered}"
                );
            }
        }
    }
}
#[test]
fn all_resolved_article6_classes_and_anti_abuse_are_explicit() {
    use ShortSwingArticle6V16::*;
    let mut c = fixture();
    pair(&mut c, 10);
    for clause in [
        PreferredConversion,
        EbExchangeRedemptionPut,
        CbConversionRedemptionPut,
        EtfAndExactIndexTracking,
        NonTradingTransfer,
        GratuitousStateTransfer,
        EquityIncentive,
        StandbyUnderwriting,
        CompliantMarketMaking,
        OrderedRepurchaseArt24,
        ViolationBuyback,
        FinancialStability,
        OtherCsrc,
    ] {
        c.opening.history[0].exclusion = Some(ShortSwingExclusionV16 {
            clause,
            underlying_event_id: "resolved-event".into(),
            factual_basis: "resolved authoritative classification".into(),
            anti_abuse_exception_applies: false,
        });
        let s = initialize_short_swing_v16(&c).unwrap();
        assert!(assess_short_swing_v16(&c, &s).unwrap().pairs.is_empty());
        c.opening.history[0]
            .exclusion
            .as_mut()
            .unwrap()
            .anti_abuse_exception_applies = true;
        assert_eq!(
            assess_short_swing_v16(&c, &initialize_short_swing_v16(&c).unwrap())
                .unwrap()
                .pairs
                .len(),
            1
        );
    }
    c.opening.history[0]
        .exclusion
        .as_mut()
        .unwrap()
        .factual_basis
        .clear();
    assert!(initialize_short_swing_v16(&c).is_err());
}
#[test]
fn costs_fruit_and_partial_fen_recovery_remain_exact() {
    let mut c = fixture();
    pair(&mut c, 5);
    for (id, from, to, amount, trade, kind) in [
        (
            "cost-a",
            "trader",
            "fee",
            r(1, 3),
            "buy",
            ShortSwingEarningsKindV16::DeductibleCost,
        ),
        (
            "cost-b",
            "trader",
            "fee",
            r(1, 2),
            "sell",
            ShortSwingEarningsKindV16::DeductibleCost,
        ),
        (
            "fruit",
            "issuer",
            "trader",
            r(1, 10),
            "buy",
            ShortSwingEarningsKindV16::IncludedFruit,
        ),
    ] {
        c.cash_flows.push(ShortSwingCashFlowV16 {
            id: id.into(),
            from: acct(from),
            to: acct(to),
            currency: ShortSwingCurrencyV16::CnyFen,
            amount,
            record_at: Some(at(6, 1)),
            pay_at: at(7, 2),
        });
        c.earnings.push(ShortSwingEarningsV16 {
            flow_id: id.into(),
            trade: ShortSwingTradeIdV16(trade.into()),
            kind,
            fraction: q(1),
            legal_basis: "resolved recoverable earnings".into(),
        });
    }
    let s = initialize_short_swing_v16(&c).unwrap();
    let id = root(&s);
    assert_eq!(s.snapshot().recoveries[&id].outstanding_fen, r(64, 15));
    let s = advance(
        &c,
        &s,
        at(7, 1),
        "trader",
        ShortSwingActionV16::Remit {
            recovery: id.clone(),
            payer: acct("trader"),
            fen: q(4),
        },
    );
    assert_eq!(s.snapshot().recoveries[&id].outstanding_fen, r(4, 15));
    let s = advance(&c, &s, at(7, 2), "trader", ShortSwingActionV16::Wait);
    assert_eq!(
        s.snapshot().cash[&(acct("trader"), ShortSwingCurrencyV16::CnyFen)],
        r(14929, 15)
    );
}
#[test]
fn refund_paid_identity_survives_partial_refund_replay_and_upward_reassessment() {
    let mut c = fixture();
    pair(&mut c, 10);
    let s = initialize_short_swing_v16(&c).unwrap();
    let id = root(&s);
    let s = advance(
        &c,
        &s,
        at(7, 1),
        "trader",
        ShortSwingActionV16::Remit {
            recovery: id.clone(),
            payer: acct("trader"),
            fen: q(10),
        },
    );
    c.judgments.push(ShortSwingJudgmentV16 {
        id: "reduce".into(),
        recovery: id.clone(),
        at: at(7, 2),
        collectible_fen: q(8),
        jointly_liable_accounts: BTreeSet::new(),
        authority_source: "final judgment".into(),
    });
    let mut n = node(at(7, 2));
    n.judgment_ids = vec!["reduce".into()];
    let s = advance_short_swing_v16(&c, &s, &n, &[]).unwrap().state;
    assert_eq!(s.snapshot().recoveries[&id].refund_fen, q(2));
    let s = advance(
        &c,
        &s,
        at(7, 3),
        "board",
        ShortSwingActionV16::Refund {
            recovery: id.clone(),
            payee: acct("trader"),
            fen: q(1),
        },
    );
    assert_eq!(s.snapshot().recoveries[&id].refund_fen, q(1));
    let s = advance(
        &c,
        &s,
        at(7, 6),
        "board",
        ShortSwingActionV16::Refund {
            recovery: id.clone(),
            payee: acct("trader"),
            fen: q(1),
        },
    );
    assert_eq!(s.snapshot().recoveries[&id].paid_fen, q(10));
    assert_eq!(s.snapshot().recoveries[&id].refund_fen, q(0));
    assert_eq!(
        s.snapshot().cash[&(acct("trader"), ShortSwingCurrencyV16::CnyFen)],
        q(992)
    );
    assert!(advance_short_swing_v16(&c, &s, &n, &[]).is_err());
    c.judgments.push(ShortSwingJudgmentV16 {
        id: "raise".into(),
        recovery: id.clone(),
        at: at(7, 7),
        collectible_fen: q(9),
        jointly_liable_accounts: BTreeSet::new(),
        authority_source: "authorized adjustment".into(),
    });
    let mut n = node(at(7, 7));
    n.judgment_ids = vec!["raise".into()];
    let s = advance_short_swing_v16(&c, &s, &n, &[]).unwrap().state;
    assert_eq!(s.snapshot().recoveries[&id].outstanding_fen, q(1));
}
#[test]
fn partial_board_collection_does_not_reset_or_extinguish_shareholder_demand() {
    let mut c = fixture();
    pair(&mut c, 100);
    let s = initialize_short_swing_v16(&c).unwrap();
    let id = root(&s);
    c.collection_authorities
        .push(ShortSwingCollectionAuthorityV16 {
            recovery: id.clone(),
            payer: acct("trader"),
            from: at(7, 1),
            through: at(12, 1),
            maximum_fen: q(100),
            authority_source: "payer mandate".into(),
        });
    let s = advance(
        &c,
        &s,
        at(7, 1),
        "shareholder",
        ShortSwingActionV16::DemandRecovery {
            recovery: id.clone(),
        },
    );
    let s = advance(
        &c,
        &s,
        at(7, 2),
        "board",
        ShortSwingActionV16::BoardCollect {
            recovery: id.clone(),
            payer: acct("trader"),
            fen: q(1),
        },
    );
    assert_eq!(s.snapshot().recoveries[&id].outstanding_fen, q(99));
    assert!(s.snapshot().recoveries[&id].board_executed_at.is_none());
    let s = advance(
        &c,
        &s,
        at(7, 30),
        "shareholder",
        ShortSwingActionV16::DemandRecovery {
            recovery: id.clone(),
        },
    );
    assert_eq!(
        s.snapshot().recoveries[&id].demand_received_at,
        Some(at(7, 1))
    );
    c.cash_flows.push(ShortSwingCashFlowV16 {
        id: "suit-fee".into(),
        from: acct("shareholder"),
        to: acct("fee"),
        currency: ShortSwingCurrencyV16::CnyFen,
        amount: q(1),
        record_at: None,
        pay_at: at(8, 1),
    });
    let mut n = node(at(7, 31));
    n.stages = vec![ShortSwingStageV16 {
        actor: a("shareholder"),
        actions: vec![(
            "sue".into(),
            ShortSwingActionV16::SueForIssuer {
                recovery: id.clone(),
                cost_flow_id: "suit-fee".into(),
            },
        )],
    }];
    assert!(
        advance_short_swing_v16(
            &c,
            &s,
            &n,
            &[ShortSwingChoiceV16 {
                stage: 0,
                action_id: "sue".into()
            }]
        )
        .is_err()
    );
    let s = advance(
        &c,
        &s,
        at(8, 1),
        "shareholder",
        ShortSwingActionV16::SueForIssuer {
            recovery: id.clone(),
            cost_flow_id: "suit-fee".into(),
        },
    );
    assert_eq!(
        s.snapshot().recoveries[&id].shareholder_suit,
        Some(a("shareholder"))
    );
    assert_eq!(
        s.snapshot().cash[&(acct("shareholder"), ShortSwingCurrencyV16::CnyFen)],
        q(999)
    );
}
#[test]
fn conversion_and_eb_exchange_preserve_unique_title_and_separate_entitlement() {
    for variety in [
        ShortSwingVarietyV16::ConvertibleBond,
        ShortSwingVarietyV16::ExchangeableBond,
    ] {
        let mut c = fixture();
        bond(&mut c, variety);
        let s = initialize_short_swing_v16(&c).unwrap();
        let s = advance(
            &c,
            &s,
            at(7, 1),
            "trader",
            ShortSwingActionV16::Convert {
                account: acct("trader"),
                series: sec("bond"),
                units: 1,
                delivery_id: "conversion:one".into(),
            },
        );
        assert_eq!(s.snapshot().pending.len(), 1);
        assert_eq!(s.snapshot().retired[&sec("bond")], 1);
        assert_eq!(
            s.snapshot().issued.get(&sec("stock")).copied().unwrap_or(0),
            if variety == ShortSwingVarietyV16::ConvertibleBond {
                2
            } else {
                0
            }
        );
        assert!(s.snapshot().trades.is_empty());
        let s = advance(
            &c,
            &s,
            at(7, 2),
            "trader",
            ShortSwingActionV16::Convert {
                account: acct("trader"),
                series: sec("bond"),
                units: 1,
                delivery_id: "conversion:two".into(),
            },
        );
        let s = advance(&c, &s, at(7, 6), "trader", ShortSwingActionV16::Wait);
        assert!(s.snapshot().pending.is_empty());
        assert_eq!(
            s.snapshot()
                .lots
                .iter()
                .filter(|l| l.id.starts_with("conversion:"))
                .count(),
            2
        );
    }
}
#[test]
fn calls_only_bind_when_announced_and_not_waived() {
    let mut c = fixture();
    bond(&mut c, ShortSwingVarietyV16::ConvertibleBond);
    c.calls.push(ShortSwingCallV16 {
        id: "call".into(),
        series: sec("bond"),
        announce_at: at(6, 30),
        last_convert_at: at(6, 30),
        waiver_through: at(7, 1),
        pay_at: at(7, 6),
        redemption_per_unit: q(100),
        trigger_evidence: "resolved trigger".into(),
        trigger_satisfied_at: at(6, 29),
    });
    let s = initialize_short_swing_v16(&c).unwrap();
    advance(
        &c,
        &s,
        at(7, 1),
        "trader",
        ShortSwingActionV16::Convert {
            account: acct("trader"),
            series: sec("bond"),
            units: 1,
            delivery_id: "allowed".into(),
        },
    );
}
#[test]
fn exact_game_certificate_contains_all_actors_and_rejects_extra_policy() {
    let c = fixture();
    let s = initialize_short_swing_v16(&c).unwrap();
    let mut n = node(at(7, 1));
    n.stages = vec![ShortSwingStageV16 {
        actor: a("trader"),
        actions: vec![
            ("z".into(), ShortSwingActionV16::Wait),
            ("a".into(), ShortSwingActionV16::Wait),
        ],
    }];
    let result = solve_short_swing_game_v16(&c, &s, &[n.clone()]).unwrap();
    assert_eq!(result.policy.choices.values().next().unwrap(), "a");
    let cert = result.certificate.unwrap();
    assert_eq!(cert.coverage, ExactCoverageV11::Complete);
    assert_eq!(cert.epsilon_equilibrium, Some(true));
    assert_eq!(cert.actors.len(), 6);
    assert!(cert.actors.iter().all(|x| x.max_subgame_gain_fen == q(0)));
    let mut profile = result.policy;
    let mut key = profile.choices.keys().next().unwrap().clone();
    key.node = 1;
    profile.choices.insert(key, "a".into());
    assert!(verify_short_swing_deviation_v16(&c, &s, &[n.clone()], &profile).is_err());
    let mut c = c;
    c.limits.max_histories = 1;
    let v = verify_short_swing_deviation_v16(
        &c,
        &s,
        &[n],
        &ExactProfileV11 {
            choices: BTreeMap::new(),
        },
    )
    .unwrap();
    assert_eq!(v.max_unilateral_deviation_fen, None);
}
#[test]
fn malformed_supply_history_and_terminal_tail_never_certify_zero() {
    let mut c = fixture();
    c.opening.lots[0].units += 1;
    assert!(initialize_short_swing_v16(&c).is_err());
    c.opening.lots[0].units -= 1;
    pair(&mut c, 10);
    let s = initialize_short_swing_v16(&c).unwrap();
    assert!(solve_short_swing_game_v16(&c, &s, &[node(at(7, 1))]).is_err());
    c.opening.history[0]
        .same_variety_units_per_native
        .denominator = 0;
    assert!(initialize_short_swing_v16(&c).is_err());
}

#[test]
fn independent_products_ring_fence_calculation_not_common_manager_property() {
    let mut c = fixture();
    pair(&mut c, 10);
    c.opening.history[1].account = acct("market");
    c.opening.history[1].subject = who("market");
    for name in ["trader", "market"] {
        let id = ShortSwingProductIdV16(name.into());
        c.products.push(ShortSwingProductV16 {
            id: id.clone(),
            kind: ShortSwingProductKindV16::PublicSecuritiesFund,
            valid_from: at(4, 7),
            valid_through: at(12, 31),
            manager: a("manager"),
            controller: a(name),
            separate_lawful_account: true,
            independently_operated: true,
            unified_decision: false,
            common_actual_control: false,
            conflicts_or_violations: false,
            qualification_source: "qualified independent public fund".into(),
        });
        c.accounts
            .iter_mut()
            .find(|x| x.id == acct(name))
            .unwrap()
            .product = Some(id);
        c.attribution
            .iter_mut()
            .find(|x| x.account == acct(name))
            .unwrap()
            .product_ring_fence = true;
    }
    let s = initialize_short_swing_v16(&c).unwrap();
    assert!(assess_short_swing_v16(&c, &s).unwrap().pairs.is_empty());
    for p in &mut c.products {
        p.unified_decision = true;
    }
    assert!(initialize_short_swing_v16(&c).is_err());
    for row in c
        .attribution
        .iter_mut()
        .filter(|x| x.account == acct("trader") || x.account == acct("market"))
    {
        row.product_ring_fence = false;
        row.subject = who("trader");
    }
    c.opening.history[1].subject = who("trader");
    let s = initialize_short_swing_v16(&c).unwrap();
    assert_eq!(assess_short_swing_v16(&c, &s).unwrap().pairs.len(), 1);
    assert_eq!(
        s.snapshot().cash[&(acct("market"), ShortSwingCurrencyV16::CnyFen)],
        q(1000)
    );
}
#[test]
fn foreign_channels_aggregate_and_family_mapping_is_not_transitive() {
    let mut c = fixture();
    pair(&mut c, 10);
    c.opening.history[1].account = acct("market");
    for row in c
        .attribution
        .iter_mut()
        .filter(|x| x.account == acct("trader") || x.account == acct("market"))
    {
        row.foreign_investor_id = Some("same-foreign-investor".into());
    }
    for t in &mut c.opening.history {
        t.subject = who("market");
    }
    assert_eq!(
        assess_short_swing_v16(&c, &initialize_short_swing_v16(&c).unwrap())
            .unwrap()
            .pairs
            .len(),
        1
    );
    for row in &mut c.attribution {
        row.foreign_investor_id = None;
        if row.account == acct("market") {
            row.subject = who("trader");
        }
        if row.account == acct("shareholder") {
            row.subject = who("market");
        }
    }
    for t in &mut c.opening.history {
        t.subject = who("trader");
    }
    c.identities
        .iter_mut()
        .find(|x| x.subject == who("market"))
        .unwrap()
        .insider = true;
    let mut unrelated = trade("unrelated", ShortSwingSideV16::Buy, at(5, 1), 1);
    unrelated.account = acct("shareholder");
    unrelated.subject = who("market");
    c.opening.history.push(unrelated);
    let p = assess_short_swing_v16(&c, &initialize_short_swing_v16(&c).unwrap()).unwrap();
    assert_eq!(p.pairs.len(), 1);
    assert_eq!(p.unmatched[&ShortSwingTradeIdV16("unrelated".into())], q(1));
}
fn reset(c: &W16K3aConfigV16, record: InstitutionalInstant) -> ShortSwingResetV16 {
    let decision = at(7, 3);
    let mut d = decision.date;
    let mut observations = vec![];
    while observations.len() < 20 {
        d = d.add_days(-1);
        if c.calendar.is_business_day(d).unwrap() {
            observations.push(ShortSwingObservationV16 {
                date: d,
                turnover_fen: q(30),
                volume_shares: 1,
            });
        }
    }
    observations.reverse();
    ShortSwingResetV16 {
        id: ShortSwingMeetingIdV16("meeting".into()),
        series: sec("bond"),
        record_at: record.clone(),
        recusal_at: record,
        instructions_through: decision.clone(),
        decision_at: decision.clone(),
        effective_at: decision,
        proposed_strike: q(40),
        preceding_sessions: observations,
        contractual_floor: q(20),
        authority_source: "public CB reset mandate".into(),
        voting_mandates: BTreeMap::new(),
    }
}
#[test]
fn pending_eb_titles_switch_voter_once_at_entitlement() {
    for vested in [false, true] {
        let mut c = fixture();
        bond(&mut c, ShortSwingVarietyV16::ExchangeableBond);
        c.securities[1].id = sec("eb");
        c.opening.lots[3].id = "eb-title".into();
        c.opening.lots[3].security = sec("eb");
        bond(&mut c, ShortSwingVarietyV16::ConvertibleBond);
        let mut record = at(7, if vested { 2 } else { 1 });
        record.phase = 2;
        c.resets.push(reset(&c, record.clone()));
        let s = initialize_short_swing_v16(&c).unwrap();
        let s = advance(
            &c,
            &s,
            at(7, 1),
            "trader",
            ShortSwingActionV16::Convert {
                account: acct("trader"),
                series: sec("eb"),
                units: 1,
                delivery_id: "exchange".into(),
            },
        );
        let s = advance(&c, &s, record, "trader", ShortSwingActionV16::Wait);
        let votes = &s.snapshot().votes;
        assert_eq!(votes.values().sum::<u64>(), 100);
        let meeting = ShortSwingMeetingIdV16("meeting".into());
        assert_eq!(
            votes[&(meeting.clone(), a("trader"))],
            if vested { 52 } else { 50 }
        );
        assert_eq!(votes[&(meeting, a("market"))], if vested { 47 } else { 49 });
    }
}
#[test]
fn pending_cb_issuance_changes_five_percent_threshold_at_entitlement() {
    for vested in [false, true] {
        let mut c = fixture();
        bond(&mut c, ShortSwingVarietyV16::ConvertibleBond);
        c.opening.lots[1].units = 46;
        c.opening.lots[2].units = 4;
        let mut register = at(7, if vested { 2 } else { 1 });
        register.phase = 2;
        c.offers.push(ShortSwingOfferV16 {
            offer_id: "buy".into(),
            decision_actor: a("shareholder"),
            account: acct("shareholder"),
            counterparty: acct("market"),
            security: sec("stock"),
            side: ShortSwingSideV16::Buy,
            units: 1,
            consideration_minor: q(10),
            at: register.clone(),
            register_at: register.clone(),
            sale_from: register.date,
            binding_counterparty_authority: "binding offer".into(),
            same_variety_units_per_native: q(1),
            frozen_share_equivalents_per_native: q(1),
            comparison_fen_per_minor: q(1),
            price_includes_accrual: false,
        });
        let s = initialize_short_swing_v16(&c).unwrap();
        let s = advance(
            &c,
            &s,
            at(7, 1),
            "trader",
            ShortSwingActionV16::Convert {
                account: acct("trader"),
                series: sec("bond"),
                units: 1,
                delivery_id: "conversion".into(),
            },
        );
        let s = advance(
            &c,
            &s,
            register,
            "shareholder",
            ShortSwingActionV16::Trade {
                offer_id: "buy".into(),
            },
        );
        let buyer = s
            .snapshot()
            .trades
            .iter()
            .find(|t| t.account == acct("shareholder"))
            .unwrap();
        // Five registered shares out of 100 or 102, well before delivery registration.
        assert_eq!(buyer.covered_at_registration, !vested);
    }
}
#[test]
fn next_session_entitlement_precedes_registry_and_record_never_duplicates_title() {
    let mut c = fixture();
    bond(&mut c, ShortSwingVarietyV16::ConvertibleBond);
    c.resets.push(reset(&c, at(7, 2)));
    let s = initialize_short_swing_v16(&c).unwrap();
    let s = advance(
        &c,
        &s,
        at(7, 1),
        "trader",
        ShortSwingActionV16::Convert {
            account: acct("trader"),
            series: sec("bond"),
            units: 1,
            delivery_id: "conversion".into(),
        },
    );
    let clocks = s.conversion_entitlement("conversion").unwrap();
    assert_eq!(clocks.0, at(7, 1));
    assert_eq!(clocks.1.date, date(2026, 7, 2));
    assert!(clocks.1 < s.snapshot().pending[0].register_at);
    let s = advance(&c, &s, at(7, 2), "trader", ShortSwingActionV16::Wait);
    assert_eq!(
        s.snapshot().votes[&(ShortSwingMeetingIdV16("meeting".into()), a("trader"))],
        52
    );
    assert_eq!(s.snapshot().pending.len(), 1);
    assert_eq!(
        s.snapshot()
            .lots
            .iter()
            .filter(|l| l.security == sec("stock"))
            .map(|l| l.units)
            .sum::<u64>(),
        100
    );
    let mut c2 = c.clone();
    c2.resets[0].record_at = at(7, 1);
    c2.resets[0].recusal_at = at(7, 1);
    let s = initialize_short_swing_v16(&c2).unwrap();
    let s = advance(
        &c2,
        &s,
        at(7, 1),
        "trader",
        ShortSwingActionV16::Convert {
            account: acct("trader"),
            series: sec("bond"),
            units: 1,
            delivery_id: "conversion".into(),
        },
    );
    assert_eq!(
        s.snapshot().votes[&(ShortSwingMeetingIdV16("meeting".into()), a("trader"))],
        50
    );
}
#[test]
fn reset_votes_are_final_dated_and_absence_differs_from_no() {
    let mut c = fixture();
    bond(&mut c, ShortSwingVarietyV16::ConvertibleBond);
    c.opening.lots[1].units = 25;
    c.opening.lots[2].units = 25;
    c.resets.push(reset(&c, at(7, 1)));
    let s = initialize_short_swing_v16(&c).unwrap();
    let meeting = ShortSwingMeetingIdV16("meeting".into());
    let s = advance(
        &c,
        &s,
        at(7, 1),
        "board",
        ShortSwingActionV16::ProposeReset {
            meeting: meeting.clone(),
        },
    );
    for no in [true, false] {
        let mut n = node(at(7, 3));
        n.stages.push(ShortSwingStageV16 {
            actor: a("market"),
            actions: vec![(
                "yes".into(),
                ShortSwingActionV16::VoteReset {
                    meeting: meeting.clone(),
                    attends: true,
                    yes: true,
                },
            )],
        });
        let mut choices = vec![ShortSwingChoiceV16 {
            stage: 0,
            action_id: "yes".into(),
        }];
        if no {
            n.stages.push(ShortSwingStageV16 {
                actor: a("shareholder"),
                actions: vec![(
                    "no".into(),
                    ShortSwingActionV16::VoteReset {
                        meeting: meeting.clone(),
                        attends: true,
                        yes: false,
                    },
                )],
            });
            choices.push(ShortSwingChoiceV16 {
                stage: 1,
                action_id: "no".into(),
            });
        }
        let t = advance_short_swing_v16(&c, &s, &n, &choices).unwrap();
        assert_eq!(
            t.state.snapshot().strikes[&sec("bond")],
            q(if no { 50 } else { 40 })
        );
    }
}
#[test]
fn delegated_board_utility_uses_actual_issuer_economics_and_exact_certificate() {
    let mut c = fixture();
    // The issuer invests in another issuer's stock, not its own treasury shares.
    c.securities[0].art44_issuer = a("other-issuer");
    c.securities[0].obligor = a("other-issuer");
    c.issuers.push(ShortSwingIssuerV16 {
        issuer: a("other-issuer"),
        board: a("other-board"),
        cash_account: acct("fee"),
        opening_issued_shares: 100,
    });
    for row in &mut c.attribution {
        row.issuer = a("other-issuer");
    }
    for row in &mut c.identities {
        row.issuer = a("other-issuer");
    }
    let other = c.accounts.iter_mut().find(|x| x.id == acct("fee")).unwrap();
    other.beneficial_owner = a("other-issuer");
    other.registered_holder = a("other-issuer");
    other.decision_actor = a("other-board");
    c.accounts
        .iter_mut()
        .find(|x| x.id == acct("issuer"))
        .unwrap()
        .decision_actor = a("board");
    for (id, cost) in [("cheap", 1), ("dear", 2)] {
        c.offers.push(ShortSwingOfferV16 {
            offer_id: id.into(),
            decision_actor: a("board"),
            account: acct("issuer"),
            counterparty: acct("market"),
            security: sec("stock"),
            side: ShortSwingSideV16::Buy,
            units: 1,
            consideration_minor: q(cost),
            at: at(7, 1),
            register_at: at(7, 1),
            sale_from: date(2026, 7, 2),
            binding_counterparty_authority: "binding offer".into(),
            same_variety_units_per_native: q(1),
            frozen_share_equivalents_per_native: q(1),
            comparison_fen_per_minor: q(1),
            price_includes_accrual: false,
        });
    }
    c.utilities.push(ShortSwingUtilityV16 {
        actor: a("board"),
        economic_owner_weights: BTreeMap::from([(a("issuer"), q(1))]),
        explicit_constant_fen: ExactValueV11::from_fen(0).unwrap(),
    });
    let s = initialize_short_swing_v16(&c).unwrap();
    let mut root = node(at(7, 1));
    root.stages = vec![ShortSwingStageV16 {
        actor: a("board"),
        actions: ["cheap", "dear"]
            .into_iter()
            .map(|id| {
                (
                    id.into(),
                    ShortSwingActionV16::Trade {
                        offer_id: id.into(),
                    },
                )
            })
            .collect(),
    }];
    root.successors = vec![ExactEdgeV11 {
        child: 1,
        probability: q(1),
        discount: q(1),
    }];
    let mut end = node(InstitutionalInstant {
        date: date(2027, 1, 2),
        phase: 1,
        sequence: 0,
    });
    end.index = 1;
    let result = solve_short_swing_game_v16(&c, &s, &[root, end]).unwrap();
    assert_eq!(result.policy.choices.values().next().unwrap(), "cheap");
    assert_eq!(
        result.values_fen[&a("board")],
        ExactValueV11::from_fen(1009).unwrap()
    );
    assert_eq!(result.certificate.unwrap().epsilon_equilibrium, Some(true));
}
