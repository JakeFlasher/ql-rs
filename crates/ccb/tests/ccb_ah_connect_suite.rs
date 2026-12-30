use ccb::*;
use std::collections::{BTreeMap, BTreeSet};

fn actor(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}
fn day(month: u8, day: u8) -> Date {
    Date::from_ymd(2024, month, day).unwrap()
}
fn instant(date: Date) -> InstitutionalInstant {
    InstitutionalInstant {
        date,
        phase: 0,
        sequence: 0,
    }
}
fn cash(minor_units: u128) -> AhConnectCashV14 {
    AhConnectCashV14 {
        minor_units,
        residual_minor_units: ExactValueV11::from_fen(0).unwrap(),
    }
}
fn limits() -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: ExactRatio::integer(0),
        max_histories: 10_000,
        max_action_evaluations: 10_000,
        max_depth: 32,
    }
}
fn sessions(days: &[(Date, BTreeSet<AhConnectClockV14>)]) -> Vec<AhConnectSessionV14> {
    days.iter()
        .enumerate()
        .map(|(i, (date, open))| AhConnectSessionV14 {
            at: instant(*date),
            open: open.clone(),
            published_source_id: format!("session-{i}"),
        })
        .collect()
}
fn base_config(
    regime: AhConnectCalendarRegimeV14,
    session_rows: Vec<AhConnectSessionV14>,
    opening: AhConnectStateV14,
) -> AhConnectConfigV14 {
    let roles = BTreeMap::from([
        (AhConnectRoleV14::IssuerBoard, actor("issuer")),
        (AhConnectRoleV14::MainlandBlockHolder, actor("mainland")),
        (AhConnectRoleV14::CrossBorderArbHolder, actor("arb")),
        (AhConnectRoleV14::Lender, actor("lender")),
    ]);
    let all_routes = BTreeSet::from([
        AhConnectRouteV14::MainlandLocal,
        AhConnectRouteV14::HongKongLocal,
        AhConnectRouteV14::Northbound,
        AhConnectRouteV14::Southbound,
    ]);
    let allowed_routes = roles
        .values()
        .cloned()
        .map(|a| (a, all_routes.clone()))
        .collect();
    AhConnectConfigV14 {
        calendar_regime: regime,
        mainland_venue: Venue::Sse,
        sessions: session_rows,
        roles,
        allowed_routes,
        series: vec![],
        dividends: vec![],
        rights: vec![],
        antidilution: vec![],
        fx: vec![],
        windows: vec![],
        meetings: vec![],
        calls: vec![],
        loan_offers: vec![],
        opening,
        limits: limits(),
        max_actions_per_stage: 8,
    }
}
fn state_with_cash(cny: u128, hkd: u128) -> AhConnectStateV14 {
    let mut cash_accounts = BTreeMap::new();
    for id in ["issuer", "mainland", "arb", "lender"] {
        cash_accounts.insert((actor(id), AhConnectCurrencyV14::CnyFen), cash(cny));
        cash_accounts.insert((actor(id), AhConnectCurrencyV14::HkdCent), cash(hkd));
    }
    AhConnectStateV14 {
        last_at: None,
        cash: cash_accounts,
        stock: vec![],
        units: BTreeMap::new(),
        retired_units: BTreeMap::new(),
        strikes: BTreeMap::new(),
        deliveries: vec![],
        fruits: vec![],
        loans: vec![],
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
    }
}
fn node(session: &AhConnectSessionV14) -> AhConnectNodeV14 {
    AhConnectNodeV14 {
        session: session.clone(),
        event_ids: vec![],
        observed_closes: BTreeMap::new(),
        quotes: vec![],
        stages: vec![],
        successors: vec![],
        terminal_marks_cny_fen: BTreeMap::from([
            (AhConnectLineV14::MainlandA, ExactRatio::integer(1)),
            (AhConnectLineV14::HongKongH, ExactRatio::integer(2)),
        ]),
        terminal_hkd_cent_in_cny_fen: ExactRatio::integer(2),
    }
}

#[test]
fn settlement_counts_distinct_calendar_dates() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = Date::from_ymd(2025, 1, 3).unwrap();
    let d2 = Date::from_ymd(2025, 1, 6).unwrap();
    let at = |date: Date| InstitutionalInstant {
        date,
        phase: 0,
        sequence: 0,
    };
    let sessions = vec![
        AhConnectSessionV14 {
            at: at(d0),
            open: BTreeSet::from([AhConnectClockV14::HkdSettlement]),
            published_source_id: "s0".into(),
        },
        AhConnectSessionV14 {
            at: at(d1),
            open: BTreeSet::new(),
            published_source_id: "s1".into(),
        },
        AhConnectSessionV14 {
            at: at(d2),
            open: BTreeSet::from([AhConnectClockV14::HkdSettlement]),
            published_source_id: "s2".into(),
        },
    ];
    assert_eq!(
        ah_connect_settlement_instant_v14(&sessions, &at(d0), AhConnectClockV14::HkdSettlement, 1)
            .unwrap(),
        at(d2)
    );
}

#[test]
fn anti_dilution_and_cash_keep_exact_residual() {
    let terms = AhConnectAntidilutionV14 {
        event_id: "e".into(),
        series_id: "s".into(),
        effective_at: InstitutionalInstant {
            date: Date::from_ymd(2025, 1, 1).unwrap(),
            phase: 0,
            sequence: 0,
        },
        cash_per_old_share: ExactRatio::integer(20),
        bonus_per_old_share: ExactRatio::new(1, 10).unwrap(),
        subscription_per_new_share: ExactRatio::integer(500),
        new_shares_per_old_share: ExactRatio::new(1, 5).unwrap(),
        tick: ExactRatio::integer(1),
        minimum_strike: ExactRatio::integer(1),
        source_id: "src".into(),
    };
    assert_eq!(
        ah_connect_antidilution_price_v14(&ExactRatio::integer(1000), &terms).unwrap(),
        ExactRatio::integer(831)
    );
    let (whole, residual) = ah_connect_split_cash_v14(&ExactRatio::new(364, 5).unwrap()).unwrap();
    assert_eq!(whole, 72);
    assert_eq!(residual, ExactRatio::new(4, 5).unwrap());
}

#[test]
fn legacy_and_enhanced_connect_calendars_use_distinct_money_clocks() {
    let trading = BTreeSet::from([AhConnectClockV14::NorthboundTrading]);
    let money = BTreeSet::from([AhConnectClockV14::CnySettlement]);
    let d0 = day(7, 1);
    let d1 = day(7, 2);
    let rows = sessions(&[(d0, trading.clone()), (d1, money.clone())]);
    let mut opening = state_with_cash(100, 0);
    opening.stock.push(AhConnectLotV14 {
        lot_id: "a".into(),
        line: AhConnectLineV14::MainlandA,
        route: AhConnectRouteV14::Northbound,
        registered_holder: actor("mainland"),
        beneficial_owner: actor("mainland"),
        shares: 5,
        registered_at: instant(d0),
        sale_from: instant(d0),
        return_from: instant(d0),
        encumbrance_id: None,
    });
    let quote = AhConnectQuoteV14 {
        quote_id: "q".into(),
        route: AhConnectRouteV14::Northbound,
        line: AhConnectLineV14::MainlandA,
        counterparty: actor("mainland"),
        ask: false,
        currency: AhConnectCurrencyV14::CnyFen,
        price_minor_per_share: ExactRatio::integer(1),
        capacity_shares: 1,
        from: instant(d0),
        through: instant(d0),
        stock_value_at: instant(d1),
        cash_value_at: instant(d1),
        fx_fixing_id: None,
    };
    let mut n = node(&rows[0]);
    n.quotes = vec![quote.clone()];
    let mut legacy = base_config(
        AhConnectCalendarRegimeV14::LegacyBefore20230424,
        rows.clone(),
        opening.clone(),
    );
    legacy.opening = opening.clone();
    assert!(
        advance_ah_connect_governance_v14(
            &legacy,
            &initialize_ah_connect_governance_v14(&legacy).unwrap(),
            &n,
            &[(
                actor("mainland"),
                AhConnectActionV14::Trade {
                    quote_id: "q".into(),
                    shares: 1
                }
            )],
        )
        .is_err()
    );
    let enhanced = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows,
        opening,
    );
    let s = initialize_ah_connect_governance_v14(&enhanced).unwrap();
    assert!(
        advance_ah_connect_governance_v14(
            &enhanced,
            &s,
            &n,
            &[(
                actor("mainland"),
                AhConnectActionV14::Trade {
                    quote_id: "q".into(),
                    shares: 1
                }
            )],
        )
        .is_ok()
    );
}

#[test]
fn non_fungible_a_and_h_lines_are_not_interchangeable() {
    let d = day(7, 1);
    let rows = sessions(&[(
        d,
        BTreeSet::from([
            AhConnectClockV14::HongKongTrading,
            AhConnectClockV14::HkdSettlement,
        ]),
    )]);
    let mut opening = state_with_cash(0, 100);
    opening.stock.push(AhConnectLotV14 {
        lot_id: "h".into(),
        line: AhConnectLineV14::HongKongH,
        route: AhConnectRouteV14::HongKongLocal,
        registered_holder: actor("mainland"),
        beneficial_owner: actor("mainland"),
        shares: 2,
        registered_at: instant(d),
        sale_from: instant(d),
        return_from: instant(d),
        encumbrance_id: None,
    });
    let mut c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows.clone(),
        opening,
    );
    c.opening.stock[0].line = AhConnectLineV14::HongKongH;
    let mut n = node(&rows[0]);
    n.quotes.push(AhConnectQuoteV14 {
        quote_id: "wrong-line".into(),
        route: AhConnectRouteV14::HongKongLocal,
        line: AhConnectLineV14::MainlandA,
        counterparty: actor("mainland"),
        ask: false,
        currency: AhConnectCurrencyV14::HkdCent,
        price_minor_per_share: ExactRatio::integer(1),
        capacity_shares: 1,
        from: instant(d),
        through: instant(d),
        stock_value_at: instant(d),
        cash_value_at: instant(d),
        fx_fixing_id: None,
    });
    let s = initialize_ah_connect_governance_v14(&c).unwrap();
    assert!(
        advance_ah_connect_governance_v14(
            &c,
            &s,
            &n,
            &[(
                actor("mainland"),
                AhConnectActionV14::Trade {
                    quote_id: "wrong-line".into(),
                    shares: 1
                }
            )],
        )
        .is_err()
    );
}

#[test]
fn record_ex_date_dividend_and_antidilution_update_exact_state() {
    let d0 = day(7, 1);
    let d1 = day(7, 2);
    let clocks = BTreeSet::from([AhConnectClockV14::MainlandRegistry]);
    let rows = sessions(&[(d0, clocks.clone()), (d1, clocks)]);
    let mut opening = state_with_cash(1_000, 0);
    opening.stock.push(AhConnectLotV14 {
        lot_id: "a".into(),
        line: AhConnectLineV14::MainlandA,
        route: AhConnectRouteV14::MainlandLocal,
        registered_holder: actor("mainland"),
        beneficial_owner: actor("mainland"),
        shares: 3,
        registered_at: instant(d0),
        sale_from: instant(d0),
        return_from: instant(d0),
        encumbrance_id: None,
    });
    let mut c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows.clone(),
        opening,
    );
    c.series.push(AhConnectSeriesV14 {
        series_id: "s".into(),
        issuer_cash_actor: actor("issuer"),
        issue_end: day(1, 1),
        maturity: day(8, 1),
        revision_rule: AhConnectRevisionRuleV14::PublicDownward,
        line: AhConnectLineV14::MainlandA,
        principal_currency: AhConnectCurrencyV14::CnyFen,
        principal_per_unit: ExactRatio::integer(100),
        initial_strike_per_share: ExactRatio::integer(100),
        conversion_from: instant(d0),
        conversion_through: instant(d1),
        notice_clock: AhConnectClockV14::MainlandRegistry,
        registration_clock: AhConnectClockV14::MainlandRegistry,
        registration_lag: 0,
        eligible_native_holders: BTreeSet::from([actor("mainland")]),
        opening_units: BTreeMap::new(),
        permitted_delivery_routes: BTreeSet::from([AhConnectRouteV14::MainlandLocal]),
        prospectus_source_id: "prospectus".into(),
    });
    c.antidilution.push(AhConnectAntidilutionV14 {
        event_id: "ad".into(),
        series_id: "s".into(),
        effective_at: instant(d1),
        cash_per_old_share: ExactRatio::integer(0),
        bonus_per_old_share: ExactRatio::integer(0),
        subscription_per_new_share: ExactRatio::integer(100),
        new_shares_per_old_share: ExactRatio::integer(0),
        tick: ExactRatio::integer(1),
        minimum_strike: ExactRatio::integer(1),
        source_id: "ad-src".into(),
    });
    c.dividends.push(AhConnectDividendV14 {
        event_id: "div".into(),
        line: AhConnectLineV14::MainlandA,
        record_at: instant(d0),
        ex_at: instant(d0),
        issuer_pay_at: instant(d1),
        nominee_credit_at: instant(d1),
        investor_available_at: instant(d1),
        currency: AhConnectCurrencyV14::CnyFen,
        gross_per_share: ExactRatio::integer(2),
        withholding_by_owner: BTreeMap::new(),
        issuer_payer: actor("issuer"),
        tax_recipient: actor("issuer"),
        fx_fixing_id: None,
        source_id: "div-src".into(),
    });
    let s0 = initialize_ah_connect_governance_v14(&c).unwrap();
    let n0 = node(&rows[0]);
    let t0 = advance_ah_connect_governance_v14(&c, &s0, &n0, &[]).unwrap();
    assert_eq!(t0.state.fruits.len(), 1);
    let n1 = node(&rows[1]);
    let t1 = advance_ah_connect_governance_v14(&c, &t0.state, &n1, &[]).unwrap();
    assert_eq!(t1.state.strikes["s"], ExactRatio::integer(100));
    assert_eq!(t1.claim_residual, ExactValueV11::from_fen(0).unwrap());
}

fn lending_case() -> AhConnectConfigV14 {
    let d0 = day(7, 1);
    let d1 = day(7, 2);
    let d2 = day(7, 3);
    let open = BTreeSet::from([
        AhConnectClockV14::NorthboundTrading,
        AhConnectClockV14::NorthboundInstruction,
        AhConnectClockV14::CnySettlement,
    ]);
    let rows = sessions(&[(d0, open.clone()), (d1, open.clone()), (d2, open)]);
    let mut opening = state_with_cash(100, 0);
    opening.stock.push(AhConnectLotV14 {
        lot_id: "lender-open".into(),
        line: AhConnectLineV14::MainlandA,
        route: AhConnectRouteV14::Northbound,
        registered_holder: actor("lender"),
        beneficial_owner: actor("lender"),
        shares: 2,
        registered_at: instant(d0),
        sale_from: instant(d0),
        return_from: instant(d0),
        encumbrance_id: None,
    });
    let mut c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows,
        opening,
    );
    c.dividends.push(AhConnectDividendV14 {
        event_id: "div-loan".into(),
        line: AhConnectLineV14::MainlandA,
        record_at: instant(d0),
        ex_at: instant(d0),
        issuer_pay_at: instant(d1),
        nominee_credit_at: instant(d1),
        investor_available_at: instant(d2),
        currency: AhConnectCurrencyV14::CnyFen,
        gross_per_share: ExactRatio::integer(1),
        withholding_by_owner: BTreeMap::new(),
        issuer_payer: actor("issuer"),
        tax_recipient: actor("issuer"),
        fx_fixing_id: None,
        source_id: "div-loan-src".into(),
    });
    c.loan_offers.push(AhConnectLoanV14 {
        loan_id: "loan".into(),
        lender: actor("lender"),
        borrower: actor("arb"),
        line: AhConnectLineV14::MainlandA,
        route: AhConnectRouteV14::Northbound,
        purpose: AhConnectLoanPurposeV14::CoveredShort,
        shares: 2,
        returned_shares: 0,
        start_at: instant(d0),
        recall_notice_at: instant(d0),
        recall_due_at: instant(d0),
        contractual_due_at: instant(d0),
        earliest_return_at: instant(d0),
        extension_due_at: Some(instant(d2)),
        extension_fee_fen: 1,
        restricted_proceeds_fen: 10,
        margin_fen: 0,
        buyin_charge_fen: 1,
        manufactured_dividend_per_event: BTreeMap::from([(
            "div-loan".into(),
            ExactRatio::integer(1),
        )]),
        eligibility_source_id: "loan-source".into(),
        recalled: false,
        extension_requested: false,
        extension_accepted: false,
    });
    c
}

fn borrowed(c: &AhConnectConfigV14) -> AhConnectStateV14 {
    let s = initialize_ah_connect_governance_v14(c).unwrap();
    let id = &c.loan_offers[0].loan_id;
    advance_ah_connect_governance_v14(
        c,
        &s,
        &node(&c.sessions[0]),
        &[
            (
                actor("arb"),
                AhConnectActionV14::RequestLoan {
                    loan_id: id.clone(),
                },
            ),
            (
                actor("lender"),
                AhConnectActionV14::AcceptLoan {
                    loan_id: id.clone(),
                    accept: true,
                },
            ),
        ],
    )
    .unwrap()
    .state
}

fn loan_quote(trade: u8, value: u8, ask: bool) -> AhConnectQuoteV14 {
    AhConnectQuoteV14 {
        quote_id: "book:1".into(),
        route: AhConnectRouteV14::Northbound,
        line: AhConnectLineV14::MainlandA,
        counterparty: actor("lender"),
        ask,
        currency: AhConnectCurrencyV14::CnyFen,
        price_minor_per_share: ExactRatio::integer(3),
        capacity_shares: 4,
        from: instant(day(7, trade)),
        through: instant(day(7, trade)),
        stock_value_at: instant(day(7, value)),
        cash_value_at: instant(day(7, value)),
        fx_fixing_id: None,
    }
}

#[test]
fn pending_buyins_reserve_loan_quantity_and_bind_the_full_identifier() {
    for id in ["借:loan:01", "loan"] {
        let mut c = lending_case();
        c.opening.stock[0].shares = 6;
        c.loan_offers[0].loan_id = id.into();
        let s = borrowed(&c);
        let mut n = node(&c.sessions[1]);
        n.quotes.push(loan_quote(2, 3, true));
        let buyin = AhConnectActionV14::BuyToReturn {
            loan_id: id.into(),
            quote_id: "book:1".into(),
            shares: 2,
        };
        let act =
            |s, action| advance_ah_connect_governance_v14(&c, s, &n, &[(actor("arb"), action)]);
        let t = act(&s, buyin.clone()).unwrap();
        assert_eq!(t.state.loans[0].returned_shares, 0);
        assert_eq!(t.state.loans[0].restricted_proceeds_fen, 4);
        let done =
            advance_ah_connect_governance_v14(&c, &t.state, &node(&c.sessions[2]), &[]).unwrap();
        assert_eq!(done.state.loans[0].returned_shares, 2);
        assert_eq!(done.state.loans[0].restricted_proceeds_fen, 0);
        assert!(act(&t.state, buyin).is_err());
        assert!(
            act(
                &t.state,
                AhConnectActionV14::ReturnLoan {
                    loan_id: id.into(),
                    shares: 1
                }
            )
            .is_err()
        );
    }
}

#[test]
fn covered_short_can_sell_before_earliest_return() {
    let mut c = lending_case();
    c.loan_offers[0].earliest_return_at = instant(day(7, 2));
    c.loan_offers[0].contractual_due_at = instant(day(7, 3));
    let s = borrowed(&c);
    let mut n = node(&c.sessions[0]);
    n.quotes.push(loan_quote(1, 2, false));
    let act = |action| advance_ah_connect_governance_v14(&c, &s, &n, &[(actor("arb"), action)]);
    assert!(
        act(AhConnectActionV14::ReturnLoan {
            loan_id: "loan".into(),
            shares: 1
        })
        .is_err()
    );
    let sale = act(AhConnectActionV14::Trade {
        quote_id: "book:1".into(),
        shares: 1,
    })
    .unwrap();
    assert_eq!(sale.state.pending_stock.len(), 1);
    assert_eq!(sale.state.loans[0].returned_shares, 0);
}

#[test]
fn direct_actions_use_the_same_released_session_as_the_game() {
    let c = lending_case();
    let s = initialize_ah_connect_governance_v14(&c).unwrap();
    let mut n = node(&c.sessions[0]);
    n.session.open.insert(AhConnectClockV14::SouthboundTrading);
    assert!(advance_ah_connect_governance_v14(&c, &s, &n, &[]).is_err());
    assert!(solve_ah_connect_governance_game_v14(&c, &s, &[n]).is_err());
}

#[test]
fn northbound_loan_purpose_limits_term_and_expired_offers() {
    let mut c = lending_case();
    let s = initialize_ah_connect_governance_v14(&c).unwrap();
    let expired = advance_ah_connect_governance_v14(
        &c,
        &s,
        &node(&c.sessions[1]),
        &[
            (
                actor("arb"),
                AhConnectActionV14::RequestLoan {
                    loan_id: "loan".into(),
                },
            ),
            (
                actor("lender"),
                AhConnectActionV14::AcceptLoan {
                    loan_id: "loan".into(),
                    accept: true,
                },
            ),
        ],
    );
    assert!(expired.is_err());
    c.loan_offers[0].purpose = AhConnectLoanPurposeV14::PreTradeCheck;
    assert!(initialize_ah_connect_governance_v14(&c).is_err());
    c.loan_offers[0].extension_due_at = None;
    c.loan_offers[0].contractual_due_at = instant(day(7, 3));
    assert!(initialize_ah_connect_governance_v14(&c).is_err());
    c.loan_offers[0].contractual_due_at = instant(day(7, 1));
    initialize_ah_connect_governance_v14(&c).unwrap();
    c.loan_offers[0].purpose = AhConnectLoanPurposeV14::CoveredShort;
    c.loan_offers[0].contractual_due_at = instant(day(7, 31));
    initialize_ah_connect_governance_v14(&c).unwrap();
    c.loan_offers[0].contractual_due_at = instant(day(8, 1));
    assert!(initialize_ah_connect_governance_v14(&c).is_err());
    c.loan_offers[0].route = AhConnectRouteV14::MainlandLocal;
    initialize_ah_connect_governance_v14(&c).unwrap();
}

#[test]
fn northbound_loan_month_end_and_one_day_term_apply_to_both_venues() {
    let mut c = lending_case();
    for venue in [Venue::Sse, Venue::Szse] {
        c.mainland_venue = venue;
        let loan = &mut c.loan_offers[0];
        loan.start_at = instant(day(1, 31));
        loan.earliest_return_at = loan.start_at.clone();
        loan.recall_notice_at = loan.start_at.clone();
        loan.recall_due_at = loan.start_at.clone();
        loan.contractual_due_at = instant(day(2, 29));
        loan.purpose = AhConnectLoanPurposeV14::CoveredShort;
        loan.extension_due_at = None;
        initialize_ah_connect_governance_v14(&c).unwrap();
        c.loan_offers[0].extension_due_at = Some(instant(day(3, 1)));
        assert!(initialize_ah_connect_governance_v14(&c).is_err());
        let loan = &mut c.loan_offers[0];
        loan.purpose = AhConnectLoanPurposeV14::PreTradeCheck;
        loan.extension_due_at = None;
        loan.contractual_due_at = instant(day(2, 1));
        initialize_ah_connect_governance_v14(&c).unwrap();
        c.loan_offers[0].contractual_due_at = instant(day(2, 2));
        assert!(initialize_ah_connect_governance_v14(&c).is_err());
    }
}

#[test]
fn securities_lending_recall_and_buyin_remain_line_bound() {
    let c = lending_case();
    let rows = &c.sessions;
    let [d0, d1, d2] = [day(7, 1), day(7, 2), day(7, 3)];
    let s = initialize_ah_connect_governance_v14(&c).unwrap();
    let n0 = node(&rows[0]);
    let n1 = node(&rows[1]);
    let n2 = node(&rows[2]);
    let assert_conserved = |t: &AhConnectTransitionV14| {
        assert_eq!(
            t.currency_residual[&AhConnectCurrencyV14::CnyFen],
            ExactValueV11::from_fen(0).unwrap()
        );
        assert_eq!(
            t.currency_residual[&AhConnectCurrencyV14::HkdCent],
            ExactValueV11::from_fen(0).unwrap()
        );
        assert_eq!(t.share_residual[&AhConnectLineV14::MainlandA], 0);
        assert_eq!(t.share_residual[&AhConnectLineV14::HongKongH], 0);
    };

    let t = advance_ah_connect_governance_v14(
        &c,
        &s,
        &n0,
        &[(
            actor("arb"),
            AhConnectActionV14::RequestLoan {
                loan_id: "loan".into(),
            },
        )],
    )
    .unwrap();
    assert_conserved(&t);
    let t = advance_ah_connect_governance_v14(
        &c,
        &t.state,
        &n0,
        &[(
            actor("lender"),
            AhConnectActionV14::AcceptLoan {
                loan_id: "loan".into(),
                accept: true,
            },
        )],
    )
    .unwrap();
    assert_conserved(&t);
    assert_eq!(t.state.loans[0].restricted_proceeds_fen, 10);
    let short = AhConnectQuoteV14 {
        quote_id: "short".into(),
        route: AhConnectRouteV14::Northbound,
        line: AhConnectLineV14::MainlandA,
        counterparty: actor("lender"),
        ask: false,
        currency: AhConnectCurrencyV14::CnyFen,
        price_minor_per_share: ExactRatio::integer(2),
        capacity_shares: 1,
        from: instant(d0),
        through: instant(d0),
        stock_value_at: instant(d1),
        cash_value_at: instant(d1),
        fx_fixing_id: None,
    };
    let mut n0_short = n0.clone();
    n0_short.quotes = vec![short];
    let t = advance_ah_connect_governance_v14(
        &c,
        &t.state,
        &n0_short,
        &[(
            actor("arb"),
            AhConnectActionV14::Trade {
                quote_id: "short".into(),
                shares: 1,
            },
        )],
    )
    .unwrap();
    assert_conserved(&t);
    let t = advance_ah_connect_governance_v14(
        &c,
        &t.state,
        &n0,
        &[(
            actor("lender"),
            AhConnectActionV14::RecallLoan {
                loan_id: "loan".into(),
            },
        )],
    )
    .unwrap();
    assert_conserved(&t);
    let t = advance_ah_connect_governance_v14(
        &c,
        &t.state,
        &n0,
        &[(
            actor("arb"),
            AhConnectActionV14::RequestExtension {
                loan_id: "loan".into(),
            },
        )],
    )
    .unwrap();
    assert_conserved(&t);
    let t = advance_ah_connect_governance_v14(
        &c,
        &t.state,
        &n0,
        &[(
            actor("lender"),
            AhConnectActionV14::AcceptExtension {
                loan_id: "loan".into(),
                accept: true,
            },
        )],
    )
    .unwrap();
    assert_conserved(&t);
    assert!(t.state.loans[0].extension_accepted);
    let t = advance_ah_connect_governance_v14(
        &c,
        &t.state,
        &n1,
        &[(
            actor("arb"),
            AhConnectActionV14::ReturnLoan {
                loan_id: "loan".into(),
                shares: 1,
            },
        )],
    )
    .unwrap();
    assert_conserved(&t);
    let mut n1_buyin = n1.clone();
    n1_buyin.quotes = vec![
        AhConnectQuoteV14 {
            quote_id: "wrong-line".into(),
            route: AhConnectRouteV14::Northbound,
            line: AhConnectLineV14::HongKongH,
            counterparty: actor("lender"),
            ask: true,
            currency: AhConnectCurrencyV14::CnyFen,
            price_minor_per_share: ExactRatio::integer(1),
            capacity_shares: 1,
            from: instant(d1),
            through: instant(d1),
            stock_value_at: instant(d1),
            cash_value_at: instant(d2),
            fx_fixing_id: None,
        },
        AhConnectQuoteV14 {
            quote_id: "bid-only".into(),
            route: AhConnectRouteV14::Northbound,
            line: AhConnectLineV14::MainlandA,
            counterparty: actor("lender"),
            ask: false,
            currency: AhConnectCurrencyV14::CnyFen,
            price_minor_per_share: ExactRatio::integer(1),
            capacity_shares: 1,
            from: instant(d1),
            through: instant(d1),
            stock_value_at: instant(d1),
            cash_value_at: instant(d2),
            fx_fixing_id: None,
        },
        AhConnectQuoteV14 {
            quote_id: "unfunded".into(),
            route: AhConnectRouteV14::Northbound,
            line: AhConnectLineV14::MainlandA,
            counterparty: actor("lender"),
            ask: true,
            currency: AhConnectCurrencyV14::CnyFen,
            price_minor_per_share: ExactRatio::integer(1000),
            capacity_shares: 1,
            from: instant(d1),
            through: instant(d1),
            stock_value_at: instant(d1),
            cash_value_at: instant(d2),
            fx_fixing_id: None,
        },
        AhConnectQuoteV14 {
            quote_id: "buyin".into(),
            route: AhConnectRouteV14::Northbound,
            line: AhConnectLineV14::MainlandA,
            counterparty: actor("lender"),
            ask: true,
            currency: AhConnectCurrencyV14::CnyFen,
            price_minor_per_share: ExactRatio::integer(3),
            capacity_shares: 1,
            from: instant(d1),
            through: instant(d1),
            stock_value_at: instant(d1),
            cash_value_at: instant(d2),
            fx_fixing_id: None,
        },
    ];
    for quote_id in ["wrong-line", "bid-only", "unfunded"] {
        assert!(
            advance_ah_connect_governance_v14(
                &c,
                &t.state,
                &n1_buyin,
                &[(
                    actor("arb"),
                    AhConnectActionV14::BuyToReturn {
                        loan_id: "loan".into(),
                        quote_id: quote_id.into(),
                        shares: 1,
                    },
                )],
            )
            .is_err()
        );
    }
    let t = advance_ah_connect_governance_v14(
        &c,
        &t.state,
        &n1_buyin,
        &[(
            actor("arb"),
            AhConnectActionV14::BuyToReturn {
                loan_id: "loan".into(),
                quote_id: "buyin".into(),
                shares: 1,
            },
        )],
    )
    .unwrap();
    assert_conserved(&t);
    assert_eq!(t.state.loans[0].returned_shares, 2);
    assert_eq!(t.state.loans[0].restricted_proceeds_fen, 0);
    let t = advance_ah_connect_governance_v14(&c, &t.state, &n2, &[]).unwrap();
    assert_conserved(&t);
    assert!(t.state.pending_cash.is_empty());
    assert!(t.state.pending_stock.is_empty());
    assert!(t.state.fruits.iter().all(|fruit| fruit.investor_paid));
    solve_ah_connect_governance_game_v14(&c, &t.state, std::slice::from_ref(&n2)).unwrap();
}

#[test]
fn rights_subscription_record_snapshot_and_lockup_conserve_exactly() {
    let d0 = day(8, 1);
    let d1 = day(8, 2);
    let d2 = day(8, 3);
    let d3 = day(8, 4);
    let open = BTreeSet::from([
        AhConnectClockV14::MainlandTrading,
        AhConnectClockV14::CnySettlement,
    ]);
    let rows = sessions(&[
        (d0, open.clone()),
        (d1, open.clone()),
        (d2, open.clone()),
        (d3, open),
    ]);
    let mut opening = state_with_cash(100, 0);
    for (id, lot_id) in [("mainland", "mainland-rights"), ("arb", "arb-rights")] {
        opening.stock.push(AhConnectLotV14 {
            lot_id: lot_id.into(),
            line: AhConnectLineV14::MainlandA,
            route: AhConnectRouteV14::MainlandLocal,
            registered_holder: actor(id),
            beneficial_owner: actor(id),
            shares: 10,
            registered_at: instant(d0),
            sale_from: instant(d0),
            return_from: instant(d0),
            encumbrance_id: None,
        });
    }
    opening
        .cash
        .get_mut(&(actor("mainland"), AhConnectCurrencyV14::CnyFen))
        .unwrap()
        .residual_minor_units = ExactValueV11::new(1, 2).unwrap();
    let mut c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows.clone(),
        opening,
    );
    c.rights.push(AhConnectRightsV14 {
        event_id: "rights".into(),
        line: AhConnectLineV14::MainlandA,
        record_at: instant(d0),
        ex_at: instant(d0),
        rights_per_old_share: ExactRatio::new(3, 10).unwrap(),
        subscription_currency: AhConnectCurrencyV14::CnyFen,
        subscription_per_new_share: ExactRatio::new(7, 2).unwrap(),
        instruction_deadline: instant(d1),
        delivery_at: instant(d2),
        sale_from: instant(d3),
        issuer_payer: actor("issuer"),
        source_id: "rights-source".into(),
    });
    let s = initialize_ah_connect_governance_v14(&c).unwrap();
    let n0 = node(&rows[0]);
    let n1 = node(&rows[1]);
    let n2 = node(&rows[2]);
    let n3 = node(&rows[3]);
    let t = advance_ah_connect_governance_v14(&c, &s, &n0, &[]).unwrap();
    assert_eq!(
        t.state.rights[&(String::from("rights"), actor("mainland"))],
        ExactRatio::integer(3)
    );
    assert_eq!(
        t.state.rights[&(String::from("rights"), actor("arb"))],
        ExactRatio::integer(3)
    );
    assert_eq!(
        t.currency_residual[&AhConnectCurrencyV14::CnyFen],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert!(
        advance_ah_connect_governance_v14(
            &c,
            &t.state,
            &n0,
            &[(
                actor("mainland"),
                AhConnectActionV14::ExerciseRights {
                    event_id: "rights".into(),
                    shares: 4,
                },
            )],
        )
        .is_err()
    );
    let t = advance_ah_connect_governance_v14(
        &c,
        &t.state,
        &n0,
        &[(
            actor("mainland"),
            AhConnectActionV14::ExerciseRights {
                event_id: "rights".into(),
                shares: 3,
            },
        )],
    )
    .unwrap();
    assert_eq!(
        t.currency_residual[&AhConnectCurrencyV14::CnyFen],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(t.share_residual[&AhConnectLineV14::MainlandA], 0);
    assert_eq!(
        t.state
            .pending_cash
            .get("rights_cash:rights:mainland:0")
            .map(|(_, _, _, amount, _)| amount.clone()),
        Some(ExactRatio::new(21, 2).unwrap())
    );
    assert!(
        !t.state
            .rights
            .contains_key(&(String::from("rights"), actor("mainland")))
    );
    let t = advance_ah_connect_governance_v14(&c, &t.state, &n1, &[]).unwrap();
    assert_eq!(
        t.currency_residual[&AhConnectCurrencyV14::CnyFen],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(
        t.state.rights[&(String::from("rights"), actor("arb"))],
        ExactRatio::integer(3)
    );
    let t = advance_ah_connect_governance_v14(&c, &t.state, &n2, &[]).unwrap();
    assert_eq!(
        t.currency_residual[&AhConnectCurrencyV14::CnyFen],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(t.share_residual[&AhConnectLineV14::MainlandA], 0);
    assert!(
        !t.state
            .rights
            .contains_key(&(String::from("rights"), actor("arb")))
    );
    let delivered = t
        .state
        .stock
        .iter()
        .find(|lot| lot.lot_id == "rights:rights:mainland:0")
        .unwrap();
    assert_eq!(delivered.shares, 3);
    assert_eq!(delivered.sale_from, instant(d3));
    assert_eq!(delivered.return_from, instant(d3));
    assert!(
        t.state
            .deliveries
            .iter()
            .find(|delivery| delivery.delivery_id == "rights:rights:mainland:0")
            .is_some_and(|delivery| delivery.registered && delivery.residual_paid)
    );
    let t = advance_ah_connect_governance_v14(&c, &t.state, &n3, &[]).unwrap();
    assert_eq!(
        t.currency_residual[&AhConnectCurrencyV14::CnyFen],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert!(t.state.pending_cash.is_empty());
    assert!(t.state.pending_stock.is_empty());
}

#[test]
fn four_role_ah_game_has_zero_deviation_for_wait_profile() {
    let d = day(7, 1);
    let open = BTreeSet::from([
        AhConnectClockV14::MainlandTrading,
        AhConnectClockV14::CnySettlement,
        AhConnectClockV14::HkdSettlement,
    ]);
    let rows = sessions(&[(d, open.clone()), (day(7, 2), open)]);
    let mut opening = state_with_cash(10, 5);
    opening.stock.push(AhConnectLotV14 {
        lot_id: "issuer-stock".into(),
        line: AhConnectLineV14::MainlandA,
        route: AhConnectRouteV14::MainlandLocal,
        registered_holder: actor("issuer"),
        beneficial_owner: actor("issuer"),
        shares: 1,
        registered_at: instant(d),
        sale_from: instant(d),
        return_from: instant(d),
        encumbrance_id: None,
    });
    let c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows.clone(),
        opening.clone(),
    );
    let mut n = node(&rows[0]);
    n.terminal_marks_cny_fen
        .insert(AhConnectLineV14::MainlandA, ExactRatio::integer(10));
    n.quotes.push(AhConnectQuoteV14 {
        quote_id: "gain".into(),
        route: AhConnectRouteV14::MainlandLocal,
        line: AhConnectLineV14::MainlandA,
        counterparty: actor("issuer"),
        ask: true,
        currency: AhConnectCurrencyV14::CnyFen,
        price_minor_per_share: ExactRatio::integer(1),
        capacity_shares: 1,
        from: instant(d),
        through: instant(d),
        stock_value_at: instant(d),
        cash_value_at: instant(day(7, 2)),
        fx_fixing_id: None,
    });
    n.successors.push(ExactEdgeV11 {
        child: 1,
        probability: ExactRatio::integer(1),
        discount: ExactRatio::integer(1),
    });
    let mut n1 = node(&rows[1]);
    n1.terminal_marks_cny_fen
        .insert(AhConnectLineV14::MainlandA, ExactRatio::integer(10));
    for (id, role) in [
        ("i", AhConnectRoleV14::IssuerBoard),
        ("m", AhConnectRoleV14::MainlandBlockHolder),
        ("a", AhConnectRoleV14::CrossBorderArbHolder),
        ("l", AhConnectRoleV14::Lender),
    ] {
        n.stages.push(AhConnectStageV14 {
            actor: c.roles[&role].clone(),
            actions: if role == AhConnectRoleV14::MainlandBlockHolder {
                vec![
                    ("wait".into(), AhConnectActionV14::Wait),
                    (
                        "gain".into(),
                        AhConnectActionV14::Trade {
                            quote_id: "gain".into(),
                            shares: 1,
                        },
                    ),
                ]
            } else {
                vec![(id.into(), AhConnectActionV14::Wait)]
            },
        });
    }
    let initial = initialize_ah_connect_governance_v14(&c).unwrap();
    let nodes = [n.clone(), n1];
    let solved = solve_ah_connect_governance_game_v14(&c, &initial, &nodes).unwrap();
    let cert =
        verify_ah_connect_governance_deviation_v14(&c, &initial, &nodes, &solved.policy, &limits())
            .unwrap();
    assert_eq!(
        ah_connect_max_deviation_fen_v14(&cert).unwrap(),
        Some(ExactRatio::integer(0))
    );
    let mut mutated = solved.policy.clone();
    if let Some((key, action)) = mutated
        .choices
        .iter_mut()
        .find(|(key, action)| key.actor == actor("mainland") && **action == "gain")
    {
        let _ = key;
        *action = "wait".into();
    }
    let mutated_cert =
        verify_ah_connect_governance_deviation_v14(&c, &initial, &nodes, &mutated, &limits())
            .unwrap();
    assert!(
        ah_connect_max_deviation_fen_v14(&mutated_cert)
            .unwrap()
            .is_some_and(|gain| gain.checked_cmp(&ExactRatio::integer(0)).unwrap().is_gt())
    );
}

#[test]
fn fractional_convert_and_fx_cash_conservation_across_value_dates() {
    let d1 = Date::from_ymd(2024, 1, 2).unwrap();
    let d2 = Date::from_ymd(2024, 1, 3).unwrap();
    let sessions = sessions(&[
        (
            d1,
            BTreeSet::from([
                AhConnectClockV14::MainlandTrading,
                AhConnectClockV14::MainlandRegistry,
                AhConnectClockV14::CnySettlement,
                AhConnectClockV14::HkdSettlement,
            ]),
        ),
        (
            d2,
            BTreeSet::from([
                AhConnectClockV14::MainlandRegistry,
                AhConnectClockV14::CnySettlement,
                AhConnectClockV14::HkdSettlement,
            ]),
        ),
    ]);
    let mainland = actor("mainland");
    let issuer = actor("issuer");
    let bank = actor("bank");
    let mut opening = state_with_cash(100, 100);
    opening
        .cash
        .insert((bank.clone(), AhConnectCurrencyV14::CnyFen), cash(100));
    opening
        .cash
        .insert((bank.clone(), AhConnectCurrencyV14::HkdCent), cash(100));
    let mut c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        sessions,
        opening,
    );
    c.series.push(AhConnectSeriesV14 {
        series_id: "s".into(),
        issuer_cash_actor: issuer.clone(),
        issue_end: Date::from_ymd(2023, 1, 1).unwrap(),
        maturity: Date::from_ymd(2025, 1, 1).unwrap(),
        revision_rule: AhConnectRevisionRuleV14::PublicDownward,
        line: AhConnectLineV14::MainlandA,
        principal_currency: AhConnectCurrencyV14::CnyFen,
        principal_per_unit: ExactRatio::new(5, 2).unwrap(),
        initial_strike_per_share: ExactRatio::integer(2),
        conversion_from: instant(d1),
        conversion_through: instant(d1),
        notice_clock: AhConnectClockV14::MainlandTrading,
        registration_clock: AhConnectClockV14::MainlandRegistry,
        registration_lag: 1,
        eligible_native_holders: BTreeSet::from([mainland.clone()]),
        opening_units: BTreeMap::from([(mainland.clone(), 1)]),
        permitted_delivery_routes: BTreeSet::from([AhConnectRouteV14::MainlandLocal]),
        prospectus_source_id: "prospectus".into(),
    });
    c.fx.push(AhConnectFxV14 {
        fixing_id: "fx".into(),
        published_at: instant(d1),
        reference_at: instant(d1),
        execution_at: instant(d1),
        value_at: instant(d2),
        reference_cny_fen_per_hkd_cent: ExactRatio::new(3, 2).unwrap(),
        buy_hkd_cny_fen_per_hkd_cent: ExactRatio::new(3, 2).unwrap(),
        sell_hkd_cny_fen_per_hkd_cent: ExactRatio::new(4, 3).unwrap(),
        bank: bank.clone(),
        source_id: "fx-source".into(),
    });
    let initial = initialize_ah_connect_governance_v14(&c).unwrap();
    let first = advance_ah_connect_governance_v14(
        &c,
        &initial,
        &node(&c.sessions[0]),
        &[
            (
                mainland.clone(),
                AhConnectActionV14::Convert {
                    series_id: "s".into(),
                    units: 1,
                    route: AhConnectRouteV14::MainlandLocal,
                    delivery_id: "delivery".into(),
                },
            ),
            (
                mainland.clone(),
                AhConnectActionV14::ConvertFx {
                    fixing_id: "fx".into(),
                    buy_hkd: true,
                    hkd_minor: 1,
                },
            ),
            (
                mainland.clone(),
                AhConnectActionV14::ConvertFx {
                    fixing_id: "fx".into(),
                    buy_hkd: false,
                    hkd_minor: 1,
                },
            ),
        ],
    )
    .unwrap();
    assert_eq!(
        first.currency_residual[&AhConnectCurrencyV14::CnyFen],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(
        first.currency_residual[&AhConnectCurrencyV14::HkdCent],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(first.state.pending_cash.len(), 5);
    let second =
        advance_ah_connect_governance_v14(&c, &first.state, &node(&c.sessions[1]), &[]).unwrap();
    assert_eq!(
        second.currency_residual[&AhConnectCurrencyV14::CnyFen],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert_eq!(
        second.currency_residual[&AhConnectCurrencyV14::HkdCent],
        ExactValueV11::from_fen(0).unwrap()
    );
    assert!(second.state.pending_cash.is_empty());
    assert!(
        second
            .state
            .deliveries
            .iter()
            .all(|delivery| delivery.residual_paid)
    );
}

#[test]
fn terminal_values_hkd_and_residual_claims_in_cny_fen() {
    let d = day(7, 1);
    let rows = sessions(&[(d, BTreeSet::from([AhConnectClockV14::HkdSettlement]))]);
    let mut opening = state_with_cash(0, 3);
    opening
        .cash
        .get_mut(&(actor("issuer"), AhConnectCurrencyV14::HkdCent))
        .unwrap()
        .residual_minor_units = ExactValueV11::new(1, 2).unwrap();
    let c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows.clone(),
        opening.clone(),
    );
    let n = node(&rows[0]);
    let solved =
        solve_ah_connect_governance_game_v14(&c, &opening, std::slice::from_ref(&n)).unwrap();
    assert_eq!(
        solved.values_fen[&actor("issuer")],
        ExactValueV11::new(7, 1).unwrap()
    );
}

#[test]
fn infeasible_conversion_prefix_is_prunable_and_split_is_exact() {
    let (whole, residual) = ah_connect_split_cash_v14(&ExactRatio::new(9, 4).unwrap()).unwrap();
    assert_eq!((whole, residual), (2, ExactRatio::new(1, 4).unwrap()));
}

#[test]
fn announced_call_retires_remaining_units_at_payment() {
    let d0 = day(7, 1);
    let d1 = day(7, 2);
    let rows = sessions(&[
        (d0, BTreeSet::from([AhConnectClockV14::MainlandRegistry])),
        (d1, BTreeSet::from([AhConnectClockV14::MainlandRegistry])),
    ]);
    let mut opening = state_with_cash(100, 0);
    opening.units.insert(("s".into(), actor("mainland")), 2);
    let mut c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows.clone(),
        opening,
    );
    c.series.push(AhConnectSeriesV14 {
        series_id: "s".into(),
        issuer_cash_actor: actor("issuer"),
        issue_end: day(1, 1),
        maturity: day(8, 1),
        revision_rule: AhConnectRevisionRuleV14::PublicDownward,
        line: AhConnectLineV14::MainlandA,
        principal_currency: AhConnectCurrencyV14::CnyFen,
        principal_per_unit: ExactRatio::integer(1),
        initial_strike_per_share: ExactRatio::integer(1),
        conversion_from: instant(d0),
        conversion_through: instant(d1),
        notice_clock: AhConnectClockV14::MainlandRegistry,
        registration_clock: AhConnectClockV14::MainlandRegistry,
        registration_lag: 0,
        eligible_native_holders: BTreeSet::from([actor("mainland")]),
        opening_units: BTreeMap::from([(actor("mainland"), 2)]),
        permitted_delivery_routes: BTreeSet::from([AhConnectRouteV14::MainlandLocal]),
        prospectus_source_id: "p".into(),
    });
    c.calls.push(AhConnectCallV14 {
        call_id: "c".into(),
        series_id: "s".into(),
        trigger_rule_id: "w".into(),
        announce_at: instant(d0),
        last_convert_at: instant(d0),
        record_at: instant(d0),
        funding_at: instant(d0),
        payment_at: instant(d1),
        redemption_per_unit: ExactRatio::integer(3),
        source_id: "call".into(),
    });
    let mut s = initialize_ah_connect_governance_v14(&c).unwrap();
    s.announced_calls.insert("c".into());
    let t = advance_ah_connect_governance_v14(&c, &s, &node(&rows[1]), &[]).unwrap();
    assert_eq!(t.state.units[&(String::from("s"), actor("mainland"))], 0);
    assert_eq!(t.state.retired_units["s"], 2);
}

fn w16_meeting_fixture() -> AhConnectConfigV14 {
    let open = BTreeSet::from([
        AhConnectClockV14::MainlandTrading,
        AhConnectClockV14::MainlandRegistry,
        AhConnectClockV14::CnySettlement,
    ]);
    let rows = sessions(&[(day(7, 1), open.clone()), (day(7, 2), open)]);
    let mut opening = state_with_cash(1000, 0);
    for name in ["mainland", "arb"] {
        opening.stock.push(AhConnectLotV14 {
            lot_id: name.into(),
            line: AhConnectLineV14::MainlandA,
            route: AhConnectRouteV14::MainlandLocal,
            registered_holder: actor(name),
            beneficial_owner: actor(name),
            shares: 100,
            registered_at: instant(day(7, 1)),
            sale_from: instant(day(7, 1)),
            return_from: instant(day(7, 1)),
            encumbrance_id: None,
        });
    }
    opening.units.insert(("cb".into(), actor("mainland")), 0);
    let mut c = base_config(
        AhConnectCalendarRegimeV14::EnhancedFrom20230424,
        rows,
        opening,
    );
    c.series.push(AhConnectSeriesV14 {
        series_id: "cb".into(),
        issuer_cash_actor: actor("issuer"),
        issue_end: Date::from_ymd(2023, 1, 1).unwrap(),
        maturity: Date::from_ymd(2025, 1, 1).unwrap(),
        revision_rule: AhConnectRevisionRuleV14::PublicDownward,
        line: AhConnectLineV14::MainlandA,
        principal_currency: AhConnectCurrencyV14::CnyFen,
        principal_per_unit: ExactRatio::integer(100),
        initial_strike_per_share: ExactRatio::integer(50),
        conversion_from: instant(day(7, 1)),
        conversion_through: instant(day(7, 2)),
        notice_clock: AhConnectClockV14::MainlandTrading,
        registration_clock: AhConnectClockV14::MainlandRegistry,
        registration_lag: 1,
        eligible_native_holders: BTreeSet::from([actor("lender")]),
        opening_units: BTreeMap::from([(actor("lender"), 1)]),
        permitted_delivery_routes: BTreeSet::from([AhConnectRouteV14::MainlandLocal]),
        prospectus_source_id: "terms".into(),
    });
    c.meetings.push(AhConnectMeetingV14 {
        meeting_id: "meeting:with:delimiters".into(),
        series_id: "cb".into(),
        record_at: instant(day(7, 1)),
        recusal_at: instant(day(7, 1)),
        instruction_deadline: instant(day(7, 2)),
        decision_at: instant(day(7, 2)),
        effective_at: instant(day(7, 2)),
        proposed_strike: ExactRatio::integer(40),
        dated_market_floor: ExactRatio::integer(30),
        exchange_approval_id: None,
        threshold: ExactRatio::new(2, 3).unwrap(),
        threshold_inclusive: true,
        source_id: "meeting source".into(),
    });
    c
}
#[test]
fn w16_ah_final_tally_not_partial_ballot_controls_same_instant_effectiveness() {
    let c = w16_meeting_fixture();
    let s = initialize_ah_connect_governance_v14(&c).unwrap();
    let id = c.meetings[0].meeting_id.clone();
    let s = advance_ah_connect_governance_v14(
        &c,
        &s,
        &node(&c.sessions[0]),
        &[(
            actor("issuer"),
            AhConnectActionV14::ProposeReset {
                meeting_id: id.clone(),
            },
        )],
    )
    .unwrap()
    .state;
    assert!(!s.recused.contains(&(id.clone(), actor("mainland"))));
    for reverse in [false, true] {
        let mut votes = vec![
            (
                actor("mainland"),
                AhConnectActionV14::VoteReset {
                    meeting_id: id.clone(),
                    attends: true,
                    yes: true,
                },
            ),
            (
                actor("arb"),
                AhConnectActionV14::VoteReset {
                    meeting_id: id.clone(),
                    attends: true,
                    yes: false,
                },
            ),
        ];
        if reverse {
            votes.reverse();
        }
        let t = advance_ah_connect_governance_v14(&c, &s, &node(&c.sessions[1]), &votes).unwrap();
        assert_eq!(t.state.strikes["cb"], ExactRatio::integer(50));
    }
    let t = advance_ah_connect_governance_v14(
        &c,
        &s,
        &node(&c.sessions[1]),
        &[(
            actor("mainland"),
            AhConnectActionV14::VoteReset {
                meeting_id: id,
                attends: true,
                yes: true,
            },
        )],
    )
    .unwrap();
    assert_eq!(t.state.strikes["cb"], ExactRatio::integer(40));
}
#[test]
fn w16_ah_invalid_threshold_supply_and_negative_effective_cash_are_rejected() {
    let mut c = w16_meeting_fixture();
    c.meetings[0].threshold = ExactRatio::new(1, 10).unwrap();
    assert!(initialize_ah_connect_governance_v14(&c).is_err());
    let c = w16_meeting_fixture();
    let mut s = initialize_ah_connect_governance_v14(&c).unwrap();
    s.units.insert(("cb".into(), actor("lender")), 100);
    assert!(solve_ah_connect_governance_game_v14(&c, &s, &[node(&c.sessions[0])]).is_err());
    let mut s = initialize_ah_connect_governance_v14(&c).unwrap();
    s.cash
        .get_mut(&(actor("arb"), AhConnectCurrencyV14::CnyFen))
        .unwrap()
        .residual_minor_units = ExactValueV11::new(-1001, 1).unwrap();
    assert!(advance_ah_connect_governance_v14(&c, &s, &node(&c.sessions[0]), &[]).is_err());
}
