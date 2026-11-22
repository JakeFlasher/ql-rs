use ccb::*;
use ql_time::Date;
use std::collections::{BTreeMap, BTreeSet};

fn instant(date: Date) -> InstitutionalInstant {
    InstitutionalInstant {
        date,
        phase: 0,
        sequence: 0,
    }
}

fn calendar() -> ChinaExchangeCalendar {
    ChinaExchangeCalendar::released_for_date(Venue::Sse, Date::from_ymd(2024, 1, 1).unwrap())
        .unwrap()
}

fn market(cal: &ChinaExchangeCalendar, n: usize) -> Vec<Spc2022MarketRowV17> {
    let first = Date::from_ymd(2024, 1, 10).unwrap();
    (0..n)
        .map(|i| Spc2022MarketRowV17 {
            date: cal.advance_business_days(first, i as u32).unwrap(),
            close_fen: ExactRatio::integer(100),
            traded_volume_units: 1,
            free_float_units: 100,
            expected_benchmark_close_fen: None,
            source: "exchange".into(),
        })
        .collect()
}

fn statement() -> Spc2022FalseStatementV17 {
    Spc2022FalseStatementV17 {
        id: "s1".into(),
        security_or_series: "600000".into(),
        issuer: ActorIdV11("issuer".into()),
        kind: Spc2022StatementKindV17::FalseRecord,
        materiality_evidence: "material".into(),
        implementation_at: instant(Date::from_ymd(2024, 1, 8).unwrap()),
        disclosure_at: Some(instant(Date::from_ymd(2024, 1, 10).unwrap())),
        correction_at: None,
        source_authority: "spc".into(),
    }
}

fn config(
    cal: ChinaExchangeCalendar,
    s: Spc2022FalseStatementV17,
    rows: Vec<Spc2022MarketRowV17>,
) -> Spc2022ConfigV17 {
    let limits = ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: ExactRatio::integer(0),
        max_histories: 64,
        max_action_evaluations: 64,
        max_depth: 4,
    };
    Spc2022ConfigV17 {
        issuer: ActorIdV11("issuer".into()),
        controller: ActorIdV11("controller".into()),
        administrator: ActorIdV11("administrator".into()),
        court: ActorIdV11("court".into()),
        trustee: ActorIdV11("trustee".into()),
        investor_protection_institution: ActorIdV11("ipi".into()),
        calendar: cal,
        statements: vec![s],
        trades: vec![],
        market: rows,
        conversions: vec![],
        liability_parties: vec![],
        advances: vec![],
        representatives: vec![],
        claims: vec![],
        pools: vec![],
        opening_cash_fen: BTreeMap::new(),
        limits,
        max_actions_per_stage: 4,
    }
}

#[test]
fn loss_boundaries_and_exact_deduction_identity_v17() {
    let cal = calendar();
    let s = statement();
    let investor = ActorIdV11("investor".into());
    let trade = Spc2022TradeV17 {
        id: "t1".into(),
        investor: investor.clone(),
        account: ActorIdV11("acct-a".into()),
        security_or_series: s.security_or_series.clone(),
        side: Spc2022TradeSideV17::Buy,
        at: instant(Date::from_ymd(2024, 1, 9).unwrap()),
        units: 10,
        unit_price_fen: ExactRatio::integer(200),
        commission_fen: ExactRatio::integer(2),
        stamp_tax_fen: ExactRatio::integer(1),
        source: "broker".into(),
    };
    let finding = Spc2022CausationFindingV17 {
        statement_id: s.id.clone(),
        investor,
        linked_trade_ids: vec![trade.id.clone()],
        transaction_causation: true,
        exclusion_flags: BTreeSet::new(),
        loss_causation_evidence: "event study".into(),
        economic_exposure_id: "exp-1".into(),
    };
    let deductions = Spc2022ProvedDeductionsV17 {
        market_deduction_fen: ExactRatio::integer(20),
        index_deduction_fen: ExactRatio::integer(0),
        industry_deduction_fen: ExactRatio::integer(0),
        issuer_event_deduction_fen: ExactRatio::integer(0),
        other_cause_deduction_fen: ExactRatio::integer(0),
        evidence_source: "index report".into(),
    };
    let loss = compute_spc2022_loss_v17(
        &cal,
        &s,
        &finding,
        &[trade],
        &market(&cal, 30),
        None,
        &deductions,
    )
    .unwrap();
    assert_eq!(
        loss.gross_investment_difference_fen,
        ExactRatio::integer(1003)
    );
    assert_eq!(loss.recoverable_loss_fen, ExactRatio::integer(983));
    assert_eq!(
        loss.advance_fen.plus(&loss.residual_claim_fen).unwrap(),
        loss.recoverable_loss_fen
    );
}

#[test]
fn proportional_joint_liability_and_zero_recourse_v17() {
    let loss = Spc2022LossV17 {
        economic_exposure_id: "exp".into(),
        gross_investment_difference_fen: ExactRatio::integer(100),
        commission_tax_fen: ExactRatio::integer(0),
        market_deduction_fen: ExactRatio::integer(0),
        index_deduction_fen: ExactRatio::integer(0),
        industry_deduction_fen: ExactRatio::integer(0),
        issuer_event_deduction_fen: ExactRatio::integer(0),
        other_cause_deduction_fen: ExactRatio::integer(0),
        recoverable_loss_fen: ExactRatio::integer(100),
        conversion_credit_fen: ExactRatio::integer(0),
        advance_fen: ExactRatio::integer(0),
        residual_claim_fen: ExactRatio::integer(100),
    };
    let party = |id: &str, role, fraction| Spc2022LiabilityPartyV17 {
        party: ActorIdV11(id.into()),
        role,
        professional_scope_evidence: if matches!(role, Spc2022LiabilityRoleV17::Sponsor) {
            "scope".into()
        } else {
            String::new()
        },
        fault_evidence: if matches!(role, Spc2022LiabilityRoleV17::Sponsor) {
            "fault".into()
        } else {
            String::new()
        },
        diligence_evidence: String::new(),
        proportional_fraction: fraction,
        joint_liability_cap_fen: ExactRatio::integer(100),
        recourse_paid_fen: ExactRatio::integer(0),
        no_fault_defense_proved: false,
    };
    let a = allocate_spc2022_liability_v17(
        &loss,
        &[
            party(
                "issuer",
                Spc2022LiabilityRoleV17::Issuer,
                ExactRatio::new(1, 2).unwrap(),
            ),
            party(
                "controller",
                Spc2022LiabilityRoleV17::Controller,
                ExactRatio::new(1, 2).unwrap(),
            ),
        ],
    )
    .unwrap();
    assert_eq!(
        a.party_share_fen
            .values()
            .cloned()
            .fold(ExactRatio::integer(0), |x, y| x.plus(&y).unwrap()),
        loss.recoverable_loss_fen
    );
    assert!(a.recourse_fen.values().all(|x| x.numerator == 0));
}

#[test]
fn zero_deviation_terminal_game_v17() {
    let cal = calendar();
    let c = config(cal.clone(), statement(), market(&cal, 30));
    let initial = initialize_spc2022_v17(&c).unwrap();
    let node = Spc2022NodeV17 {
        index: 0,
        at: instant(Date::from_ymd(2024, 1, 11).unwrap()),
        stages: vec![],
        successors: vec![],
        terminal_marks_fen: BTreeMap::new(),
        terminal: true,
    };
    let solved = solve_spc2022_game_v17(&c, &initial, &[node]).unwrap();
    assert_eq!(
        solved.certificate.as_ref().unwrap().epsilon_equilibrium,
        Some(true)
    );
    let report = verify_spc2022_deviation_v17(
        &c,
        &initial,
        &[Spc2022NodeV17 {
            index: 0,
            at: instant(Date::from_ymd(2024, 1, 11).unwrap()),
            stages: vec![],
            successors: vec![],
            terminal_marks_fen: BTreeMap::new(),
            terminal: true,
        }],
        &solved.policy,
    )
    .unwrap();
    assert_eq!(
        report.max_unilateral_deviation_fen,
        Some(ExactRatio::integer(0))
    );
}

#[test]
fn spc2022_art26_turnover_benchmark_10_day_k_day_and_30_day_rules() {
    let cal = calendar();
    let s = statement();
    let investor = ActorIdV11("investor".into());
    let trade = Spc2022TradeV17 {
        id: "t1".into(),
        investor: investor.clone(),
        account: ActorIdV11("acct".into()),
        security_or_series: s.security_or_series.clone(),
        side: Spc2022TradeSideV17::Buy,
        at: instant(Date::from_ymd(2024, 1, 9).unwrap()),
        units: 1,
        unit_price_fen: ExactRatio::integer(200),
        commission_fen: ExactRatio::integer(0),
        stamp_tax_fen: ExactRatio::integer(0),
        source: "broker".into(),
    };
    let finding = Spc2022CausationFindingV17 {
        statement_id: s.id.clone(),
        investor,
        linked_trade_ids: vec![trade.id.clone()],
        transaction_causation: true,
        exclusion_flags: BTreeSet::new(),
        loss_causation_evidence: "event study".into(),
        economic_exposure_id: "exp-bench".into(),
    };
    let zero_deductions = Spc2022ProvedDeductionsV17 {
        market_deduction_fen: ExactRatio::integer(0),
        index_deduction_fen: ExactRatio::integer(0),
        industry_deduction_fen: ExactRatio::integer(0),
        issuer_event_deduction_fen: ExactRatio::integer(0),
        other_cause_deduction_fen: ExactRatio::integer(0),
        evidence_source: String::new(),
    };
    let rows_with_volume = |daily_volume: u64, count: usize| -> Vec<Spc2022MarketRowV17> {
        let first = Date::from_ymd(2024, 1, 10).unwrap();
        (0..count)
            .map(|i| Spc2022MarketRowV17 {
                date: cal.advance_business_days(first, i as u32).unwrap(),
                close_fen: ExactRatio::integer(100 + i as u128),
                traded_volume_units: daily_volume,
                free_float_units: 100,
                expected_benchmark_close_fen: None,
                source: "exchange".into(),
            })
            .collect()
    };

    // 1. 100% turnover reached on day k = 5 <= 10 -> Art. 26(2) floors benchmark at day 10
    //    (mean of 100..=109 = 209/2 -> loss = 200 - 209/2 = 191/2).
    let fast = compute_spc2022_loss_v17(
        &cal,
        &s,
        &finding,
        std::slice::from_ref(&trade),
        &rows_with_volume(20, 30),
        None,
        &zero_deductions,
    )
    .unwrap();
    assert_eq!(fast.recoverable_loss_fen, ExactRatio::new(191, 2).unwrap());

    // 2. 100% turnover reached on day k = 15 (14 * 7 = 98 < 100, 15 * 7 = 105 >= 100) ->
    //    Art. 26(1) uses day k = 15 (mean of 100..=114 = 107 -> loss = 200 - 107 = 93).
    let mid = compute_spc2022_loss_v17(
        &cal,
        &s,
        &finding,
        std::slice::from_ref(&trade),
        &rows_with_volume(7, 30),
        None,
        &zero_deductions,
    )
    .unwrap();
    assert_eq!(mid.recoverable_loss_fen, ExactRatio::integer(93));

    // 3. Cumulative 30-day turnover 90 < 100 -> Art. 26(3) caps benchmark at day 30
    //    (mean of 100..=129 = 229/2 -> loss = 200 - 229/2 = 171/2).
    let slow = compute_spc2022_loss_v17(
        &cal,
        &s,
        &finding,
        std::slice::from_ref(&trade),
        &rows_with_volume(3, 30),
        None,
        &zero_deductions,
    )
    .unwrap();
    assert_eq!(slow.recoverable_loss_fen, ExactRatio::new(171, 2).unwrap());

    // Insufficient rows for the derived 30-day benchmark or mismatched expected benchmark rejected.
    assert!(
        compute_spc2022_loss_v17(
            &cal,
            &s,
            &finding,
            std::slice::from_ref(&trade),
            &rows_with_volume(3, 29),
            None,
            &zero_deductions,
        )
        .is_err()
    );
    let mut bad_expected = rows_with_volume(7, 15);
    bad_expected[0].expected_benchmark_close_fen = Some(ExactRatio::integer(108));
    assert!(
        compute_spc2022_loss_v17(
            &cal,
            &s,
            &finding,
            &[trade],
            &bad_expected,
            None,
            &zero_deductions,
        )
        .is_err()
    );
}

#[test]
fn spc2022_art93_advance_compensation_subrogation_and_caps() {
    let cal = calendar();
    let mut c = config(cal.clone(), statement(), market(&cal, 30));
    c.liability_parties.push(Spc2022LiabilityPartyV17 {
        party: ActorIdV11("sponsor".into()),
        role: Spc2022LiabilityRoleV17::Sponsor,
        professional_scope_evidence: "offering circular".into(),
        fault_evidence: "due diligence lapse".into(),
        diligence_evidence: String::new(),
        proportional_fraction: ExactRatio::integer(1),
        joint_liability_cap_fen: ExactRatio::integer(100),
        recourse_paid_fen: ExactRatio::integer(0),
        no_fault_defense_proved: false,
    });
    let mut state = initialize_spc2022_v17(&c).unwrap();
    let loss = Spc2022LossV17 {
        economic_exposure_id: "exp-adv".into(),
        gross_investment_difference_fen: ExactRatio::integer(100),
        commission_tax_fen: ExactRatio::integer(0),
        market_deduction_fen: ExactRatio::integer(0),
        index_deduction_fen: ExactRatio::integer(0),
        industry_deduction_fen: ExactRatio::integer(0),
        issuer_event_deduction_fen: ExactRatio::integer(0),
        other_cause_deduction_fen: ExactRatio::integer(0),
        recoverable_loss_fen: ExactRatio::integer(100),
        conversion_credit_fen: ExactRatio::integer(0),
        advance_fen: ExactRatio::integer(0),
        residual_claim_fen: ExactRatio::integer(100),
    };
    let make_adv =
        |id: &str, payer: &str, paid: u128, subrogated: u128, accepted: bool| Spc2022AdvanceV17 {
            advance_id: id.into(),
            payer: ActorIdV11(payer.into()),
            investor_protection_institution: ActorIdV11("ipi".into()),
            mandate: "Art. 93 advance".into(),
            covered_loss_ids: vec!["exp-adv".into()],
            offered_at: instant(Date::from_ymd(2024, 1, 15).unwrap()),
            accepted_at: accepted.then(|| instant(Date::from_ymd(2024, 1, 16).unwrap())),
            escrow_account: ActorIdV11("ipi".into()),
            paid_fen: ExactRatio::integer(paid),
            subrogated_fen: ExactRatio::integer(subrogated),
            recourse_source: "Securities Law Art. 93(2)".into(),
        };

    // Unaccepted, subrogation mismatch, unauthorized payer, and overpayment all fail.
    assert!(
        offer_spc2022_advance_compensation_v17(
            &c,
            &mut state,
            &loss,
            &make_adv("a0", "sponsor", 60, 60, false)
        )
        .is_err()
    );
    assert!(
        offer_spc2022_advance_compensation_v17(
            &c,
            &mut state,
            &loss,
            &make_adv("a0", "sponsor", 60, 59, true)
        )
        .is_err()
    );
    assert!(
        offer_spc2022_advance_compensation_v17(
            &c,
            &mut state,
            &loss,
            &make_adv("a0", "stranger", 60, 60, true)
        )
        .is_err()
    );
    assert!(
        offer_spc2022_advance_compensation_v17(
            &c,
            &mut state,
            &loss,
            &make_adv("a0", "sponsor", 101, 101, true)
        )
        .is_err()
    );

    // Valid partial advance updates subrogated and residual claims identically.
    offer_spc2022_advance_compensation_v17(
        &c,
        &mut state,
        &loss,
        &make_adv("a1", "sponsor", 60, 60, true),
    )
    .unwrap();
    assert_eq!(state.losses[0].advance_fen, ExactRatio::integer(60));
    assert_eq!(state.losses[0].residual_claim_fen, ExactRatio::integer(40));
    assert_eq!(state.advances[0].subrogated_fen, ExactRatio::integer(60));

    // Duplicate advance_id or exceeding remaining 40-fen residual is rejected; exact 40 closes it.
    assert!(
        offer_spc2022_advance_compensation_v17(
            &c,
            &mut state,
            &loss,
            &make_adv("a1", "issuer", 40, 40, true)
        )
        .is_err()
    );
    assert!(
        offer_spc2022_advance_compensation_v17(
            &c,
            &mut state,
            &loss,
            &make_adv("a2", "issuer", 41, 41, true)
        )
        .is_err()
    );
    offer_spc2022_advance_compensation_v17(
        &c,
        &mut state,
        &loss,
        &make_adv("a2", "issuer", 40, 40, true),
    )
    .unwrap();
    assert_eq!(state.losses[0].advance_fen, ExactRatio::integer(100));
    assert_eq!(state.losses[0].residual_claim_fen, ExactRatio::integer(0));
}

#[test]
fn spc2022_art95_fifty_participating_investor_gate_and_opt_out() {
    let cal = calendar();
    let c = config(cal.clone(), statement(), market(&cal, 30));
    let mut state = initialize_spc2022_v17(&c).unwrap();
    for i in 0..52 {
        state.findings.push(Spc2022CausationFindingV17 {
            statement_id: "s1".into(),
            investor: ActorIdV11(format!("inv-{i}")),
            linked_trade_ids: vec![],
            transaction_causation: true,
            exclusion_flags: BTreeSet::new(),
            loss_causation_evidence: "common class".into(),
            economic_exposure_id: format!("exp-{i}"),
        });
    }
    let make_sra =
        |id: &str, registered: usize, opted_out: usize| Spc2022SpecialRepresentativeV17 {
            representative_id: id.into(),
            institution: ActorIdV11("ipi".into()),
            court_case_id: "case-95".into(),
            registered_investors: (0..registered)
                .map(|i| ActorIdV11(format!("inv-{i}")))
                .collect(),
            homogeneous_security_period_causation_class: "s1:600000".into(),
            opt_out: (0..opted_out)
                .map(|i| ActorIdV11(format!("inv-{i}")))
                .collect(),
            judgment_or_settlement: "mediation".into(),
        };

    // 49 registered (< 50) and 52 registered - 3 opt-outs = 49 (< 50) both fail Art. 95(3).
    assert!(
        register_spc2022_special_representative_v17(&c, &mut state, &make_sra("r49", 49, 0))
            .is_err()
    );
    assert!(
        register_spc2022_special_representative_v17(&c, &mut state, &make_sra("r52-3", 52, 3))
            .is_err()
    );

    // 52 registered - 2 opt-outs = 50 participating succeeds; a further opt-out to 49 is rejected.
    register_spc2022_special_representative_v17(&c, &mut state, &make_sra("r50", 52, 2)).unwrap();
    assert_eq!(state.representatives.len(), 1);
    let drop_to_49 = Spc2022NodeV17 {
        index: 0,
        at: instant(Date::from_ymd(2024, 1, 11).unwrap()),
        stages: vec![Spc2022StageV17 {
            actor: ActorIdV11("inv-2".into()),
            actions: vec![(
                "opt".into(),
                Spc2022ActionV17::OptOut {
                    representative_id: "r50".into(),
                },
            )],
        }],
        successors: vec![],
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    assert!(
        advance_spc2022_v17(
            &c,
            &state,
            &drop_to_49,
            &[Spc2022ChoiceV17 {
                stage: 0,
                action_id: "opt".into(),
            }],
        )
        .is_err()
    );
}

#[test]
fn spc2022_ebl_five_rank_waterfall_and_origin_rank_guards() {
    let cal = calendar();
    let make_claim = |id: &str,
                      origin: Spc2022ClaimOriginV17,
                      rank: Spc2022ClaimRankV17,
                      collateral: Option<&str>,
                      source_claim: Option<&str>,
                      amount: u128| Spc2022ClaimV17 {
        claim_id: id.into(),
        debtor: ActorIdV11("issuer".into()),
        origin,
        rank,
        collateral_id: collateral.map(str::to_string),
        admitted_loss_fen: ExactRatio::integer(amount),
        recoverable_loss_fen: ExactRatio::integer(amount),
        paid_fen: 0,
        residual_fen: ExactRatio::integer(amount),
        discharged_fen: ExactRatio::integer(0),
        receipts_fen: ExactRatio::integer(0),
        economic_exposure_id: format!("exp-{id}"),
        source_claim_id: source_claim.map(str::to_string),
    };

    // Origin-rank guards: securities claims cannot claim TrustPropertyAdministration or
    // EmployeeTaxSocial priority, and SecuredCbCollateral requires identified collateral.
    for bad_claim in [
        make_claim(
            "bad-trust",
            Spc2022ClaimOriginV17::OriginalCbDebt,
            Spc2022ClaimRankV17::TrustPropertyAdministration,
            None,
            None,
            10,
        ),
        make_claim(
            "bad-emp",
            Spc2022ClaimOriginV17::OrdinaryShareholderTort,
            Spc2022ClaimRankV17::EmployeeTaxSocial,
            None,
            None,
            10,
        ),
        make_claim(
            "bad-sec",
            Spc2022ClaimOriginV17::OriginalCbDebt,
            Spc2022ClaimRankV17::SecuredCbCollateral,
            None,
            None,
            10,
        ),
    ] {
        let mut bad_cfg = config(cal.clone(), statement(), market(&cal, 30));
        bad_cfg.claims = vec![bad_claim];
        assert!(initialize_spc2022_v17(&bad_cfg).is_err());
    }

    // Waterfall pool with 100 fen total cash and 15 fen administration cost leaves 85 fen:
    // - SecuredCbCollateral (30 fen) paid in full (55 fen left)
    // - OrdinaryCbTort (two 25-fen claims: original CB + subordinated guarantee recourse = 50 fen)
    //   paid in full (5 fen left)
    // - EquityConvertedShare (two 10-fen claims = 20 fen) splits remaining 5 fen via exact
    //   largest-remainder as (3, 2) fen with 15 fen unpaid equity-rank residual.
    let mut c = config(cal.clone(), statement(), market(&cal, 30));
    let pool_claims = vec![
        make_claim(
            "sec",
            Spc2022ClaimOriginV17::OriginalCbDebt,
            Spc2022ClaimRankV17::SecuredCbCollateral,
            Some("pledge-1"),
            None,
            30,
        ),
        make_claim(
            "cb-ord",
            Spc2022ClaimOriginV17::OriginalCbDebt,
            Spc2022ClaimRankV17::OrdinaryCbTort,
            None,
            None,
            25,
        ),
        make_claim(
            "guar-rec",
            Spc2022ClaimOriginV17::GuaranteeRecourse,
            Spc2022ClaimRankV17::OrdinaryCbTort,
            None,
            Some("cb-ord"),
            25,
        ),
        make_claim(
            "eq-a",
            Spc2022ClaimOriginV17::ConvertedShareTort,
            Spc2022ClaimRankV17::EquityConvertedShare,
            None,
            None,
            10,
        ),
        make_claim(
            "eq-b",
            Spc2022ClaimOriginV17::OrdinaryShareholderTort,
            Spc2022ClaimRankV17::EquityConvertedShare,
            None,
            None,
            10,
        ),
    ];
    c.pools.push(Spc2022WaterfallPoolV17 {
        pool_id: "pool-1".into(),
        opening_cash_fen: 60,
        advance_funding_fen: 10,
        realised_proceeds_fen: 30,
        admin_cost_fen: 15,
        whole_fen_paid: 0,
        residual_cash_fen: 85,
        claims: pool_claims,
    });
    let s = initialize_spc2022_v17(&c).unwrap();
    let node = Spc2022NodeV17 {
        index: 0,
        at: instant(Date::from_ymd(2024, 1, 12).unwrap()),
        stages: vec![Spc2022StageV17 {
            actor: ActorIdV11("administrator".into()),
            actions: vec![(
                "pay".into(),
                Spc2022ActionV17::AllocateWaterfall {
                    pool_id: "pool-1".into(),
                },
            )],
        }],
        successors: vec![],
        terminal_marks_fen: BTreeMap::new(),
        terminal: false,
    };
    let t = advance_spc2022_v17(
        &c,
        &s,
        &node,
        &[Spc2022ChoiceV17 {
            stage: 0,
            action_id: "pay".into(),
        }],
    )
    .unwrap();
    let p = &t.state.pools[0];
    assert_eq!((p.whole_fen_paid, p.residual_cash_fen), (85, 0));
    let paid: BTreeMap<&str, u128> = p
        .claims
        .iter()
        .map(|cl| (cl.claim_id.as_str(), cl.paid_fen))
        .collect();
    assert_eq!(
        (
            paid["sec"],
            paid["cb-ord"],
            paid["guar-rec"],
            paid["eq-a"],
            paid["eq-b"]
        ),
        (30, 25, 25, 3, 2)
    );
    assert_eq!(t.rank_residual_fen.len(), 5);
    assert_eq!(t.cash_residual_fen.numerator, 0);

    // Subordination check: a GuaranteeRecourse claim with paid_fen > 0 while its source
    // OriginalCbDebt still has unpaid residual_fen > 0 is rejected.
    let mut leaped = config(cal.clone(), statement(), market(&cal, 30));
    let src_unpaid = make_claim(
        "cb-ord",
        Spc2022ClaimOriginV17::OriginalCbDebt,
        Spc2022ClaimRankV17::OrdinaryCbTort,
        None,
        None,
        25,
    );
    let mut rec_leaped = make_claim(
        "guar-rec",
        Spc2022ClaimOriginV17::GuaranteeRecourse,
        Spc2022ClaimRankV17::OrdinaryCbTort,
        None,
        Some("cb-ord"),
        25,
    );
    rec_leaped.paid_fen = 1;
    rec_leaped.residual_fen = ExactRatio::integer(24);
    leaped.claims = vec![src_unpaid, rec_leaped];
    assert!(
        initialize_spc2022_v17(&leaped)
            .unwrap_err()
            .to_string()
            .contains("subrogation leaps unpaid original debt")
    );
}

#[test]
fn listed_prereorg_round_two_register_closure_and_creditor_only_cramdown() {
    let a = |s: &str| ActorIdV11(s.into());
    let ac = |s: &str| ListedReorgAccountIdV16(s.into());
    let sec = || ListedReorgSecurityIdV16("stock".into());
    let pid = || ListedReorgPlanIdV16("plan".into());
    let debtor = || ListedReorgDebtorIdV16("debtor".into());
    let q = ExactRatio::integer;
    let at_phase = |phase: u16| InstitutionalInstant {
        date: Date::from_ymd(2024, 1, 2).unwrap(),
        phase,
        sequence: 0,
    };

    let make_root =
        |id: &str, creditor: &str, class: ReorgClassV11, amount: u128| ListedReorgRootV16 {
            id: ListedReorgRootIdV16(id.into()),
            debtor: debtor(),
            creditor: a(creditor),
            principal_fen: q(amount),
            accepted_interest_fen: q(0),
            class,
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
        };
    let make_treatment = |id: &str, party: &str, class: ReorgClassV11, amount: u128, cash: u128| {
        ListedReorgTreatmentV16 {
            right: ListedReorgRightIdV16(id.into()),
            root: ListedReorgRootIdV16(id.into()),
            party: a(party),
            class,
            voting_fen: q(amount),
            cash: vec![ListedReorgDueCashV16 {
                due_at: at_phase(3),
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
            guarantee_ids: BTreeSet::new(),
            collateral_ids: BTreeSet::new(),
            conditions: BTreeSet::new(),
            valuation_basis: "appraisal".into(),
        }
    };

    let build_base = || {
        let accounts = vec![
            ListedReorgAccountV16 {
                id: ac("estate"),
                owner: a("issuer"),
                domain: ListedReorgDomainV16::Estate(debtor()),
                opening_whole_fen: 200,
            },
            ListedReorgAccountV16 {
                id: ac("c1"),
                owner: a("c1"),
                domain: ListedReorgDomainV16::Actor(a("c1")),
                opening_whole_fen: 0,
            },
            ListedReorgAccountV16 {
                id: ac("c2"),
                owner: a("c2"),
                domain: ListedReorgDomainV16::Actor(a("c2")),
                opening_whole_fen: 0,
            },
            ListedReorgAccountV16 {
                id: ac("eq"),
                owner: a("eq"),
                domain: ListedReorgDomainV16::Actor(a("eq")),
                opening_whole_fen: 0,
            },
        ];
        let capital = ListedReorgCapitalizationV16 {
            id: "cap".into(),
            security: sec(),
            pre_mint_shares: 1000,
            audited_reserve_fen: q(150_000),
            par_fen_per_share: q(100),
            paid_in_capital_fen: q(100_000),
            debt_shares: 0,
            investor_shares: 0,
            gratuitous_shares: 0,
            reserved_shares: 0,
            audit_report_id: "audit".into(),
            at: at_phase(0),
            suspense_account: ac("estate"),
        };
        let ex = ListedReorgExRightsV16 {
            capitalization_id: "cap".into(),
            previous_close_fen: q(1000),
            dividend_per_old_share_fen: q(0),
            actual_debt_offset_fen: q(0),
            actual_issuer_subscription_fen: q(0),
            tick_fen: q(1),
            rounding: ListedReorgTickRoundingV16::NearestHalfUp,
            disclosed_no_adjustment: false,
            no_adjustment_price_basis_fen: None,
            disclosure_source: "disclosure".into(),
            adviser_opinion_source: "opinion".into(),
        };
        let mut c = W16K3bConfigV16 {
            case_id: "case".into(),
            debtor: debtor(),
            venue: Venue::Sse,
            calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
            court: a("court"),
            administrator: a("admin"),
            debtor_account: ac("estate"),
            prereorg_instrument: "local procedure".into(),
            linkage_instrument: "paragraph 115".into(),
            disclosures: vec![ListedReorgDisclosureV16 {
                id: "d".into(),
                plan: pid(),
                available_at: at_phase(0),
                notified_parties: BTreeSet::from([a("c1"), a("c2"), a("eq")]),
                complete_and_accurate: true,
                material_information_id: "terms".into(),
                source: "public".into(),
            }],
            clearances: vec![
                ListedReorgClearanceV16 {
                    id: "csrc".into(),
                    kind: ListedReorgClearanceKindV16::CsrcOpinion,
                    case_id: "case".into(),
                    debtor: debtor(),
                    covered_plans: BTreeSet::from([pid()]),
                    material_scope: "plan".into(),
                    status: ListedReorgClearanceStatusV16::Positive,
                    effective_at: at_phase(0),
                    through: None,
                    required_conditions: BTreeSet::new(),
                    authority_source: "csrc".into(),
                },
                ListedReorgClearanceV16 {
                    id: "spc".into(),
                    kind: ListedReorgClearanceKindV16::SpcHierarchicalReview,
                    case_id: "case".into(),
                    debtor: debtor(),
                    covered_plans: BTreeSet::from([pid()]),
                    material_scope: "plan".into(),
                    status: ListedReorgClearanceStatusV16::Positive,
                    effective_at: at_phase(0),
                    through: None,
                    required_conditions: BTreeSet::new(),
                    authority_source: "spc".into(),
                },
            ],
            plans: vec![ListedReorgPlanV16 {
                id: pid(),
                disclosure_id: "d".into(),
                treatments: vec![
                    make_treatment("r1", "c1", ReorgClassV11::Ordinary, 60, 12),
                    make_treatment("r2", "c2", ReorgClassV11::Ordinary, 40, 8),
                    make_treatment("re", "eq", ReorgClassV11::Equity, 100, 5),
                ],
                investors: vec![],
                cb_settlements: vec![],
                capitalization: capital,
                ex_rights: ex,
                voting_register: vec![
                    ListedReorgVotingRowV16 {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Ordinary,
                        creditor: a("c1"),
                        amount_or_equity_votes: q(60),
                        rights: BTreeSet::from([ListedReorgRightIdV16("r1".into())]),
                        eligible: true,
                        equity_recused: false,
                    },
                    ListedReorgVotingRowV16 {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Ordinary,
                        creditor: a("c2"),
                        amount_or_equity_votes: q(40),
                        rights: BTreeSet::from([ListedReorgRightIdV16("r2".into())]),
                        eligible: true,
                        equity_recused: false,
                    },
                    ListedReorgVotingRowV16 {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Equity,
                        creditor: a("eq"),
                        amount_or_equity_votes: q(100),
                        rights: BTreeSet::from([ListedReorgRightIdV16("re".into())]),
                        eligible: true,
                        equity_recused: false,
                    },
                ],
                protections: vec![
                    ListedReorgProtectionV16 {
                        right: ListedReorgRightIdV16("r1".into()),
                        liquidation_floor_fen: q(10),
                        protected_value_fen: q(0),
                        promised_economic_value_fen: q(12),
                        delay_compensation_required_fen: q(0),
                        delay_compensation_fen: q(0),
                    },
                    ListedReorgProtectionV16 {
                        right: ListedReorgRightIdV16("r2".into()),
                        liquidation_floor_fen: q(6),
                        protected_value_fen: q(0),
                        promised_economic_value_fen: q(8),
                        delay_compensation_required_fen: q(0),
                        delay_compensation_fen: q(0),
                    },
                    ListedReorgProtectionV16 {
                        right: ListedReorgRightIdV16("re".into()),
                        liquidation_floor_fen: q(0),
                        protected_value_fen: q(0),
                        promised_economic_value_fen: q(5),
                        delay_compensation_required_fen: q(0),
                        delay_compensation_fen: q(0),
                    },
                ],
                second_vote_or_refusal_source: None,
                failed_group_retry_sources: BTreeMap::new(),
                minimum_supporting_groups: 0,
                feasible_operations_source: "feasible".into(),
                fair_equity_adjustment_source: "fair".into(),
                required_completion_conditions: BTreeSet::new(),
            }],
            investors: vec![],
            acceptance_debts: vec![
                ListedReorgAcceptanceDebtV16 {
                    root: ListedReorgRootIdV16("r1".into()),
                    acceptance_at: at_phase(1),
                    principal_fen: q(60),
                    interest_fen: q(0),
                    source: "admission".into(),
                    original_maturity: at_phase(5).date,
                    conversion_through: None,
                },
                ListedReorgAcceptanceDebtV16 {
                    root: ListedReorgRootIdV16("r2".into()),
                    acceptance_at: at_phase(1),
                    principal_fen: q(40),
                    interest_fen: q(0),
                    source: "admission".into(),
                    original_maturity: at_phase(5).date,
                    conversion_through: None,
                },
                ListedReorgAcceptanceDebtV16 {
                    root: ListedReorgRootIdV16("re".into()),
                    acceptance_at: at_phase(1),
                    principal_fen: q(100),
                    interest_fen: q(0),
                    source: "admission".into(),
                    original_maturity: at_phase(5).date,
                    conversion_through: None,
                },
            ],
            cb_clocks: vec![],
            obligations: vec![
                ListedReorgObligationV16 {
                    id: "o1".into(),
                    plan: pid(),
                    root: Some(ListedReorgRootIdV16("r1".into())),
                    payer: ac("estate"),
                    beneficiary: ac("c1"),
                    cash_fen: q(12),
                    property: vec![],
                    satisfaction_credit_fen: q(12),
                    retired_bond_units: 0,
                    due_at: at_phase(3),
                    cure_through: at_phase(4).date,
                    predecessors: BTreeSet::new(),
                },
                ListedReorgObligationV16 {
                    id: "o2".into(),
                    plan: pid(),
                    root: Some(ListedReorgRootIdV16("r2".into())),
                    payer: ac("estate"),
                    beneficiary: ac("c2"),
                    cash_fen: q(8),
                    property: vec![],
                    satisfaction_credit_fen: q(8),
                    retired_bond_units: 0,
                    due_at: at_phase(3),
                    cure_through: at_phase(4).date,
                    predecessors: BTreeSet::new(),
                },
                ListedReorgObligationV16 {
                    id: "oe".into(),
                    plan: pid(),
                    root: Some(ListedReorgRootIdV16("re".into())),
                    payer: ac("estate"),
                    beneficiary: ac("eq"),
                    cash_fen: q(5),
                    property: vec![],
                    satisfaction_credit_fen: q(5),
                    retired_bond_units: 0,
                    due_at: at_phase(3),
                    cure_through: at_phase(4).date,
                    predecessors: BTreeSet::new(),
                },
            ],
            trusts: vec![],
            collateral: vec![],
            enforcement: vec![],
            opening: ListedReorgOpeningV16 {
                at: at_phase(0),
                accounts,
                roots: vec![
                    make_root("r1", "c1", ReorgClassV11::Ordinary, 60),
                    make_root("r2", "c2", ReorgClassV11::Ordinary, 40),
                    make_root("re", "eq", ReorgClassV11::Equity, 100),
                ],
                property: vec![ListedReorgPropertyV16 {
                    security: sec(),
                    interval: EbPropertyIntervalV10 {
                        lot_id: "old".into(),
                        start: 0,
                        end: 1000,
                    },
                    account: ac("eq"),
                    domain: ListedReorgDomainV16::Actor(a("eq")),
                    registered_at: at_phase(0),
                    transferable_from: at_phase(0).date,
                    lockup: None,
                }],
                guarantees: vec![],
                consents: vec![],
                bond_issued_units: BTreeMap::new(),
                bond_retired_units: BTreeMap::new(),
                outstanding_fractional_claims: BTreeMap::new(),
            },
            utility_owner_weights: BTreeMap::new(),
            limits: ExactVerifyConfigV11 {
                scope: CertificateScopeV11::Root,
                epsilon_fen: q(0),
                max_histories: 32,
                max_action_evaluations: 64,
                max_depth: 16,
            },
            max_actions_per_stage: 4,
        };
        let _ = &mut c;
        c
    };

    let accept_case = |c: &W16K3bConfigV16| {
        let s = initialize_listed_prereorg_v16(c).unwrap();
        let n0 = ListedReorgNodeV16 {
            index: 0,
            at: at_phase(0),
            cash_open: true,
            securities_open: true,
            events: vec![ListedReorgPublicEventV16::PublishDisclosure {
                disclosure_id: "d".into(),
            }],
            stages: vec![ListedReorgStageV16 {
                actor: a("admin"),
                actions: vec![(
                    "select".into(),
                    ListedReorgActionV16::SelectPlan { plan: pid() },
                )],
            }],
            successors: vec![],
            pools: vec![],
            security_prices_fen: BTreeMap::new(),
            total_equity_fen: BTreeMap::new(),
            exact_continuation_fen: None,
        };
        let s = advance_listed_prereorg_v16(
            c,
            &s,
            &n0,
            &[ListedReorgChoiceV16 {
                stage: 0,
                action_id: "select".into(),
            }],
        )
        .unwrap()
        .state;
        let n1 = ListedReorgNodeV16 {
            index: 1,
            at: at_phase(1),
            cash_open: true,
            securities_open: true,
            events: vec![
                ListedReorgPublicEventV16::Clearance {
                    record_id: "csrc".into(),
                },
                ListedReorgPublicEventV16::Clearance {
                    record_id: "spc".into(),
                },
                ListedReorgPublicEventV16::Acceptance {
                    at: at_phase(1),
                    plan: pid(),
                    csrc_opinion: "csrc".into(),
                    spc_review: "spc".into(),
                    authority: "court".into(),
                },
            ],
            stages: vec![],
            successors: vec![],
            pools: vec![],
            security_prices_fen: BTreeMap::new(),
            total_equity_fen: BTreeMap::new(),
            exact_continuation_fen: None,
        };
        advance_listed_prereorg_v16(c, &s, &n1, &[]).unwrap().state
    };

    // A. Round-2 register missing `c2` must fail denominator closure; adding `c2` closes it.
    let mut incomplete_r2 = build_base();
    incomplete_r2.plans[0]
        .voting_register
        .push(ListedReorgVotingRowV16 {
            debtor: debtor(),
            plan: pid(),
            round: 2,
            class: ReorgClassV11::Ordinary,
            creditor: a("c1"),
            amount_or_equity_votes: q(60),
            rights: BTreeSet::from([ListedReorgRightIdV16("r1".into())]),
            eligible: true,
            equity_recused: false,
        });
    let s_inc = accept_case(&incomplete_r2);
    let vote_r2_node = |include_c2: bool| {
        let mut stages = vec![
            ListedReorgStageV16 {
                actor: a("c1"),
                actions: vec![(
                    "v".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 2,
                        class: ReorgClassV11::Ordinary,
                        attends: true,
                        yes: true,
                    },
                )],
            },
            ListedReorgStageV16 {
                actor: a("eq"),
                actions: vec![(
                    "v".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Equity,
                        attends: true,
                        yes: true,
                    },
                )],
            },
        ];
        if include_c2 {
            stages.push(ListedReorgStageV16 {
                actor: a("c2"),
                actions: vec![(
                    "v".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 2,
                        class: ReorgClassV11::Ordinary,
                        attends: true,
                        yes: true,
                    },
                )],
            });
        }
        let choices = (0..stages.len())
            .map(|stage| ListedReorgChoiceV16 {
                stage,
                action_id: "v".into(),
            })
            .collect::<Vec<_>>();
        (
            ListedReorgNodeV16 {
                index: 2,
                at: at_phase(2),
                cash_open: true,
                securities_open: true,
                events: vec![ListedReorgPublicEventV16::Approval {
                    at: at_phase(2),
                    plan: pid(),
                    cramdown: false,
                    authority: "court".into(),
                }],
                stages,
                successors: vec![],
                pools: vec![],
                security_prices_fen: BTreeMap::new(),
                total_equity_fen: BTreeMap::new(),
                exact_continuation_fen: None,
            },
            choices,
        )
    };
    let (n_inc, ch_inc) = vote_r2_node(false);
    let err = advance_listed_prereorg_v16(&incomplete_r2, &s_inc, &n_inc, &ch_inc).unwrap_err();
    assert!(err.to_string().contains("round-two register"));

    let mut closed_r2 = incomplete_r2;
    closed_r2.plans[0]
        .voting_register
        .push(ListedReorgVotingRowV16 {
            debtor: debtor(),
            plan: pid(),
            round: 2,
            class: ReorgClassV11::Ordinary,
            creditor: a("c2"),
            amount_or_equity_votes: q(40),
            rights: BTreeSet::from([ListedReorgRightIdV16("r2".into())]),
            eligible: true,
            equity_recused: false,
        });
    let s_closed = accept_case(&closed_r2);
    let (n_closed, ch_closed) = vote_r2_node(true);
    let confirmed =
        advance_listed_prereorg_v16(&closed_r2, &s_closed, &n_closed, &ch_closed).unwrap();
    assert_eq!(
        confirmed.state.snapshot().phase,
        ListedReorgPhaseV16::Confirmed
    );

    // B. Creditor-only cramdown: Equity-only approval with dissenting Ordinary creditors MUST
    //    be rejected, whereas creditor-class approval over dissenting Equity succeeds.
    let mut equity_only = build_base();
    equity_only.plans[0].failed_group_retry_sources.insert(
        (debtor(), ReorgClassV11::Ordinary),
        "second-round creditor refusal".into(),
    );
    let s_eq = accept_case(&equity_only);
    let n_eq_cram = ListedReorgNodeV16 {
        index: 2,
        at: at_phase(2),
        cash_open: true,
        securities_open: true,
        events: vec![ListedReorgPublicEventV16::Approval {
            at: at_phase(2),
            plan: pid(),
            cramdown: true,
            authority: "court".into(),
        }],
        stages: vec![
            ListedReorgStageV16 {
                actor: a("c1"),
                actions: vec![(
                    "v".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Ordinary,
                        attends: true,
                        yes: false,
                    },
                )],
            },
            ListedReorgStageV16 {
                actor: a("eq"),
                actions: vec![(
                    "v".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Equity,
                        attends: true,
                        yes: true,
                    },
                )],
            },
        ],
        successors: vec![],
        pools: vec![],
        security_prices_fen: BTreeMap::new(),
        total_equity_fen: BTreeMap::new(),
        exact_continuation_fen: None,
    };
    let ch2 = vec![
        ListedReorgChoiceV16 {
            stage: 0,
            action_id: "v".into(),
        },
        ListedReorgChoiceV16 {
            stage: 1,
            action_id: "v".into(),
        },
    ];
    let err = advance_listed_prereorg_v16(&equity_only, &s_eq, &n_eq_cram, &ch2).unwrap_err();
    assert!(err.to_string().contains("supporting creditor groups"));

    let mut creditor_supported = build_base();
    creditor_supported.plans[0].minimum_supporting_groups = 1;
    creditor_supported.plans[0]
        .failed_group_retry_sources
        .insert((debtor(), ReorgClassV11::Equity), "equity refusal".into());
    let s_cred = accept_case(&creditor_supported);
    let n_cred_cram = ListedReorgNodeV16 {
        index: 2,
        at: at_phase(2),
        cash_open: true,
        securities_open: true,
        events: vec![ListedReorgPublicEventV16::Approval {
            at: at_phase(2),
            plan: pid(),
            cramdown: true,
            authority: "court".into(),
        }],
        stages: vec![
            ListedReorgStageV16 {
                actor: a("c1"),
                actions: vec![(
                    "v".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Ordinary,
                        attends: true,
                        yes: true,
                    },
                )],
            },
            ListedReorgStageV16 {
                actor: a("c2"),
                actions: vec![(
                    "v".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Ordinary,
                        attends: true,
                        yes: true,
                    },
                )],
            },
            ListedReorgStageV16 {
                actor: a("eq"),
                actions: vec![(
                    "v".into(),
                    ListedReorgActionV16::Vote {
                        debtor: debtor(),
                        plan: pid(),
                        round: 1,
                        class: ReorgClassV11::Equity,
                        attends: true,
                        yes: false,
                    },
                )],
            },
        ],
        successors: vec![],
        pools: vec![],
        security_prices_fen: BTreeMap::new(),
        total_equity_fen: BTreeMap::new(),
        exact_continuation_fen: None,
    };
    let ch3 = (0..3)
        .map(|stage| ListedReorgChoiceV16 {
            stage,
            action_id: "v".into(),
        })
        .collect::<Vec<_>>();
    let ok = advance_listed_prereorg_v16(&creditor_supported, &s_cred, &n_cred_cram, &ch3).unwrap();
    assert_eq!(ok.state.snapshot().phase, ListedReorgPhaseV16::Confirmed);
}
