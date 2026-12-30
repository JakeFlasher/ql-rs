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

    // Art. 36 preserves standing when a later withdrawal leaves only 49 participants.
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
    let choose = [Spc2022ChoiceV17 {
        stage: 0,
        action_id: "opt".into(),
    }];
    let continued = advance_spc2022_v17(&c, &state, &drop_to_49, &choose)
        .unwrap()
        .state;
    let active = &continued.representatives[0];
    assert_eq!(active.registered_investors.len() - active.opt_out.len(), 49);
    validate_spc2022_state_v17(&c, &continued).unwrap();
    let repeated = Spc2022NodeV17 {
        at: instant(Date::from_ymd(2024, 1, 12).unwrap()),
        ..drop_to_49
    };
    assert!(advance_spc2022_v17(&c, &continued, &repeated, &choose).is_err());
    let mut broken = continued;
    broken.processed_ids.retain(|id| !id.starts_with("optout:"));
    assert!(validate_spc2022_state_v17(&c, &broken).is_err());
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

    // A. Register missing `c2` must fail denominator closure; adding `c2` closes it.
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
fn q(value: u128) -> ExactRatio {
    ExactRatio::integer(value)
}
fn trader(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}
fn when(day: u8) -> InstitutionalInstant {
    instant(Date::from_ymd(2024, 1, day).unwrap())
}
fn trade(id: &str, day: u8, side: Spc2022TradeSideV17, units: u64, price: u128) -> Spc2022TradeV17 {
    Spc2022TradeV17 {
        id: id.into(),
        investor: trader("investor"),
        account: trader(id),
        security_or_series: statement().security_or_series,
        side,
        at: when(day),
        units,
        unit_price_fen: q(price),
        commission_fen: q(0),
        stamp_tax_fen: q(0),
        source: "broker".into(),
    }
}
fn finding(trades: &[Spc2022TradeV17]) -> Spc2022CausationFindingV17 {
    Spc2022CausationFindingV17 {
        statement_id: statement().id,
        investor: trader("investor"),
        linked_trade_ids: trades.iter().map(|t| t.id.clone()).collect(),
        transaction_causation: true,
        exclusion_flags: BTreeSet::new(),
        loss_causation_evidence: "event".into(),
        economic_exposure_id: "exposure".into(),
    }
}
fn no_deductions() -> Spc2022ProvedDeductionsV17 {
    Spc2022ProvedDeductionsV17 {
        market_deduction_fen: q(0),
        index_deduction_fen: q(0),
        industry_deduction_fen: q(0),
        issuer_event_deduction_fen: q(0),
        other_cause_deduction_fen: q(0),
        evidence_source: String::new(),
    }
}
fn loss_for(trades: &[Spc2022TradeV17]) -> Result<Spc2022LossV17, CbPricingError> {
    let cal = calendar();
    let mut rows = market(&cal, 10);
    for row in &mut rows {
        row.traded_volume_units = 10;
    }
    compute_spc2022_loss_v17(
        &cal,
        &statement(),
        &finding(trades),
        trades,
        &rows,
        None,
        &no_deductions(),
    )
}
#[test]
fn disclosure_and_benchmark_days_include_sales_and_repurchases() {
    use Spc2022TradeSideV17::{Buy, Sell};
    // Jiyuan court example in fen, preserving the published average prices and quantity.
    let sale = [
        trade("buy", 8, Buy, 50_000, 1031),
        trade("sale", 10, Sell, 50_000, 957),
    ];
    assert_eq!(loss_for(&sale).unwrap().recoverable_loss_fen, q(3_700_000));
    let legs = [
        trade("repurchase", 23, Buy, 3, 121),
        trade("sale", 9, Sell, 5, 80),
        trade("late", 24, Buy, 2, 500),
    ];
    assert_eq!(
        loss_for(&legs).unwrap().recoverable_loss_fen,
        q(3 * 41 + 2 * 20)
    );
    let legs = [
        trade("buy", 9, Buy, 5, 120),
        trade("sale", 23, Sell, 3, 91),
        trade("late", 24, Sell, 2, 1),
    ];
    assert_eq!(
        loss_for(&legs).unwrap().recoverable_loss_fen,
        q(3 * 29 + 2 * 20)
    );
}
#[test]
fn pre_disclosure_closures_release_average_basis_and_attached_fees() {
    use Spc2022TradeSideV17::{Buy, Sell};
    let mut buy = trade("buy", 8, Buy, 4, 125);
    buy.commission_fen = q(4);
    let mut close = trade("release", 9, Sell, 2, 400);
    close.commission_fen = q(12);
    let mut add = trade("add", 9, Buy, 1, 200);
    add.at.sequence = 1;
    let mut sell = trade("sale", 11, Sell, 2, 120);
    sell.commission_fen = q(1);
    let l = loss_for(&[add, sell, close, buy]).unwrap();
    // Two old units and one new unit have a cost of 450. Two sell for 240 and one marks at 100.
    assert_eq!(l.commission_tax_fen, q(3));
    assert_eq!(l.recoverable_loss_fen, q(113));
    assert_eq!(
        loss_for(&[trade("b", 8, Buy, 2, 120), trade("s", 9, Sell, 2, 100)])
            .unwrap()
            .recoverable_loss_fen,
        q(0)
    );
}
#[test]
fn profitable_exits_and_unexposed_fees_produce_no_injury() {
    use Spc2022TradeSideV17::{Buy, Sell};
    let mut opening = trade("buy", 9, Buy, 2, 101);
    opening.commission_fen = q(2);
    let mut exit = trade("sell", 10, Sell, 2, 120);
    exit.stamp_tax_fen = q(1);
    let loss = loss_for(&[opening, exit]).unwrap();
    assert_eq!(loss.recoverable_loss_fen, q(0));
    assert_eq!(loss.commission_tax_fen, q(0));
}
#[test]
fn benchmark_uses_complete_inclusive_exchange_sessions_only() {
    let cal = calendar();
    let mut rows = market(&cal, 12);
    for row in &mut rows {
        row.traded_volume_units = 10;
    }
    let bench =
        |rows: &[Spc2022MarketRowV17]| compute_spc2022_benchmark_price(&cal, &statement(), rows);
    assert!(bench(&rows[1..]).is_err());
    let mut gap = rows.clone();
    gap.remove(3);
    assert!(bench(&gap).is_err());
    let mut weekend = rows.clone();
    weekend[3].date = when(13).date;
    assert!(bench(&weekend).is_err());
    rows[10].free_float_units = 1234;
    assert_eq!(bench(&rows).unwrap(), q(100));
}
#[test]
fn duplicate_trades_and_invalid_sessions_cannot_change_a_finding() {
    use Spc2022TradeSideV17::Buy;
    let cal = calendar();
    let t = trade("id", 9, Buy, 1, 200);
    let f = finding(std::slice::from_ref(&t));
    assert!(
        compute_spc2022_loss_v17(
            &cal,
            &statement(),
            &f,
            &[t.clone(), t],
            &market(&cal, 30),
            None,
            &no_deductions()
        )
        .is_err()
    );
    assert!(loss_for(&[trade("w", 13, Buy, 1, 200)]).is_err());
}
#[test]
fn constant_high_price_has_a_representable_benchmark() {
    let cal = calendar();
    let mut rows = market(&cal, 30);
    for row in &mut rows {
        row.close_fen = q(u128::MAX - 3);
    }
    assert_eq!(
        compute_spc2022_benchmark_price(&cal, &statement(), &rows).unwrap(),
        q(u128::MAX - 3)
    );
}
fn book() -> Spc2022ConfigV17 {
    let cal = calendar();
    config(cal.clone(), statement(), market(&cal, 30))
}
fn bare_loss(amount: u128) -> Spc2022LossV17 {
    Spc2022LossV17 {
        economic_exposure_id: "exposure".into(),
        gross_investment_difference_fen: q(amount),
        commission_tax_fen: q(0),
        market_deduction_fen: q(0),
        index_deduction_fen: q(0),
        industry_deduction_fen: q(0),
        issuer_event_deduction_fen: q(0),
        other_cause_deduction_fen: q(0),
        recoverable_loss_fen: q(amount),
        conversion_credit_fen: q(0),
        advance_fen: q(0),
        residual_claim_fen: q(amount),
    }
}
fn participant(id: &str, role: Spc2022LiabilityRoleV17) -> Spc2022LiabilityPartyV17 {
    Spc2022LiabilityPartyV17 {
        party: trader(id),
        role,
        professional_scope_evidence: "scope".into(),
        fault_evidence: "finding".into(),
        diligence_evidence: "record".into(),
        proportional_fraction: q(1),
        joint_liability_cap_fen: q(100),
        recourse_paid_fen: q(0),
        no_fault_defense_proved: false,
    }
}
fn advance_case(id: &str, amount: u128) -> Spc2022AdvanceV17 {
    Spc2022AdvanceV17 {
        advance_id: id.into(),
        payer: trader("issuer"),
        investor_protection_institution: trader("ipi"),
        mandate: "advance agreement".into(),
        covered_loss_ids: vec!["exposure".into()],
        offered_at: when(11),
        accepted_at: Some(when(12)),
        escrow_account: trader("ipi"),
        paid_fen: q(amount),
        subrogated_fen: q(amount),
        recourse_source: "mandate".into(),
    }
}
fn demand(id: &str, amount: u128) -> Spc2022ClaimV17 {
    Spc2022ClaimV17 {
        claim_id: id.into(),
        debtor: trader("issuer"),
        origin: Spc2022ClaimOriginV17::OriginalCbDebt,
        rank: Spc2022ClaimRankV17::OrdinaryCbTort,
        collateral_id: None,
        admitted_loss_fen: q(amount),
        recoverable_loss_fen: q(amount),
        paid_fen: 0,
        residual_fen: q(amount),
        discharged_fen: q(0),
        receipts_fen: q(0),
        economic_exposure_id: format!("claim-{id}"),
        source_claim_id: None,
    }
}
fn rank_pool(amount: u128, claims: Vec<Spc2022ClaimV17>) -> Spc2022WaterfallPoolV17 {
    Spc2022WaterfallPoolV17 {
        pool_id: "pool".into(),
        opening_cash_fen: amount,
        advance_funding_fen: 0,
        realised_proceeds_fen: 0,
        admin_cost_fen: 0,
        whole_fen_paid: 0,
        residual_cash_fen: amount,
        claims,
    }
}
fn spc_node(day: u8, terminal: bool, who: &str, action: Spc2022ActionV17) -> Spc2022NodeV17 {
    Spc2022NodeV17 {
        index: 0,
        at: when(day),
        stages: vec![Spc2022StageV17 {
            actor: trader(who),
            actions: vec![("act".into(), action)],
        }],
        successors: vec![],
        terminal_marks_fen: BTreeMap::new(),
        terminal,
    }
}
fn spc_step(
    c: &Spc2022ConfigV17,
    s: &Spc2022StateV17,
    node: &Spc2022NodeV17,
) -> Result<Spc2022TransitionV17, CbPricingError> {
    advance_spc2022_v17(
        c,
        s,
        node,
        &[Spc2022ChoiceV17 {
            stage: 0,
            action_id: "act".into(),
        }],
    )
}
fn distribute() -> Spc2022ActionV17 {
    Spc2022ActionV17::AllocateWaterfall {
        pool_id: "pool".into(),
    }
}

#[test]
fn pooled_claims_appear_in_rank_residuals_and_cannot_disappear_at_terminal() {
    let mut c = book();
    c.pools.push(rank_pool(60, vec![demand("bond", 100)]));
    let s = initialize_spc2022_v17(&c).unwrap();
    let node = spc_node(12, false, "administrator", distribute());
    let t = spc_step(&c, &s, &node).unwrap();
    let expected = ExactValueV11::from_fen(40).unwrap();
    assert_eq!(t.claim_residual_fen, expected);
    assert_eq!(
        t.rank_residual_fen[&Spc2022ClaimRankV17::OrdinaryCbTort],
        expected
    );
    let node = spc_node(12, true, "administrator", distribute());
    assert!(spc_step(&c, &s, &node).is_err());
    assert!(solve_spc2022_game_v17(&c, &s, &[node]).is_err());
}

#[test]
fn pool_cash_and_payments_respect_the_cap_after_recovery_elsewhere() {
    let mut c = book();
    let mut claim = demand("bond", 100);
    claim.recoverable_loss_fen = q(80);
    claim.receipts_fen = q(15);
    c.pools.push(rank_pool(100, vec![claim]));
    let s = initialize_spc2022_v17(&c).unwrap();
    let t = spc_step(&c, &s, &spc_node(12, false, "administrator", distribute())).unwrap();
    let pool = &t.state.pools[0];
    assert_eq!(
        (
            pool.claims[0].paid_fen,
            pool.whole_fen_paid,
            pool.residual_cash_fen
        ),
        (65, 65, 35)
    );
    assert_eq!(pool.claims[0].residual_fen, q(35));
    assert!(
        spc_step(
            &c,
            &t.state,
            &spc_node(15, false, "administrator", distribute())
        )
        .is_err()
    );
}
#[test]
fn administrator_authority_and_pool_accounting_cannot_be_forged() {
    let mut c = book();
    c.pools.push(rank_pool(100, vec![demand("bond", 100)]));
    let s = initialize_spc2022_v17(&c).unwrap();
    assert!(spc_step(&c, &s, &spc_node(12, false, "stranger", distribute())).is_err());
    for field in 0..5 {
        let mut bad = s.clone();
        let p = &mut bad.pools[0];
        match field {
            0 => {
                p.whole_fen_paid = 40;
                p.residual_cash_fen = 60;
            }
            1 => {
                p.claims[0].paid_fen = 40;
                p.claims[0].residual_fen = q(60);
            }
            2 => {
                p.claims[0].debtor = trader("stranger");
            }
            3 => {
                bad.pools.clear();
            }
            _ => {
                bad.cash_fen.insert(trader("stranger"), 100);
            }
        }
        assert!(
            validate_spc2022_state_v17(&c, &bad).is_err(),
            "field {field}"
        );
    }
}
#[test]
fn duplicate_exposure_across_rank_partitions_cannot_be_paid_twice() {
    let mut c = book();
    let a = demand("bond", 100);
    let b = Spc2022ClaimV17 {
        claim_id: "duplicate".into(),
        ..a.clone()
    };
    c.pools.push(rank_pool(200, vec![a, b]));
    assert!(initialize_spc2022_v17(&c).is_err());
}
#[test]
fn advances_reject_malformed_or_ambiguous_evidence_transactionally() {
    let c = book();
    let initial = initialize_spc2022_v17(&c).unwrap();
    for field in 0..7 {
        let mut s = initial.clone();
        let mut loss = bare_loss(100);
        let mut a = advance_case("advance", 20);
        match field {
            0 => a.accepted_at = Some(when(10)),
            1 => a.covered_loss_ids.push("exposure".into()),
            2 => a.covered_loss_ids.push("ambiguous".into()),
            3 => a.recourse_source.clear(),
            4 => loss.gross_investment_difference_fen = q(99),
            5 => loss.commission_tax_fen.denominator = 0,
            _ => {
                loss.advance_fen = q(30);
                loss.residual_claim_fen = q(70);
            }
        }
        assert!(
            offer_spc2022_advance_compensation_v17(&c, &mut s, &loss, &a).is_err(),
            "field {field}"
        );
        assert_eq!(s, initial);
    }
}
#[test]
fn malformed_loss_and_duplicate_liability_roles_cannot_create_recourse() {
    use Spc2022LiabilityRoleV17 as R;
    let base = [
        participant("issuer", R::Issuer),
        participant("controller", R::Controller),
    ];
    let mut wrong = bare_loss(100);
    wrong.other_cause_deduction_fen = q(20);
    assert!(allocate_spc2022_liability_v17(&wrong, &base).is_err());
    let mut duplicate = base.clone();
    duplicate[1].party = trader("issuer");
    assert!(allocate_spc2022_liability_v17(&bare_loss(100), &duplicate).is_err());
    let mut paid = base.clone();
    paid[0].recourse_paid_fen = q(101);
    assert!(allocate_spc2022_liability_v17(&bare_loss(100), &paid).is_err());
    paid[0].recourse_paid_fen = q(70);
    let q = allocate_spc2022_liability_v17(&bare_loss(100), &paid).unwrap();
    assert_eq!(q.recourse_fen[&trader("issuer")], ExactRatio::integer(20));
}
#[test]
fn solver_and_transition_share_clock_menu_and_wallet_checks() {
    let mut c = book();
    c.opening_cash_fen.insert(trader("outside"), 17);
    let mut s = initialize_spc2022_v17(&c).unwrap();
    let node = spc_node(12, true, "issuer", Spc2022ActionV17::Wait);
    let solved = solve_spc2022_game_v17(&c, &s, std::slice::from_ref(&node)).unwrap();
    assert_eq!(
        solved.values_fen.get(&trader("outside")),
        Some(&ExactValueV11::from_fen(17).unwrap())
    );
    let mut duplicate = node.clone();
    duplicate.stages[0]
        .actions
        .push(("act".into(), Spc2022ActionV17::Wait));
    assert!(spc_step(&c, &s, &duplicate).is_err());
    s.last_at = Some(node.at.clone());
    assert!(spc_step(&c, &s, &node).is_err());
    assert!(solve_spc2022_game_v17(&c, &s, &[node]).is_err());
}
fn converted() -> Spc2022ConversionV17 {
    Spc2022ConversionV17 {
        bond_id: "cb".into(),
        holder: trader("investor"),
        conversion_at: when(12),
        face_fen: q(100),
        conversion_price_fen: q(30),
        whole_shares: 3,
        cash_tail_fen: q(10),
        economic_exposure_id: "exposure".into(),
        cb_acquisition_basis_fen: q(130),
        conversion_date_cb_mark_fen: q(80),
        carried_share_basis_per_share_fen: q(40),
    }
}
#[test]
fn the_cb_mark_replaces_the_benchmark_once_for_a_converted_exposure() {
    let cal = calendar();
    let trades = [trade("bond", 9, Spc2022TradeSideV17::Buy, 1, 130)];
    let calculate = |x: &Spc2022ConversionV17| {
        compute_spc2022_loss_v17(
            &cal,
            &statement(),
            &finding(&trades),
            &trades,
            &market(&cal, 30),
            Some(x),
            &no_deductions(),
        )
    };
    let mut x = converted();
    let l = calculate(&x).unwrap();
    assert_eq!(l.conversion_credit_fen, q(80));
    assert_eq!(l.recoverable_loss_fen, q(50));
    x.conversion_date_cb_mark_fen = q(150);
    assert_eq!(calculate(&x).unwrap().recoverable_loss_fen, q(0));
    for field in 0..4 {
        let mut bad = converted();
        match field {
            0 => bad.conversion_at = when(9),
            1 => {
                bad.whole_shares = 2;
                bad.cash_tail_fen = q(40);
                bad.carried_share_basis_per_share_fen = q(45);
            }
            2 => {
                bad.carried_share_basis_per_share_fen = q(41);
                bad.cb_acquisition_basis_fen = q(133);
            }
            _ => bad.holder = trader("other"),
        }
        assert!(calculate(&bad).is_err(), "field {field}");
    }
}
#[test]
fn advances_bind_the_investor_exact_acceptance_clock_and_one_loss() {
    let mut c = book();
    c.advances.push(advance_case("offer", 100));
    let mut s = initialize_spc2022_v17(&c).unwrap();
    s.losses.push(bare_loss(100));
    s.findings.push(finding(&[]));
    let accept = || Spc2022ActionV17::ElectAcceptAdvance {
        advance_id: "offer".into(),
        accept: true,
    };
    assert!(spc_step(&c, &s, &spc_node(11, false, "investor", accept())).is_err());
    assert!(spc_step(&c, &s, &spc_node(12, false, "other", accept())).is_err());
    let node = spc_node(12, true, "investor", accept());
    let t = spc_step(&c, &s, &node).unwrap();
    assert_eq!(t.state.losses[0].advance_fen, q(100));
    let mut changed = t.state.clone();
    changed.advances[0].paid_fen = q(99);
    changed.advances[0].subrogated_fen = q(99);
    assert!(validate_spc2022_state_v17(&c, &changed).is_err());
    let mut with_wait = node;
    with_wait.stages[0]
        .actions
        .push(("skip".into(), Spc2022ActionV17::Wait));
    let solved = solve_spc2022_game_v17(&c, &s, &[with_wait]).unwrap();
    assert_eq!(solved.policy.choices.values().next().unwrap(), "act");
}
#[test]
fn disclosures_evidence_and_causation_have_distinct_one_shot_identities() {
    use Spc2022ActionV17 as A;
    let c = book();
    let mut s = initialize_spc2022_v17(&c).unwrap();
    s.findings.push(finding(&[]));
    let disclosure = || A::DiscloseCorrect {
        statement_id: "s1".into(),
    };
    assert!(spc_step(&c, &s, &spc_node(9, false, "issuer", disclosure())).is_err());
    let s = spc_step(&c, &s, &spc_node(10, false, "issuer", disclosure()))
        .unwrap()
        .state;
    let s = spc_step(
        &c,
        &s,
        &spc_node(
            11,
            false,
            "court",
            A::SubmitEvidence {
                evidence_id: "s1".into(),
            },
        ),
    )
    .unwrap()
    .state;
    let deny = || A::AdmitContestCausation {
        finding_id: "exposure".into(),
        admit: false,
    };
    assert!(spc_step(&c, &s, &spc_node(12, false, "other", deny())).is_err());
    let s = spc_step(&c, &s, &spc_node(12, false, "court", deny()))
        .unwrap()
        .state;
    assert!(!s.findings[0].transaction_causation);
    assert!(spc_step(&c, &s, &spc_node(15, false, "court", deny())).is_err());
}
#[test]
fn declined_or_cancelled_claims_cannot_reappear_through_a_forged_receipt() {
    let c = book();
    let s = initialize_spc2022_v17(&c).unwrap();
    for marker in [
        "pool:missing",
        "advance:missing",
        "optout:10:case:unknown",
        "liability:unknown",
        "evidence:unknown",
    ] {
        let mut changed = s.clone();
        changed.processed_ids.insert(marker.into());
        assert!(
            validate_spc2022_state_v17(&c, &changed).is_err(),
            "{marker}"
        );
    }
}
#[test]
fn liability_receipts_without_an_explicit_recipient_and_exposure_are_unsupported() {
    let mut c = book();
    c.liability_parties
        .push(participant("auditor", Spc2022LiabilityRoleV17::Auditor));
    c.opening_cash_fen.insert(trader("auditor"), 90);
    let s = initialize_spc2022_v17(&c).unwrap();
    let node = spc_node(
        12,
        false,
        "auditor",
        Spc2022ActionV17::PostSponsorAuditorPayment {
            party: trader("auditor"),
            fen: q(25),
        },
    );
    assert!(matches!(
        spc_step(&c, &s, &node),
        Err(CbPricingError::UnsupportedClause(_))
    ));
    assert_eq!(s.cash_fen[&trader("auditor")], 90);
}
#[test]
fn processed_authority_and_advance_status_cannot_be_relabelled() {
    use Spc2022ActionV17 as A;
    let mut c = book();
    c.advances.push(advance_case("offer", 60));
    let mut s = initialize_spc2022_v17(&c).unwrap();
    s.losses.push(bare_loss(100));
    s.findings.push(finding(&[]));
    let decision = |accept| A::ElectAcceptAdvance {
        advance_id: "offer".into(),
        accept,
    };
    let declined = spc_step(&c, &s, &spc_node(11, false, "investor", decision(false)))
        .unwrap()
        .state;
    assert!(
        spc_step(
            &c,
            &declined,
            &spc_node(12, false, "investor", decision(true))
        )
        .is_err()
    );
    let paid = spc_step(&c, &s, &spc_node(12, false, "investor", decision(true))).unwrap();
    assert_eq!(
        paid.liability_residual_fen,
        ExactValueV11::from_fen(40).unwrap()
    );
    let mut stale = paid.state.clone();
    stale.last_at = Some(when(11));
    assert!(validate_spc2022_state_v17(&c, &stale).is_err());
    let mut fake = paid.state;
    fake.advances.clear();
    fake.losses[0] = bare_loss(100);
    assert!(validate_spc2022_state_v17(&c, &fake).is_err());
}

#[test]
fn resumed_game_retains_history_and_explicit_terminal_marks_override_the_wallet() {
    let mut c = book();
    c.opening_cash_fen.insert(trader("agent"), 90);
    let initial = initialize_spc2022_v17(&c).unwrap();
    let s = spc_step(
        &c,
        &initial,
        &spc_node(11, false, "issuer", Spc2022ActionV17::Wait),
    )
    .unwrap()
    .state;
    let mut terminal = spc_node(12, true, "issuer", Spc2022ActionV17::Wait);
    terminal.terminal_marks_fen.insert(trader("agent"), q(37));
    terminal.terminal_marks_fen.insert(trader("observer"), q(4));
    let result = solve_spc2022_game_v17(&c, &s, std::slice::from_ref(&terminal)).unwrap();
    assert_eq!(
        result.values_fen[&trader("agent")],
        ExactValueV11::from_fen(37).unwrap()
    );
    assert_eq!(
        result.values_fen[&trader("observer")],
        ExactValueV11::from_fen(4).unwrap()
    );
    assert!(
        result
            .policy
            .choices
            .keys()
            .all(|k| k.history.starts_with(&s.history))
    );
    verify_spc2022_deviation_v17(&c, &s, &[terminal], &result.policy).unwrap();
}

#[test]
fn a_balanced_pool_cannot_skip_a_payable_senior_rank() {
    let mut c = book();
    let mut senior = demand("senior", 20);
    senior.rank = Spc2022ClaimRankV17::SecuredCbCollateral;
    senior.collateral_id = Some("asset".into());
    let mut junior = demand("junior", 30);
    junior.paid_fen = 10;
    junior.residual_fen = q(20);
    let mut pool = rank_pool(10, vec![junior, senior]);
    pool.whole_fen_paid = 10;
    pool.residual_cash_fen = 0;
    c.pools.push(pool);
    assert!(initialize_spc2022_v17(&c).is_err());
}
#[test]
fn equal_sized_liability_allocations_require_distinct_supported_losses() {
    use Spc2022LiabilityRoleV17 as R;
    let mut c = book();
    c.liability_parties = vec![
        participant("issuer", R::Issuer),
        participant("controller", R::Controller),
    ];
    let mut s = initialize_spc2022_v17(&c).unwrap();
    let l = bare_loss(100);
    let a = allocate_spc2022_liability_v17(&l, &c.liability_parties).unwrap();
    s.losses.push(l.clone());
    s.liabilities = vec![a.clone(), a];
    assert!(validate_spc2022_state_v17(&c, &s).is_err());
    s.losses.push(Spc2022LossV17 {
        economic_exposure_id: "exposure-two".into(),
        ..l
    });
    validate_spc2022_state_v17(&c, &s).unwrap();
}
#[test]
fn an_auditor_label_alone_does_not_authorize_an_article_93_advance() {
    let mut c = book();
    c.liability_parties
        .push(participant("audit", Spc2022LiabilityRoleV17::Auditor));
    let mut s = initialize_spc2022_v17(&c).unwrap();
    let loss = bare_loss(100);
    let mut a = advance_case("payment", 40);
    a.payer = trader("audit");
    assert!(offer_spc2022_advance_compensation_v17(&c, &mut s, &loss, &a).is_err());
    a.payer = c.controller.clone();
    offer_spc2022_advance_compensation_v17(&c, &mut s, &loss, &a).unwrap();
    validate_spc2022_state_v17(&c, &s).unwrap();
}
#[test]
fn statements_are_disjoint_by_product_and_earliest_correction_even_on_a_weekend() {
    use Spc2022TradeSideV17::{Buy, Sell};
    let cal = calendar();
    let mut stmt = statement();
    stmt.disclosure_at = Some(when(17));
    stmt.correction_at = Some(when(13));
    let rows: Vec<_> = market(&cal, 30)
        .into_iter()
        .map(|mut row| {
            row.traded_volume_units = 10;
            row
        })
        .collect();
    let mut trades = [
        trade("one", 9, Buy, 8, 105),
        trade("sale", 15, Sell, 3, 101),
        trade("other", 10, Buy, 100, 1000),
    ];
    trades[2].investor = trader("other-product");
    let f = finding(&trades[..2]);
    let run = |f: &Spc2022CausationFindingV17| {
        compute_spc2022_loss_v17(&cal, &stmt, f, &trades, &rows, None, &no_deductions())
    };
    assert_eq!(run(&f).unwrap().recoverable_loss_fen, q(37));
    assert!(run(&finding(&trades)).is_err());
    let mut excluded = f.clone();
    excluded
        .exclusion_flags
        .insert(Spc2022ExclusionFlagV17::KnowledgeOrInsider);
    assert_eq!(run(&excluded).unwrap().recoverable_loss_fen, q(0));
}
#[test]
fn pre_disclosure_trade_profit_never_consumes_the_remaining_acquisition_basis() {
    use Spc2022TradeSideV17::{Buy, Sell};
    let mut a = trade("buy-one", 8, Buy, 2, 130);
    a.at.sequence = 1;
    let mut b = trade("buy-two", 8, Buy, 2, 170);
    b.at.sequence = 2;
    let exit = trade("close", 9, Sell, 3, 500);
    let l = loss_for(&[exit, b, a]).unwrap();
    assert_eq!(l.recoverable_loss_fen, q(50));
}
