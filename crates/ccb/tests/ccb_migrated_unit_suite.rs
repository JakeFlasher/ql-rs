use std::collections::{BTreeMap, BTreeSet};

use ccb::*;

fn actor(id: &str) -> ActorIdV11 {
    ActorIdV11(id.into())
}

fn at_2025(day: u8) -> InstitutionalInstant {
    InstitutionalInstant {
        date: Date::from_ymd(2025, 1, day).unwrap(),
        phase: 0,
        sequence: 0,
    }
}

fn q(n: u128) -> ExactRatio {
    ExactRatio::integer(n)
}

fn exact_verify_limits() -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: q(0),
        max_histories: 100000,
        max_action_evaluations: 100000,
        max_depth: 128,
    }
}

fn eb_fixture() -> (
    ResolvedConvertibleBond,
    ConvertibleMarketSnapshot,
    EbTwoNameJumpModel,
    EbTwoNameDeliveryPolicy,
    ResolvedConversionDelivery,
) {
    let valuation = Date::from_ymd(2024, 1, 3).unwrap();
    let maturity = valuation.add_days(2);
    let spec = ConvertibleBondSpec {
        schema_version: CbSchemaVersion::default(),
        id: InstrumentId::new("panel-work").unwrap(),
        venue: Venue::Sse,
        currency: Currency::Cny,
        instrument_class: InstrumentClass::PublicOffering,
        credit_support: CreditSupport::default(),
        transfer_restrictions: Default::default(),
        conversion_settlement: ConversionSettlementTerms::default(),
        face_per_unit: 100.0,
        issue_date: valuation.add_days(-1),
        accrual_start_date: None,
        listing_date: valuation,
        maturity_date: maturity,
        coupons: vec![],
        conversion: ConversionTerms {
            exchangeable_dividend_rule: Default::default(),
            window_start: maturity,
            window_end: maturity,
            initial_ratio: 1.0,
            initial_price: 100.0,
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
    let calendar = ChinaExchangeCalendar::from_version(CalendarVersion {
        id: "panel-work".into(),
        venue: Venue::Sse,
        valid_from: valuation.add_days(-10),
        valid_to: maturity.add_days(10),
        release_date: valuation,
        revision: 1,
        source: "test".into(),
    })
    .unwrap();
    let contract = resolve_contract(spec.validate().unwrap(), &calendar, valuation, None).unwrap();
    let market = ConvertibleMarketSnapshot::try_new(
        valuation,
        Venue::Sse,
        Currency::Cny,
        DiscountCurveSnapshot {
            reference_date: valuation,
            times: vec![1.0],
            discounts: vec![(-0.02_f64).exp()],
            extrapolation: CurveExtrapolation::FlatForward,
        },
        None,
        Some(EquityVolSnapshot {
            valuation_date: valuation,
            spot: 80.0,
            flat_volatility: 0.2,
            min_time: 0.0,
            max_time: 1.0,
        }),
        80.0,
        vec![],
        None,
        None,
    )
    .unwrap();
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            end_times: vec![1.0],
            issuer_only: vec![0.2],
            underlying_only: vec![0.1],
            common: vec![0.05],
        },
        issuer_only_stock_loss: 0.2,
        nondefault_jumps: None,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery: 0.4 },
    };
    let policy = EbTwoNameDeliveryPolicy {
        issuer_default: EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.4 },
        dividend_entitlement: PendingDividendEntitlement::NoneBeforeDelivery,
        adjust_elected_shares_for_corporate_actions: true,
    };
    let delivery = ResolvedConversionDelivery {
        election_date: valuation,
        settlement_date: maturity,
        shares: 1.0,
        fixed_cash: 5.0,
        election_value_for_recovery: 85.0,
    };
    (contract, market, model, policy, delivery)
}

fn eb_rolling_collateral_terms() -> EbRollingCollateralTerms<'static> {
    EbRollingCollateralTerms {
        share_levels: &[1.0],
        initial_level: 0,
        observation_dates: &[],
        maintenance_rule: TriggerRule {
            threshold: 0.8,
            window_days: 1,
            required_days: 1,
            direction: TriggerDirection::AtMost,
            missing_policy: MissingObservationPolicy::Skip,
        },
        initial_maintenance_history: None,
        restore_coverage: 1.0,
        liquidation_haircut: 0.1,
        pending_segregated_fraction: 0.2,
        pending_unsecured_recovery: 0.3,
        pending_fixed_cash_recovery: 0.4,
    }
}

mod mna_compensation {
    use super::{actor as a, at_2025 as at, exact_verify_limits as limits, q, *};

    fn node(day: u8) -> MnaCbNodeV13 {
        MnaCbNodeV13 {
            at: at(day),
            cash_open: true,
            securities_open: true,
            audit_ids: if day == 3 {
                vec!["audit".into()]
            } else {
                vec![]
            },
            impairment_ids: vec![],
            conditions: BTreeSet::new(),
            transfer_ids: BTreeSet::new(),
            stages: vec![],
            successors: vec![],
            entity_noncash_value_fen: q(0),
        }
    }

    fn fixture(shares: u64) -> MnaCbConfigV13 {
        let lot = |id: &str, owner: &str, qty, basis, lineage| MnaCbLotV13 {
            lot_id: id.into(),
            lineage_id: if lineage {
                Some("consideration".into())
            } else {
                None
            },
            kind: MnaCbAssetKindV13::Share,
            quantity: qty,
            registered_owner: a(owner),
            beneficial_owner: a(owner),
            basis_fen: q(basis),
            tiers: if lineage {
                BTreeSet::from(["tier".into()])
            } else {
                BTreeSet::new()
            },
            registered_at: at(2),
            pledge_id: None,
            judicially_blocked: false,
        };
        MnaCbConfigV13 {
            regime: MnaCbRegimeV13::AssetPurchaseCsrc2023,
            venue: Venue::Sse,
            rule_date: Date::from_ymd(2023, 11, 14).unwrap(),
            registration_at: at(2),
            calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
            roles: MnaCbRolesV13 {
                acquirer: a("entity"),
                board: a("A"),
                vendors: BTreeMap::from([("V".into(), a("V"))]),
                lenders: BTreeMap::from([("L".into(), a("L"))]),
                batch_decision_actor: a("M"),
                eligible_gift_weights: BTreeMap::from([(a("A"), 700), (a("M"), 200)]),
                recused: BTreeSet::from([a("V")]),
            },
            consideration: vec![MnaCbConsiderationV13 {
                lineage_id: "consideration".into(),
                target_asset_id: "target".into(),
                vendor_id: "V".into(),
                target_stake: q(1),
                agreed_fen: q(u128::from(shares) * 100),
                bond_units: 0,
                bond_issue_credit_fen: q(100),
                principal_per_unit_fen: q(100),
                shares,
                share_issue_credit_fen: q(100),
                cash_fen: 0,
            }],
            vendors: vec![MnaCbVendorTermsV13 {
                vendor_id: "V".into(),
                issue_end: InstitutionalInstant {
                    date: Date::from_ymd(2024, 1, 2).unwrap(),
                    ..at(2)
                },
                asset_owned_from: Date::from_ymd(2020, 1, 1).unwrap(),
                lock_class: MnaCbLockClassV13::Ordinary,
                maturity: Date::from_ymd(2026, 12, 31).unwrap(),
                commitment_end: Date::from_ymd(2025, 12, 31).unwrap(),
                cumulative_targets: vec![ExactValueV11::new(100, 1).unwrap()],
                total_commitment: q(100),
                weights: vec![q(1)],
                cap_fen: q(u128::from(shares) * 100),
                profit_basis_id: "profit".into(),
                priority: vec![MnaCbAssetKindV13::Share, MnaCbAssetKindV13::Bond],
            }],
            audits: vec![MnaCbAuditV13 {
                audit_id: "audit".into(),
                vendor_id: "V".into(),
                period: 0,
                period_end: at(2).date,
                effective_at: at(3),
                cumulative_actual: ExactValueV11::new(0, 1).unwrap(),
                report_id: "audited".into(),
                basis_id: "profit".into(),
            }],
            impairments: vec![],
            tiers: vec![MnaCbUnlockTierV13 {
                vendor_id: "V".into(),
                tier_id: "tier".into(),
                original_fraction: q(1),
                statutory_not_before: at(6).date,
                required_audits: vec!["audit".into()],
                required_batches: vec!["V:audit".into()],
                conditions: BTreeSet::new(),
                registry_release_at: at(7),
            }],
            ratchets: vec![],
            pledges: vec![],
            opening_lots: vec![
                lot("A", "A", 700, 0, false),
                lot("M", "M", 200, 0, false),
                lot("V", "V", shares, u128::from(shares) * 100, true),
            ],
            opening_cash: BTreeMap::from([
                (a("entity"), 100),
                (a("A"), 1000),
                (a("V"), 10000),
                (a("M"), 0),
                (a("L"), 0),
                (a("service"), 1000000),
            ]),
            opening_strike_fen: q(100),
            price_tick_fen: q(1),
            buyback_total_fen: 100,
            cash_rounding: MnaCbCashRoundingV13::Exact,
            transfers: BTreeMap::new(),
            max_histories: 100000,
            max_actions_per_stage: 16,
            max_depth: 128,
        }
    }

    fn assessed(c: &MnaCbConfigV13) -> MnaCbStateV13 {
        let s = initialize_mna_cb_compensation_state_v13(c).unwrap();
        let mut n = node(3);
        n.audit_ids = vec!["audit".into()];
        advance_mna_cb_compensation_state_v13(c, &s, &n, &[])
            .unwrap()
            .state
    }

    #[test]
    fn assessment_high_water_signed_loss_and_terminal_max() {
        let mut c = fixture(400);
        c.vendors[0].total_commitment = q(300);
        c.vendors[0].cumulative_targets = [100, 200, 300]
            .map(|x| ExactValueV11::new(x, 1).unwrap())
            .to_vec();
        c.vendors[0].weights = vec![q(1); 3];
        c.audits = [(3, 80), (6, 170), (7, 240)]
            .into_iter()
            .enumerate()
            .map(|(i, (day, actual))| MnaCbAuditV13 {
                audit_id: format!("a{i}"),
                period: i,
                effective_at: at(day),
                cumulative_actual: ExactValueV11::new(actual, 1).unwrap(),
                ..c.audits[0].clone()
            })
            .collect();
        c.impairments = vec![MnaCbImpairmentV13 {
            test_id: "impairment".into(),
            vendor_id: "V".into(),
            at: at(8),
            agreed_fen: q(40000),
            appraised_fen: q(30000),
            adjustments_fen: ExactValueV11::new(0, 1).unwrap(),
            resolved_fen: q(10000),
            report_id: "appraisal".into(),
        }];
        let mut s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
        for (i, (day, want)) in [
            (3, ExactRatio::new(8000, 3).unwrap()),
            (6, q(4000)),
            (7, q(8000)),
        ]
        .into_iter()
        .enumerate()
        {
            let mut n = node(day);
            n.audit_ids = vec![format!("a{i}")];
            s = advance_mna_cb_compensation_state_v13(&c, &s, &n, &[])
                .unwrap()
                .state;
            assert_eq!(s.assessed["V"], want);
        }
        let mut n = node(8);
        n.impairment_ids = vec!["impairment".into()];
        s = advance_mna_cb_compensation_state_v13(&c, &s, &n, &[])
            .unwrap()
            .state;
        assert_eq!(s.batches["V:impairment"].assessed_fen, q(2000));
        let mut c = fixture(100);
        c.vendors[0].priority.insert(0, MnaCbAssetKindV13::Cash);
        c.vendors[0].cumulative_targets = vec![ExactValueV11::new(100, 1).unwrap(); 2];
        c.vendors[0].weights = vec![q(1); 2];
        c.audits[0].cumulative_actual = ExactValueV11::new(40, 1).unwrap();
        let mut second = c.audits[0].clone();
        second.audit_id = "improved".into();
        second.period = 1;
        second.effective_at = at(6);
        second.cumulative_actual = ExactValueV11::new(60, 1).unwrap();
        c.audits.push(second);
        let s = assessed(&c);
        let mut n = node(6);
        n.audit_ids = vec!["improved".into()];
        let s = advance_mna_cb_compensation_state_v13(
            &c,
            &s,
            &n,
            &[(
                a("V"),
                MnaCbActionV13::TenderCash {
                    batch_id: "V:audit".into(),
                    amount_fen: 1000,
                },
            )],
        )
        .unwrap()
        .state;
        assert_eq!(s.assessed["V"], q(6000));
        assert_eq!(s.batches["V:audit"].remaining_fen, q(5000));
        assert_eq!(s.batches["V:improved"].assessed_fen, q(0));
        c.audits[0].cumulative_actual = ExactValueV11::new(-100, 1).unwrap();
        assert_eq!(assessed(&c).assessed["V"], q(10000));
    }

    #[test]
    fn compensation_cash_tail_batch_total_and_four_unlock_conditions() {
        let mut c = fixture(80);
        c.consideration[0].cash_fen = 2000;
        c.consideration[0].agreed_fen = q(10000);
        c.vendors[0].cap_fen = q(10000);
        let s = assessed(&c);
        let mut n = node(6);
        let choices = vec![
            (
                a("V"),
                MnaCbActionV13::TenderLots {
                    batch_id: "V:audit".into(),
                    lots: vec![("V".into(), 80)],
                },
            ),
            (
                a("M"),
                MnaCbActionV13::Vote {
                    batch_id: "V:audit".into(),
                    approve: true,
                },
            ),
            (
                a("M"),
                MnaCbActionV13::ExecuteBatch {
                    batch_id: "V:audit".into(),
                    mode: MnaCbCompensationModeV13::RepurchaseAndCancel,
                },
            ),
        ];
        let partial = advance_mna_cb_compensation_state_v13(&c, &s, &n, &choices).unwrap();
        assert_eq!(partial.state.batches["V:audit"].remaining_fen, q(2000));
        assert_eq!(partial.state.cash[&a("entity")], 0);
        assert_eq!(partial.state.cash[&a("V")], 10100);
        let unlock = [(
            a("V"),
            MnaCbActionV13::Unlock {
                tier_id: "tier".into(),
            },
        )];
        assert!(advance_mna_cb_compensation_state_v13(&c, &s, &n, &unlock).is_err());
        n.at = at(7);
        assert!(advance_mna_cb_compensation_state_v13(&c, &partial.state, &n, &unlock).is_err());
        let done = advance_mna_cb_compensation_state_v13(
            &c,
            &partial.state,
            &n,
            &[
                (
                    a("M"),
                    MnaCbActionV13::ExecuteBatch {
                        batch_id: "V:audit".into(),
                        mode: MnaCbCompensationModeV13::CashShortfall,
                    },
                ),
                (
                    a("V"),
                    MnaCbActionV13::Unlock {
                        tier_id: "tier".into(),
                    },
                ),
            ],
        )
        .unwrap();
        assert!(done.state.released_tiers.contains("tier"));
        assert_eq!(done.state.batches["V:audit"].buyback_paid_fen, 100);
        let mut missing = partial.state.clone();
        missing.batches.clear();
        n.at = at(8);
        assert!(advance_mna_cb_compensation_state_v13(&c, &missing, &n, &[]).is_err());
        missing = partial.state;
        missing.lots.pop();
        assert!(advance_mna_cb_compensation_state_v13(&c, &missing, &n, &[]).is_err());
    }

    #[test]
    fn conversion_inherits_basis_and_ratchets_are_asymmetric() {
        let mut c = fixture(100);
        c.consideration[0].bond_units = 100;
        c.consideration[0].shares = 0;
        c.opening_lots[2].kind = MnaCbAssetKindV13::Bond;
        c.opening_strike_fen = q(30);
        let before = initialize_mna_cb_compensation_state_v13(&c).unwrap();
        let before = advance_mna_cb_compensation_state_v13(
            &c,
            &before,
            &node(2),
            &[(
                a("V"),
                MnaCbActionV13::Convert {
                    lot_id: "V".into(),
                    units: 1,
                    new_lot_id: "before-audit".into(),
                },
            )],
        )
        .unwrap()
        .state;
        let audited = advance_mna_cb_compensation_state_v13(&c, &before, &node(3), &[]).unwrap();
        assert_eq!(audited.state.assessed["V"], q(10000));
        assert_eq!(
            audited.state.lots.last().unwrap().tiers,
            BTreeSet::from(["tier".into()])
        );
        c.ratchets = vec![MnaCbRatchetV13 {
            ratchet_id: "up".into(),
            kind: MnaCbRatchetKindV13::ContractualUpward,
            decision_at: at(3),
            effective_at: at(3),
            price_fen: q(40),
            authorized: true,
            trigger_met: true,
            authority_id: "contract".into(),
        }];
        let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
        let choices = [
            (
                a("A"),
                MnaCbActionV13::ProposePrice {
                    ratchet_id: "up".into(),
                },
            ),
            (
                a("V"),
                MnaCbActionV13::Convert {
                    lot_id: "V".into(),
                    units: 1,
                    new_lot_id: "converted".into(),
                },
            ),
            (a("V"), MnaCbActionV13::SettleFraction),
        ];
        let t = advance_mna_cb_compensation_state_v13(&c, &s, &node(3), &choices).unwrap();
        let l = t.state.lots.last().unwrap();
        assert_eq!(l.quantity, 2);
        assert_eq!(l.basis_fen, q(80));
        assert_eq!(l.tiers, BTreeSet::from(["tier".into()]));
        assert_eq!(t.state.retired_basis_fen["consideration"], q(20));
        assert_eq!(t.state.cash[&a("V")], 10020);
        c.ratchets[0].price_fen = q(20);
        assert!(advance_mna_cb_compensation_state_v13(&c, &s, &node(3), &choices[..1]).is_err());
        c.ratchets[0].kind = MnaCbRatchetKindV13::CorporateActionAdjustment;
        assert!(advance_mna_cb_compensation_state_v13(&c, &s, &node(3), &choices[..1]).is_ok());
        c.pledges = vec![MnaCbPledgeTermsV13 {
            agreement_id: "p".into(),
            lender_id: "L".into(),
            lineages: BTreeSet::from(["consideration".into()]),
            prohibit_before_unlock: true,
            compensation_priority_acknowledged: true,
            perfection_at: at(3),
            release_at: at(6),
            substitute_cash_fen: 50,
        }];
        let pledge = [(
            a("V"),
            MnaCbActionV13::Pledge {
                lot_id: "V".into(),
                agreement_id: "p".into(),
            },
        )];
        assert!(advance_mna_cb_compensation_state_v13(&c, &s, &node(3), &pledge).is_err());
        c.pledges[0].prohibit_before_unlock = false;
        assert!(advance_mna_cb_compensation_state_v13(&c, &s, &node(3), &pledge).is_ok());
        let mut pre = fixture(100);
        pre.registration_at = at(8);
        pre.audits.clear();
        pre.vendors[0].issue_end = at(9);
        pre.tiers[0].statutory_not_before = Date::from_ymd(2026, 1, 9).unwrap();
        pre.tiers[0].registry_release_at.date = pre.tiers[0].statutory_not_before;
        pre.ratchets = [("first", 3, 90), ("second", 6, 80)]
            .into_iter()
            .map(|(id, day, price)| MnaCbRatchetV13 {
                ratchet_id: id.into(),
                kind: MnaCbRatchetKindV13::PreRegistrationOnce,
                decision_at: at(day),
                effective_at: at(day),
                price_fen: q(price),
                authorized: true,
                trigger_met: true,
                authority_id: "registered-adjustment-scheme".into(),
            })
            .collect();
        let s = initialize_mna_cb_compensation_state_v13(&pre).unwrap();
        let mut n = node(3);
        n.audit_ids.clear();
        let s = advance_mna_cb_compensation_state_v13(
            &pre,
            &s,
            &n,
            &[(
                a("A"),
                MnaCbActionV13::ProposePrice {
                    ratchet_id: "first".into(),
                },
            )],
        )
        .unwrap()
        .state;
        assert_eq!(s.current_strike_fen, q(90));
        assert!(
            advance_mna_cb_compensation_state_v13(
                &pre,
                &s,
                &node(6),
                &[(
                    a("A"),
                    MnaCbActionV13::ProposePrice {
                        ratchet_id: "second".into(),
                    },
                )],
            )
            .is_err()
        );
    }

    #[test]
    fn four_role_stochastic_game_and_whole_strategy_deviation() {
        let mut c = fixture(100);
        for (id, from, to, amount) in [
            ("prompt", "A", "service", 10),
            ("delay", "A", "service", 200),
            ("timely", "V", "service", 0),
            ("enforced", "V", "service", 100),
            ("release", "service", "L", 50),
            ("forced", "service", "L", 20),
        ] {
            c.transfers.insert(id.into(), (a(from), a(to), amount));
        }
        let initial = assessed(&c);
        let initial = advance_mna_cb_compensation_state_v13(
            &c,
            &initial,
            &node(6),
            &[(
                a("V"),
                MnaCbActionV13::TenderLots {
                    batch_id: "V:audit".into(),
                    lots: vec![("V".into(), 100)],
                },
            )],
        )
        .unwrap()
        .state;
        let mut root = node(7);
        root.transfer_ids = c.transfers.keys().cloned().collect();
        root.stages = [
            ("A", ["prompt", "delay"]),
            ("V", ["timely", "enforced"]),
            ("L", ["release", "forced"]),
        ]
        .into_iter()
        .map(|(actor, ids)| MnaCbStageV13 {
            actor: a(actor),
            actions: ids
                .map(|id| {
                    (
                        id.into(),
                        MnaCbActionV13::PayTransfer {
                            transfer_id: id.into(),
                        },
                    )
                })
                .to_vec(),
        })
        .collect();
        root.successors = vec![
            ExactEdgeV11 {
                child: 1,
                probability: ExactRatio::new(1, 3).unwrap(),
                discount: q(1),
            },
            ExactEdgeV11 {
                child: 2,
                probability: ExactRatio::new(2, 3).unwrap(),
                discount: q(1),
            },
        ];
        let mut low = node(8);
        low.entity_noncash_value_fen = q(89900);
        low.stages = vec![
            MnaCbStageV13 {
                actor: a("M"),
                actions: vec![
                    (
                        "cancel".into(),
                        MnaCbActionV13::Vote {
                            batch_id: "V:audit".into(),
                            approve: true,
                        },
                    ),
                    (
                        "gift".into(),
                        MnaCbActionV13::Vote {
                            batch_id: "V:audit".into(),
                            approve: false,
                        },
                    ),
                ],
            },
            MnaCbStageV13 {
                actor: a("M"),
                actions: vec![
                    (
                        "cancel".into(),
                        MnaCbActionV13::ExecuteBatch {
                            batch_id: "V:audit".into(),
                            mode: MnaCbCompensationModeV13::RepurchaseAndCancel,
                        },
                    ),
                    (
                        "gift".into(),
                        MnaCbActionV13::ExecuteBatch {
                            batch_id: "V:audit".into(),
                            mode: MnaCbCompensationModeV13::GratisEligibleShareTransfer,
                        },
                    ),
                ],
            },
        ];
        let mut high = low.clone();
        high.entity_noncash_value_fen = q(179900);
        let nodes = vec![root, low, high];
        let solved = solve_mna_cb_compensation_game_v13(&c, &initial, &nodes).unwrap();
        assert_eq!(
            solved.values_fen[&a("L")],
            ExactValueV11::new(50, 1).unwrap()
        );
        assert_eq!(
            verify_mna_cb_compensation_deviation_v13(
                &c,
                &initial,
                &nodes,
                &solved.policy,
                &limits(),
            )
            .unwrap()
            .epsilon_equilibrium,
            Some(true)
        );
        let mut bad = solved.policy.clone();
        for (k, v) in &mut bad.choices {
            if k.node == 1 && k.stage == 0 {
                *v = "cancel".into();
            }
        }
        let cert = verify_mna_cb_compensation_deviation_v13(&c, &initial, &nodes, &bad, &limits())
            .unwrap();
        let d = cert.actors.iter().find(|d| d.actor == a("M")).unwrap();
        assert_eq!(d.root_gain_fen, ExactRatio::new(20, 27).unwrap());
        assert_eq!(d.max_subgame_gain_fen, ExactRatio::new(20, 9).unwrap());
        assert_eq!(cert.epsilon_equilibrium, Some(false));
        let mut budget = limits();
        budget.max_histories = 2;
        assert!(
            verify_mna_cb_compensation_deviation_v13(&c, &initial, &nodes, &solved.policy, &budget)
                .unwrap()
                .epsilon_equilibrium
                .is_none()
        );
        let gift = advance_mna_cb_compensation_state_v13(
            &c,
            &initial,
            &nodes[1],
            &[
                (
                    a("M"),
                    MnaCbActionV13::Vote {
                        batch_id: "V:audit".into(),
                        approve: false,
                    },
                ),
                (
                    a("M"),
                    MnaCbActionV13::ExecuteBatch {
                        batch_id: "V:audit".into(),
                        mode: MnaCbCompensationModeV13::GratisEligibleShareTransfer,
                    },
                ),
            ],
        )
        .unwrap();
        assert_eq!(
            gift.state
                .lots
                .iter()
                .find(|l| l.lot_id == "gift:V:audit:V:A")
                .unwrap()
                .quantity,
            78
        );
        assert_eq!(
            gift.state
                .lots
                .iter()
                .find(|l| l.lot_id == "gift:V:audit:V:M")
                .unwrap()
                .quantity,
            22
        );
    }

    #[test]
    fn seller_specific_tiers_aliases_and_zero_or_fractional_conversion_cash() {
        for (class, year) in [
            (MnaCbLockClassV13::ControllerOrControlAcquisition, 2022),
            (MnaCbLockClassV13::RestructuringListing, 2023),
        ] {
            let mut c = fixture(100);
            c.vendors[0].lock_class = class;
            assert!(initialize_mna_cb_compensation_state_v13(&c).is_err());
            c.vendors[0].issue_end.date = Date::from_ymd(year, 1, 2).unwrap();
            assert!(initialize_mna_cb_compensation_state_v13(&c).is_ok());
        }

        let mut c = fixture(100);
        for (vendor_id, actor_id) in [("B", "A"), ("C", "L")] {
            c.roles.vendors.insert(vendor_id.into(), a(actor_id));
            let mut terms = c.vendors[0].clone();
            terms.vendor_id = vendor_id.into();
            c.vendors.push(terms);
            let mut basis = c.consideration[0].clone();
            basis.vendor_id = vendor_id.into();
            basis.lineage_id = vendor_id.into();
            basis.target_asset_id = vendor_id.into();
            c.consideration.push(basis);
            let mut tier = c.tiers[0].clone();
            tier.vendor_id = vendor_id.into();
            tier.tier_id = vendor_id.into();
            tier.required_audits = vec![vendor_id.into()];
            tier.required_batches = vec![format!("{vendor_id}:{vendor_id}")];
            c.tiers.push(tier);
            let mut audit = c.audits[0].clone();
            audit.vendor_id = vendor_id.into();
            audit.audit_id = vendor_id.into();
            c.audits.push(audit);
            let mut lot = c.opening_lots[2].clone();
            lot.lot_id = vendor_id.into();
            lot.lineage_id = Some(vendor_id.into());
            lot.beneficial_owner = a(actor_id);
            lot.registered_owner = a(actor_id);
            lot.tiers = BTreeSet::from([vendor_id.into()]);
            c.opening_lots.push(lot);
        }
        c.opening_cash.insert(a("entity"), 300);
        let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
        let mut n = node(3);
        n.audit_ids = c.audits.iter().map(|a| a.audit_id.clone()).collect();
        let s = advance_mna_cb_compensation_state_v13(&c, &s, &n, &[])
            .unwrap()
            .state;
        assert_eq!(s.batches.len(), 3);
        let n = node(7);
        let actions = [
            (
                a("A"),
                MnaCbActionV13::TenderLots {
                    batch_id: "B:B".into(),
                    lots: vec![("B".into(), 100)],
                },
            ),
            (
                a("M"),
                MnaCbActionV13::Vote {
                    batch_id: "B:B".into(),
                    approve: true,
                },
            ),
            (
                a("M"),
                MnaCbActionV13::ExecuteBatch {
                    batch_id: "B:B".into(),
                    mode: MnaCbCompensationModeV13::RepurchaseAndCancel,
                },
            ),
            (
                a("A"),
                MnaCbActionV13::Unlock {
                    tier_id: "B".into(),
                },
            ),
        ];
        let s = advance_mna_cb_compensation_state_v13(&c, &s, &n, &actions)
            .unwrap()
            .state;
        assert!(s.released_tiers.contains("B"));
        assert!(!s.released_tiers.contains("C"));
        assert!(!s.batches["V:audit"].completed);
        let mut c = fixture(100);
        c.consideration[0].bond_units = 100;
        c.consideration[0].shares = 0;
        c.opening_lots[2].kind = MnaCbAssetKindV13::Bond;
        c.opening_strike_fen = q(50);
        let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
        let conversion = (
            a("V"),
            MnaCbActionV13::Convert {
                lot_id: "V".into(),
                units: 1,
                new_lot_id: "new".into(),
            },
        );
        let t = advance_mna_cb_compensation_state_v13(
            &c,
            &s,
            &node(3),
            std::slice::from_ref(&conversion),
        )
        .unwrap();
        assert!(t.state.fractional_payables.is_empty());
        assert_eq!(t.state.lots.last().unwrap().basis_fen, q(100));
        let mut treasury = c.opening_lots[0].clone();
        treasury.lot_id = "treasury".into();
        treasury.kind = MnaCbAssetKindV13::TreasuryShare;
        treasury.quantity = 2;
        treasury.beneficial_owner = a("entity");
        treasury.registered_owner = a("entity");
        c.opening_lots.push(treasury);
        let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
        let t = advance_mna_cb_compensation_state_v13(
            &c,
            &s,
            &node(3),
            &[(
                a("V"),
                MnaCbActionV13::ConvertFromTreasury {
                    lot_id: "V".into(),
                    units: 1,
                    new_lot_id: "new".into(),
                    treasury_lot_id: "treasury".into(),
                },
            )],
        )
        .unwrap();
        assert_eq!(t.state.new_shares, 0);
        assert_eq!(t.state.converted_bonds, 1);
        c.opening_strike_fen = ExactRatio::new(3, 7).unwrap();
        let s = initialize_mna_cb_compensation_state_v13(&c).unwrap();
        let t = advance_mna_cb_compensation_state_v13(
            &c,
            &s,
            &node(3),
            std::slice::from_ref(&conversion),
        )
        .unwrap();
        assert_eq!(
            t.state.fractional_payables[&a("V")],
            ExactRatio::new(1, 7).unwrap()
        );
        assert!(
            advance_mna_cb_compensation_state_v13(
                &c,
                &t.state,
                &node(6),
                &[(a("V"), MnaCbActionV13::SettleFraction)],
            )
            .is_err()
        );
        c.cash_rounding = MnaCbCashRoundingV13::Ceiling;
        let t = advance_mna_cb_compensation_state_v13(
            &c,
            &t.state,
            &node(6),
            &[(a("V"), MnaCbActionV13::SettleFraction)],
        )
        .unwrap();
        assert_eq!(t.state.cash[&a("V")], 10001);
    }
}

mod eb_trust_margin {
    use ccb::__internal_test_hooks::{eb_trust_adequacy, eb_trust_terminal, eb10_count, v11_ceil};

    use super::{actor as a, at_2025 as at, exact_verify_limits as limits, q, *};

    fn p(start: i64, end: i64) -> EbPropertyIntervalV10 {
        EbPropertyIntervalV10 {
            lot_id: "stock".into(),
            start,
            end,
        }
    }

    fn node(day: u8) -> EbTrustNodeV13 {
        EbTrustNodeV13 {
            at: at(day),
            cash_open: true,
            securities_open: true,
            exchange_open: true,
            observe: true,
            mark_fen: q(130),
            authority_ids: vec![],
            stages: vec![],
            successors: vec![],
            require_closed: false,
            sponsor_going_concern_fen: q(6000),
        }
    }

    fn fixture() -> EbTrustConfigV13 {
        let lot = |scope, trust| EbTrustLotV13 {
            property: scope,
            domain: if trust {
                EbTrustPropertyDomainV13::SegregatedTrust("trust".into())
            } else {
                EbTrustPropertyDomainV13::SponsorOwn
            },
            registered_owner: a(if trust { "T" } else { "S" }),
            residual_owner: a("S"),
            registered_at: at(2),
            sale_from: at(2).date,
            security_id: if trust { Some("trust".into()) } else { None },
            perfected_at: if trust { Some(at(2)) } else { None },
            eligible: true,
        };
        EbTrustConfigV13 {
            regime: EbTrustRegimeV13::SzsePublic,
            rule_date: Date::from_ymd(2026, 1, 30).unwrap(),
            csdc_profile: "2025/36".into(),
            trust_id: "trust".into(),
            calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
            roles: EbTrustRolesV13 {
                sponsor: a("S"),
                trustee: a("T"),
                trust_account: a("trust"),
                dividend_payer: a("payer"),
                tax_recipient: a("tax"),
            },
            tranches: vec![EbTrustTrancheV13 {
                tranche_id: "eb".into(),
                principal_per_unit_fen: q(10000),
                exchange_price_fen: q(100),
                issue_date: Date::from_ymd(2023, 1, 1).unwrap(),
                exchange_from: at(2).date,
                exchange_through: Date::from_ymd(2025, 12, 31).unwrap(),
                put_from: at(2).date,
                put_through: Date::from_ymd(2025, 12, 31).unwrap(),
                put_per_unit_fen: 10000,
                holdings: BTreeMap::from([(a("H"), 1)]),
            }],
            opening_lots: vec![lot(p(0, 100), true), lot(p(100, 120), false)],
            opening_cash: BTreeMap::from([
                (a("S"), 100),
                (a("L"), 2000),
                (a("H"), 0),
                (a("T"), 0),
                (a("trust"), 0),
                (a("buyer"), 20000),
                (a("payer"), 10000),
                (a("tax"), 0),
            ]),
            maintenance: EbTrustMaintenanceTermsV13 {
                trigger: ExactRatio::new(3, 2).unwrap(),
                target: ExactRatio::new(3, 2).unwrap(),
                haircut: q(1),
                include_cash: true,
                trigger_on_equal: false,
                required_hits: 1,
                window: 1,
                cure_business_days: 1,
                permit_cash: true,
                permit_shares: true,
            },
            dividends: vec![],
            authorities: vec![],
            expiry_rows: vec![],
            share_topups: BTreeMap::from([("16".into(), (vec![p(100, 116)], at(3)))]),
            facilities: vec![JointFacilityOfferV11 {
                facility_id: "facility".into(),
                lender: a("L"),
                borrower: a("S"),
                advance_fen: 2000,
                repayment_fen: 2020,
                funding_at: at(3),
                repayment_at: at(3),
                collateral_lots: vec![],
                max_ltv: q(1),
            }],
            trades: vec![
                EbTrustTradeV13 {
                    trade_id: "default".into(),
                    buyer: a("buyer"),
                    property: vec![p(0, 100)],
                    total_fen: 12000,
                    at: at(3),
                },
                EbTrustTradeV13 {
                    trade_id: "put".into(),
                    buyer: a("buyer"),
                    property: vec![p(0, 100)],
                    total_fen: 13000,
                    at: at(3),
                },
            ],
            default_trade_id: Some("default".into()),
            default_discharge_authority: Some("resolved-final-enforcement".into()),
            put_trade_id: Some("put".into()),
            processing_fee_fen: 10,
            max_histories: 100000,
            max_actions_per_stage: 16,
            max_depth: 128,
        }
    }

    fn election(kind: EbTrustElectionKindV13, id: &str, day: u8) -> EbTrustActionV13 {
        EbTrustActionV13::Elect {
            election_id: id.into(),
            tranche_id: "eb".into(),
            kind,
            units: 1,
            settle_at: at(day),
        }
    }

    #[test]
    fn funded_cures_exact_payoffs_and_three_role_game() {
        let c = fixture();
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let (value, required, have, need) = eb_trust_adequacy(&c, &s, &q(130), &at(3)).unwrap();
        assert_eq!(
            (value, required, have, need),
            (q(13000), q(15000), 100, 100)
        );
        assert_eq!(v11_ceil(&ExactRatio::new(2000, 130).unwrap()).unwrap(), 16);
        let mut n = node(3);
        n.require_closed = true;
        n.stages = vec![
            EbTrustStageV13 {
                actor: a("S"),
                actions: vec![
                    (
                        "shares".into(),
                        EbTrustActionV13::PostShares {
                            topup_id: "16".into(),
                        },
                    ),
                    (
                        "cash".into(),
                        EbTrustActionV13::RequestFacility {
                            facility_id: "facility".into(),
                        },
                    ),
                    ("default".into(), EbTrustActionV13::DeclareDefault),
                ],
            },
            EbTrustStageV13 {
                actor: a("L"),
                actions: vec![
                    (
                        "accept".into(),
                        EbTrustActionV13::AcceptFacility {
                            facility_id: "facility".into(),
                            accept: true,
                        },
                    ),
                    (
                        "reject".into(),
                        EbTrustActionV13::AcceptFacility {
                            facility_id: "facility".into(),
                            accept: false,
                        },
                    ),
                    ("wait".into(), EbTrustActionV13::Wait),
                ],
            },
            EbTrustStageV13 {
                actor: a("H"),
                actions: vec![
                    (
                        "exchange".into(),
                        election(EbTrustElectionKindV13::Exchange, "exchange", 3),
                    ),
                    (
                        "put".into(),
                        election(EbTrustElectionKindV13::Put, "put", 3),
                    ),
                    ("wait".into(), EbTrustActionV13::Wait),
                ],
            },
        ];
        for (mode, want) in [("shares", 8690), ("cash", 8670), ("default", 4700)] {
            let mut choices = vec![(
                a("S"),
                match mode {
                    "shares" => EbTrustActionV13::PostShares {
                        topup_id: "16".into(),
                    },
                    "cash" => EbTrustActionV13::RequestFacility {
                        facility_id: "facility".into(),
                    },
                    _ => EbTrustActionV13::DeclareDefault,
                },
            )];
            if mode == "cash" {
                choices.push((
                    a("L"),
                    EbTrustActionV13::AcceptFacility {
                        facility_id: "facility".into(),
                        accept: true,
                    },
                ));
            }
            if mode != "default" {
                choices.push((a("H"), election(EbTrustElectionKindV13::Exchange, "e", 3)));
            }
            let t = advance_eb_trust_margin_state_v13(&c, &s, &n, &choices).unwrap();
            let nodes = [n.clone()];
            let values = eb_trust_terminal(&c, &s, &nodes, &t.state, 0).unwrap();
            assert_eq!(values[&a("S")], ExactValueV11::new(want, 1).unwrap());
            assert_eq!(
                (
                    t.cash_residual_fen,
                    t.physical_share_residual,
                    t.bond_residual,
                    t.dividend_residual_fen
                ),
                (0, 0, 0, 0)
            );
            if mode != "default" {
                assert_eq!(values[&a("H")], ExactValueV11::new(13000, 1).unwrap());
                assert_eq!(
                    t.state.cash[&a("S")] + t.state.cash[&a("L")] + t.state.cash[&a("T")],
                    2100
                );
            }
        }
        let solved = solve_eb_trust_margin_game_v13(&c, &s, &[n.clone()]).unwrap();
        assert_eq!(
            solved.values_fen[&a("S")],
            ExactValueV11::new(8690, 1).unwrap()
        );
        assert_eq!(
            verify_eb_trust_margin_deviation_v13(&c, &s, &[n.clone()], &solved.policy, &limits())
                .unwrap()
                .epsilon_equilibrium,
            Some(true)
        );
        let mut bad = solved.policy.clone();
        for (k, v) in &mut bad.choices {
            if k.actor == a("S") {
                *v = "default".into();
            }
        }
        let cert =
            verify_eb_trust_margin_deviation_v13(&c, &s, &[n.clone()], &bad, &limits()).unwrap();
        assert_eq!(
            cert.actors
                .iter()
                .find(|d| d.actor == a("S"))
                .unwrap()
                .root_gain_fen,
            q(3990)
        );
        let mut bad = solved.policy.clone();
        for (k, v) in &mut bad.choices {
            if k.actor == a("L") && v == "accept" {
                *v = "reject".into();
            }
        }
        let cert =
            verify_eb_trust_margin_deviation_v13(&c, &s, &[n.clone()], &bad, &limits()).unwrap();
        let lender = cert.actors.iter().find(|d| d.actor == a("L")).unwrap();
        assert_eq!(lender.root_gain_fen, q(0));
        assert_eq!(lender.max_subgame_gain_fen, q(20));
        let mut lower = n.clone();
        lower.mark_fen = q(80);
        let lower_solved = solve_eb_trust_margin_game_v13(&c, &s, &[lower.clone()]).unwrap();
        assert_eq!(
            lower_solved.values_fen[&a("H")],
            ExactValueV11::new(10000, 1).unwrap()
        );
        assert_eq!(
            lower_solved.values_fen[&a("S")],
            ExactValueV11::new(10690, 1).unwrap()
        );
        assert_eq!(
            verify_eb_trust_margin_deviation_v13(&c, &s, &[lower], &lower_solved.policy, &limits())
                .unwrap()
                .epsilon_equilibrium,
            Some(true)
        );
        let mut budget = limits();
        budget.max_histories = 1;
        assert!(
            verify_eb_trust_margin_deviation_v13(&c, &s, &[n], &solved.policy, &budget)
                .unwrap()
                .epsilon_equilibrium
                .is_none()
        );
    }

    #[test]
    fn value_cure_cannot_replace_deliverable_stock_and_clocks_stay_distinct() {
        let mut c = fixture();
        c.tranches[0].exchange_price_fen = q(80);
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let n = node(3);
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &n,
            &[
                (
                    a("S"),
                    EbTrustActionV13::RequestFacility {
                        facility_id: "facility".into(),
                    },
                ),
                (
                    a("L"),
                    EbTrustActionV13::AcceptFacility {
                        facility_id: "facility".into(),
                        accept: true,
                    },
                ),
            ],
        )
        .unwrap();
        assert_eq!((t.deliverable_shares, t.required_shares), (100, 125));
        assert_eq!(t.value_coverage_fen, t.required_value_fen);
        assert_eq!(t.state.calls[0].status, EbTrustCallStatusV13::Open);
        let mut bad = t.state.clone();
        bad.lender_debt_fen.clear();
        assert!(advance_eb_trust_margin_state_v13(&c, &bad, &node(6), &[]).is_err());
        bad = t.state.clone();
        bad.lots[0].perfected_at = Some(at(3));
        assert!(advance_eb_trust_margin_state_v13(&c, &bad, &node(6), &[]).is_err());
        let mut later = node(7);
        later.observe = false;
        let expired = advance_eb_trust_margin_state_v13(&c, &t.state, &later, &[]).unwrap();
        assert_eq!(
            expired.state.calls[0].status,
            EbTrustCallStatusV13::Defaulted
        );
        assert!(
            advance_eb_trust_margin_state_v13(
                &c,
                &expired.state,
                &node(8),
                &[(a("S"), EbTrustActionV13::PostCash { amount_fen: 1 })],
            )
            .is_err()
        );
    }

    #[test]
    fn put_precedes_exchange_and_custody_without_double_retirement() {
        let c = fixture();
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &node(3),
            &[
                (
                    a("H"),
                    election(EbTrustElectionKindV13::Exchange, "exchange-first", 3),
                ),
                (
                    a("H"),
                    election(EbTrustElectionKindV13::Put, "put-second", 3),
                ),
                (
                    a("H"),
                    EbTrustActionV13::CustodyTransfer {
                        tranche_id: "eb".into(),
                        to: a("L"),
                    },
                ),
            ],
        )
        .unwrap();
        assert_eq!(t.state.debts["eb"].retired_cash, 1);
        assert_eq!(t.state.debts["eb"].retired_exchange, 0);
        assert_eq!(
            t.state.elections[0].status,
            EbTrustElectionStatusV13::Failed
        );
        assert_eq!(t.state.cash[&a("H")], 10000);
        let mut bad = t.state;
        bad.debts.get_mut("eb").unwrap().retired_exchange += 1;
        assert!(advance_eb_trust_margin_state_v13(&c, &bad, &node(6), &[]).is_err());
    }

    #[test]
    fn trust_scope_and_exact_overlap_promotion_share_the_v10_core() {
        let mut c = fixture();
        let order = |id: &str, scope, status| EbJudicialOrderV10 {
            order_id: id.into(),
            claim_id: "court".into(),
            registered_at: at(3),
            scope: vec![scope],
            requested_shares: 60,
            initial_status: status,
            expiry: EbFreezeExpiryV10::Never,
            freezes_fruits: false,
        };
        let first = order("first", p(0, 60), EbOrderStatusV10::EffectiveFreeze);
        let mut second = order(
            "second",
            p(40, 80),
            EbOrderStatusV10::Waiting { queue_order: 2 },
        );
        second.requested_shares = 40;
        c.authorities = vec![EbTrustAuthorityV13 {
            authority_id: "issue".into(),
            at: at(3),
            property: vec![p(0, 80)],
            statutory_trust_exception: false,
            court_claim_ids: BTreeSet::from(["court".into()]),
            events: vec![
                EbJudicialLegalEventV10::Issue(first),
                EbJudicialLegalEventV10::Issue(second),
            ],
        }];
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let mut n = node(3);
        n.authority_ids = vec!["issue".into()];
        assert!(advance_eb_trust_margin_state_v13(&c, &s, &n, &[]).is_err());
        c.authorities[0].statutory_trust_exception = true;
        let t = advance_eb_trust_margin_state_v13(&c, &s, &n, &[]).unwrap();
        assert_eq!(t.deliverable_shares, 20);
        assert!(
            t.state
                .registry
                .activations
                .iter()
                .any(|a| a.order_id == "second"
                    && a.property == p(60, 80)
                    && matches!(a.status, EbOrderStatusV10::EffectiveFreeze))
        );
        c.authorities.push(EbTrustAuthorityV13 {
            authority_id: "release".into(),
            at: at(6),
            property: vec![p(0, 50)],
            statutory_trust_exception: true,
            court_claim_ids: BTreeSet::from(["court".into()]),
            events: vec![EbJudicialLegalEventV10::Release {
                order_id: "first".into(),
                scope: vec![p(0, 50)],
            }],
        });
        let mut n = node(6);
        n.authority_ids = vec!["release".into()];
        let u = advance_eb_trust_margin_state_v13(&c, &t.state, &n, &[]).unwrap();
        assert!(
            u.state
                .registry
                .activations
                .iter()
                .any(|a| a.order_id == "second"
                    && a.property == p(40, 50)
                    && matches!(a.status, EbOrderStatusV10::EffectiveFreeze))
        );
        assert_eq!(u.physical_share_residual, 0);
        let mut n = node(7);
        n.authority_ids = vec!["release".into()];
        assert!(advance_eb_trust_margin_state_v13(&c, &u.state, &n, &[]).is_err());
        let mut c = fixture();
        let mut excess = order("own", p(100, 120), EbOrderStatusV10::EffectiveFreeze);
        excess.requested_shares = 20;
        c.authorities = vec![EbTrustAuthorityV13 {
            authority_id: "excess".into(),
            at: at(3),
            property: vec![p(100, 120)],
            statutory_trust_exception: false,
            court_claim_ids: BTreeSet::from(["court".into()]),
            events: vec![EbJudicialLegalEventV10::Issue(excess)],
        }];
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let mut n = node(3);
        n.authority_ids = vec!["excess".into()];
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &n,
            &[(a("H"), election(EbTrustElectionKindV13::Exchange, "e", 3))],
        )
        .unwrap();
        assert_eq!(t.state.debts["eb"].retired_exchange, 1);
    }

    #[test]
    fn dividend_record_entitlement_survives_exchange_and_all_source_cash_closes() {
        for rule in [
            EbGameDividendRule::FullPassThrough,
            EbGameDividendRule::EscrowRetention,
            EbGameDividendRule::ConversionPriceAdjust,
            EbGameDividendRule::CumulativeExcess {
                threshold_minor_units_per_share: 1,
            },
        ] {
            let mut c = fixture();
            c.dividends = vec![EbTrustDividendTermsV13 {
                event_id: "div".into(),
                record_at: at(3),
                ex_at: at(3),
                pay_at: at(6),
                gross_per_share_fen: 2,
                tax_per_share_fen: 0,
                record_beneficiaries: vec![],
                rule: rule.clone(),
            }];
            c.opening_cash.insert(a("trust"), 1000);
            let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
            let t = advance_eb_trust_margin_state_v13(
                &c,
                &s,
                &node(3),
                &[
                    (
                        a("S"),
                        EbTrustActionV13::PostShares {
                            topup_id: "16".into(),
                        },
                    ),
                    (
                        a("H"),
                        election(EbTrustElectionKindV13::Exchange, "exchange", 3),
                    ),
                ],
            )
            .unwrap();
            let before = t.state.cash[&a("H")];
            let u = advance_eb_trust_margin_state_v13(&c, &t.state, &node(6), &[]).unwrap();
            assert!(u.state.dividend_claims.iter().all(|c| c.paid));
            assert_eq!(u.state.cash[&a("payer")], 9760);
            match rule {
                EbGameDividendRule::FullPassThrough => {
                    assert_eq!(u.state.cash[&a("H")] - before, 200)
                }
                EbGameDividendRule::CumulativeExcess { .. } => {
                    assert_eq!(u.state.cash[&a("H")] - before, 100)
                }
                _ => assert_eq!(u.state.cash[&a("H")] - before, 0),
            }
            let again = advance_eb_trust_margin_state_v13(&c, &u.state, &node(7), &[]).unwrap();
            assert_eq!(again.state.cash, u.state.cash);
            assert_eq!(again.dividend_residual_fen, 0);
        }
    }

    #[test]
    fn equal_rank_default_uses_stable_id_fractional_allocation() {
        let mut c = fixture();
        c.tranches[0].holdings = BTreeMap::from([(a("H"), 1), (a("L"), 1)]);
        c.trades[0].total_fen = 10001;
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &node(3),
            &[(a("S"), EbTrustActionV13::DeclareDefault)],
        )
        .unwrap();
        assert_eq!(t.state.cash[&a("H")], 5001);
        assert_eq!(t.state.cash[&a("L")] - 2000, 5000);
        assert_eq!(t.state.debts["eb"].discharged_fen, q(9999));
        assert_eq!(t.claim_residual_fen.numerator, 0);
    }

    #[test]
    fn provisional_delivery_cancellation_and_checkpoint_completeness() {
        let c = fixture();
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let n = node(3);
        let pending = EbTrustActionV13::Elect {
            election_id: "pending".into(),
            tranche_id: "eb".into(),
            kind: EbTrustElectionKindV13::Exchange,
            units: 1,
            settle_at: at(7),
        };
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &n,
            &[
                (
                    a("S"),
                    EbTrustActionV13::PostShares {
                        topup_id: "16".into(),
                    },
                ),
                (a("H"), pending),
            ],
        )
        .unwrap();
        assert_eq!(
            t.state.elections[0].status,
            EbTrustElectionStatusV13::Reserved
        );
        assert_eq!(eb10_count(&t.state.elections[0].reserved).unwrap(), 100);
        assert_eq!(t.state.debts["eb"].retired_exchange, 0);
        let u = advance_eb_trust_margin_state_v13(
            &c,
            &t.state,
            &node(6),
            &[(
                a("H"),
                EbTrustActionV13::CancelElection {
                    election_id: "pending".into(),
                },
            )],
        )
        .unwrap();
        assert!(u.state.elections[0].reserved.is_empty());
        assert_eq!(u.state.debts["eb"].holdings[&a("H")], 1);
        let done = advance_eb_trust_margin_state_v13(&c, &t.state, &node(7), &[]).unwrap();
        assert_eq!(done.state.debts["eb"].retired_exchange, 1);
        let mut broken = t.state.clone();
        broken.elections[0].reserved.clear();
        assert!(advance_eb_trust_margin_state_v13(&c, &broken, &node(6), &[]).is_err());
        let mut c = fixture();
        c.dividends = vec![EbTrustDividendTermsV13 {
            event_id: "d".into(),
            record_at: at(3),
            ex_at: at(3),
            pay_at: at(6),
            gross_per_share_fen: 1,
            tax_per_share_fen: 0,
            record_beneficiaries: vec![],
            rule: EbGameDividendRule::EscrowRetention,
        }];
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let mut t = advance_eb_trust_margin_state_v13(&c, &s, &node(3), &[])
            .unwrap()
            .state;
        t.dividend_claims.pop();
        assert!(advance_eb_trust_margin_state_v13(&c, &t, &node(6), &[]).is_err());
    }

    #[test]
    fn role_aliases_zero_probability_and_exact_epsilon_boundary() {
        let mut c = fixture();
        c.tranches[0].holdings = BTreeMap::from([(a("S"), 1)]);
        c.facilities[0].lender = a("S");
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &node(3),
            &[
                (
                    a("S"),
                    EbTrustActionV13::PostShares {
                        topup_id: "16".into(),
                    },
                ),
                (
                    a("S"),
                    election(EbTrustElectionKindV13::Exchange, "self", 3),
                ),
            ],
        )
        .unwrap();
        let nodes = [node(3)];
        let values = eb_trust_terminal(&c, &s, &nodes, &t.state, 0).unwrap();
        assert_eq!(values[&a("S")], ExactValueV11::new(21690, 1).unwrap());
        let mut c = fixture();
        c.maintenance.trigger = q(1);
        c.maintenance.target = q(1);
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let mut root = node(2);
        root.observe = false;
        root.successors = vec![
            ExactEdgeV11 {
                child: 1,
                probability: q(0),
                discount: q(1),
            },
            ExactEdgeV11 {
                child: 2,
                probability: q(1),
                discount: q(1),
            },
        ];
        let mut poison = node(3);
        poison.cash_open = false;
        poison.require_closed = true;
        let mut choice = node(3);
        choice.require_closed = true;
        choice.stages = vec![EbTrustStageV13 {
            actor: a("H"),
            actions: vec![
                (
                    "exchange".into(),
                    election(EbTrustElectionKindV13::Exchange, "e", 3),
                ),
                ("put".into(), election(EbTrustElectionKindV13::Put, "p", 3)),
            ],
        }];
        let nodes = [root, poison, choice];
        let solved = solve_eb_trust_margin_game_v13(&c, &s, &nodes).unwrap();
        let mut bad = solved.policy.clone();
        for x in bad.choices.values_mut() {
            *x = "put".into();
        }
        let mut l = limits();
        l.epsilon_fen = q(3000);
        let cert = verify_eb_trust_margin_deviation_v13(&c, &s, &nodes, &bad, &l).unwrap();
        assert_eq!(cert.epsilon_equilibrium, Some(true));
        assert_eq!(
            cert.actors
                .iter()
                .find(|d| d.actor == a("H"))
                .unwrap()
                .root_gain_fen,
            q(3000)
        );
        l.epsilon_fen = q(2999);
        assert_eq!(
            verify_eb_trust_margin_deviation_v13(&c, &s, &nodes, &bad, &l)
                .unwrap()
                .epsilon_equilibrium,
            Some(false)
        );
    }

    #[test]
    fn multi_holder_dividends_use_resolved_record_slices() {
        let mut c = fixture();
        c.tranches[0].holdings = BTreeMap::from([(a("H"), 1), (a("L"), 1)]);
        c.dividends = vec![EbTrustDividendTermsV13 {
            event_id: "split".into(),
            record_at: at(3),
            ex_at: at(3),
            pay_at: at(6),
            gross_per_share_fen: 2,
            tax_per_share_fen: 0,
            record_beneficiaries: vec![(p(0, 50), a("H")), (p(50, 100), a("L"))],
            rule: EbGameDividendRule::FullPassThrough,
        }];
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let t = advance_eb_trust_margin_state_v13(&c, &s, &node(3), &[]).unwrap();
        let paid = advance_eb_trust_margin_state_v13(&c, &t.state, &node(6), &[]).unwrap();
        assert_eq!(paid.state.cash[&a("H")], 100);
        assert_eq!(paid.state.cash[&a("L")], 2100);
        assert_eq!(paid.state.cash[&a("payer")], 9760);
    }
}

mod eb_rolling_panel {
    use ccb::__internal_test_hooks::{
        eb_rolling_panel_objective, evaluate_eb_rolling_panel_with_work,
    };

    use super::*;

    #[test]
    fn rejected_trials_and_failed_oas_retain_panel_work() {
        let (contract, market, model, mut delivery, frozen) = eb_fixture();
        delivery.issuer_default =
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 };
        let collateral = eb_rolling_collateral_terms();
        let numerics = EbRollingPledgePideConfig {
            rolling: CbRollingDeliveryPideConfig {
                pide: JumpAfvPideConfig {
                    afv: AfvPdeConfig {
                        spot_nodes: 3,
                        time_steps: 1,
                        smoothing_width: 0.0,
                        future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                positive_spot_bounds: (1.0, 200.0),
                volatility_cap: 0.5,
                subgrid: CbRollingSubgrid::CellAverage,
            },
            poisson_tail_tolerance: 1e-8,
            max_uniformization_terms: 64,
            max_collateral_states: 2,
        };
        let clauses = DeliveryClauseConfig::default();
        let spreads = DeliverySpreads {
            include_pending_share_oas: true,
            ..Default::default()
        };
        let loadings = [EbRollingPanelLoading {
            column: 0,
            parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::LiquidityOas,
            )),
            coefficient: 1.0,
        }];
        let mut rows = [EbRollingPanelRow {
            row_id: "rejected-work",
            contract: &contract,
            market: &market,
            model: &model,
            delivery: &delivery,
            collateral: &collateral,
            clauses: &clauses,
            future_sessions: &[],
            spreads,
            numerics: &numerics,
            instrument: EbRollingPanelInstrument::Bond(EbRollingPledgeClaim::FrozenDelivery {
                delivery: &frozen,
                state: EbNameState::BothAlive,
                segregated_shares_at_election: 0.2,
            }),
            quote: DeliveryFitQuote::CashPerPosition {
                target: 0.0,
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        }];
        let mut config = EbRollingPanelFitConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                initial_shifts: vec![-2.0],
                bounds: vec![(-2.0, 2.0)],
                initial_damping: 1e-12,
                max_iterations: 1,
                ..Default::default()
            },
            transforms: vec![EbRollingPanelTransform::LogAbove { floor: 0.0 }],
            quote_risk_method: EbRollingPanelRiskMethod::ExactSquareIft,
            quote_tolerance: 1e-8,
            inverse_backward_tolerance: 1e-8,
            max_rows: 1,
            max_total_work: 10_000,
        };
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let target = evaluate_eb_rolling_panel(&panel, &[1.0])
            .unwrap()
            .native_quotes[0];
        rows[0].quote = DeliveryFitQuote::CashPerPosition {
            target,
            weight: 1.0,
            scale: 1.0,
        };
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let mut initial_work = [0, 0];
        let initial_objective =
            eb_rolling_panel_objective(&panel, &[-2.0], &mut initial_work).unwrap();
        let mut rejected_work = [0, 0];
        let rejected_objective =
            eb_rolling_panel_objective(&panel, &[2.0], &mut rejected_work).unwrap();
        assert!(rejected_objective > initial_objective);
        assert_eq!(initial_work, rejected_work);
        assert!(initial_work[0] > 0 && initial_work[1] > 0);

        // The first Newton trial overshoots; damping must spend more than one trial.
        let fit = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap().fit;
        assert_eq!(fit.iterations, 1);
        assert!(fit.primal_rollbacks > 2 * initial_work[0]);
        assert!(fit.transport_steps > 2 * initial_work[1]);
        let total = fit.primal_rollbacks + fit.transport_steps;
        config.max_total_work = total;
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let capped = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap().fit;
        assert_eq!(capped.primal_rollbacks, fit.primal_rollbacks);
        assert_eq!(capped.transport_steps, fit.transport_steps);
        config.max_total_work = 2 * initial_work.iter().sum::<usize>();
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        assert!(matches!(
            calibrate_eb_rolling_pledge_panel_joint(&panel),
            Err(CcbError::ResourceLimit(message)) if message == "rolling panel work budget"
        ));

        let reference = EbRollingPanelOasReference {
            market: &market,
            model: &model,
            delivery: &delivery,
            collateral: &collateral,
            clauses: &clauses,
            future_sessions: &[],
            spreads,
            bracket: (-0.01, 0.01),
        };
        rows[0].oas_reference = Some(&reference);
        rows[0].quote = DeliveryFitQuote::Bond {
            quote: CalibrationQuote {
                target: 0.0,
                bid: None,
                ask: None,
                weight: 1.0,
                convention: QuoteConvention::Oas,
                stale: false,
                limit_hit: false,
            },
            scale: 1.0,
        };
        // Each failed bracket spends the row solve and both reference endpoints.
        config.max_total_work = 6 * initial_work.iter().sum::<usize>();
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let mut work = [0, 0];
        for attempts in 1..=2 {
            assert!(matches!(
                evaluate_eb_rolling_panel_with_work(&panel, &[0.1], &mut work),
                Err(CcbError::InvalidInput(message))
                    if message == "rolling OAS quote outside reference bracket"
            ));
            assert_eq!(work, initial_work.map(|n| 3 * attempts * n));
        }
        let spent = work;
        assert!(matches!(
            evaluate_eb_rolling_panel_with_work(&panel, &[0.1], &mut work),
            Err(CcbError::ResourceLimit(message)) if message == "rolling panel work budget"
        ));
        assert_eq!(work, spent);
    }
}

mod pide {
    use ccb::__internal_test_hooks::{
        charge_pide_work, eb_price_measured_work, pide_eval_pending_basis_bridge,
        pide_raw_covariance_factor, pide_raw_moment_row, with_pide_work,
    };
    use ql_ad::{Dual, Real};

    use super::*;

    fn jc(x: f64) -> Dual<32> {
        Dual::from_value(x)
    }

    #[test]
    fn raw_cholesky_and_moving_support_tangents_include_every_moment() {
        let n = AhRawAfxNumerics {
            normal_quadrature_order: 5,
            ..Default::default()
        };
        for rank in 0..=3 {
            let sig = [
                if rank > 0 { 0.2 } else { 0.0 },
                if rank > 1 { 0.2 } else { 0.0 },
                if rank > 2 { 0.2 } else { 0.0 },
            ];
            let cov = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let mut c = jc(if i == j { sig[i] * sig[j] * 0.07 } else { 0.0 });
                    if i == 0 && j == 1 || i == 1 && j == 0 {
                        c.d[0] = sig[i] * sig[j] * 0.07;
                    }
                    c
                })
            });
            let (factor, bad) = pide_raw_covariance_factor(cov).unwrap();
            assert_eq!(factor.len(), rank);
            assert!(!bad[0]);
            let (nodes, residual) =
                pide_raw_moment_row([jc(0.03), jc(0.01), jc(0.02)], cov, 0.07, &n).unwrap();
            assert!(residual < 1e-11);
            let mass = nodes.iter().fold(jc(0.0), |s, (_, p)| s + *p);
            assert!((mass.val - 1.0).abs() < 1e-12);
            assert!(mass.d[0].abs() < 1e-10);
            if rank == 3 {
                let value = |nodes: &[([Dual<32>; 3], Dual<32>)]| {
                    nodes.iter().fold(jc(0.0), |s, (m, p)| {
                        s + *p * (m[0] * m[1] - 1.01).max_val(jc(0.0))
                    })
                };
                let actual = value(&nodes);
                let h = 1e-5;
                let mut up = cov;
                let mut down = cov;
                up[0][1].val += h * 0.04 * 0.07;
                up[1][0] = up[0][1];
                down[0][1].val -= h * 0.04 * 0.07;
                down[1][0] = down[0][1];
                let up_nodes = pide_raw_moment_row([jc(0.03), jc(0.01), jc(0.02)], up, 0.07, &n)
                    .unwrap()
                    .0;
                let down_nodes =
                    pide_raw_moment_row([jc(0.03), jc(0.01), jc(0.02)], down, 0.07, &n)
                        .unwrap()
                        .0;
                let fd = (value(&up_nodes).val - value(&down_nodes).val) / (2.0 * h);
                assert!((actual.d[0] - fd).abs() < 1e-7, "{} vs {fd}", actual.d[0]);
            }
        }
        let mut covariance = [[jc(0.0); 3]; 3];
        covariance[0][0] = jc(0.04);
        covariance[1][1].d[0] = 1.0;
        assert!(pide_raw_covariance_factor(covariance).unwrap().1[0]);
        covariance[1][1].val = -0.01;
        assert!(pide_raw_covariance_factor(covariance).is_err());
    }

    #[test]
    fn bridge_queries_reject_negative_and_upper_out_of_domain() {
        let eval = |spot| {
            pide_eval_pending_basis_bridge(
                vec![0.0, 1.0, 2.0],
                vec![0.0, 1.0, 2.0],
                vec![0.0; 3],
                vec![1.0; 3],
                vec![0.0; 3],
                spot,
            )
        };
        assert!(eval(-0.01).is_err());
        assert!(eval(2.01).is_err());
        assert!(eval(f64::NAN).is_err());
        assert_eq!(eval(0.0).unwrap()[0], 0.0);
    }

    #[test]
    fn work_sink_retains_failed_steps_enforces_both_limits_and_restores_scope() {
        let mut work = [0, 0];
        let result: Result<(), CbPricingError> =
            with_pide_work(&mut work, [3, 20], 23, "test work budget", || {
                charge_pide_work(1, 7)?;
                charge_pide_work(1, 5)?;
                Err(CbPricingError::InvalidRequest("partial row".into()))
            });
        assert!(matches!(result, Err(CbPricingError::InvalidRequest(_))));
        assert_eq!(work, [2, 12]);
        for (limits, total, next) in [
            ([2, 20], 23, (1, 0)),
            ([3, 12], 23, (0, 1)),
            ([3, 20], 14, (0, 1)),
        ] {
            let result = with_pide_work(&mut work, limits, total, "test work budget", || {
                // Even a root finder swallowing the error cannot discard the budget failure.
                let _ = charge_pide_work(next.0, next.1);
                Ok(())
            });
            assert!(matches!(result, Err(CbPricingError::ResourceLimit(_))));
            assert_eq!(work, [2, 12]);
        }
        assert!(charge_pide_work(usize::MAX, usize::MAX).is_ok());
        with_pide_work(&mut work, [3, 20], 23, "test work budget", || {
            charge_pide_work(1, 8)
        })
        .unwrap();
        assert_eq!(work, [3, 20]);
    }

    #[test]
    fn eb_refinement_and_failed_internal_transport_retain_panel_work() {
        let (contract, market, model, policy, delivery) = eb_fixture();
        let numerics = EbTwoNamePideConfig {
            spot_nodes: 3,
            time_steps_per_year: 8,
            ..Default::default()
        };
        let price = |n: &EbTwoNamePideConfig| {
            price_eb_two_name_jump_delivery_with_tangents(
                &contract,
                &market,
                &model,
                EbTwoNameClaim::FrozenDelivery {
                    delivery: &delivery,
                    state: EbNameState::BothAlive,
                },
                &policy,
                &DeliveryClauseConfig::default(),
                DeliverySpreads::default(),
                n,
                &EbTwoNameTangentRequest { parameters: &[] },
            )
        };
        let mut coarse_work = [0, 0];
        let coarse = with_pide_work(
            &mut coarse_work,
            [u64::MAX; 2],
            u64::MAX,
            "test work budget",
            || price(&numerics),
        )
        .unwrap();
        let fine_numerics = EbTwoNamePideConfig {
            spot_nodes: 2 * numerics.spot_nodes - 1,
            time_steps_per_year: 2 * numerics.time_steps_per_year,
            ..numerics.clone()
        };
        let mut fine_work = [0, 0];
        let fine = with_pide_work(
            &mut fine_work,
            [u64::MAX; 2],
            u64::MAX,
            "test work budget",
            || price(&fine_numerics),
        )
        .unwrap();
        assert_eq!(coarse_work[0], 1);
        assert_eq!(fine_work[0], 1);
        assert_eq!(coarse_work[1], coarse.transport_steps as u64);
        assert_eq!(fine_work[1], fine.transport_steps as u64);
        let mut checked = EbTwoNamePideConfig {
            validate_refinement: true,
            ..numerics.clone()
        };
        let mut checked_work = [0, 0];
        let report = with_pide_work(
            &mut checked_work,
            [u64::MAX; 2],
            u64::MAX,
            "test work budget",
            || price(&checked),
        )
        .unwrap();
        assert_eq!(checked_work, [2, coarse_work[1] + fine_work[1]]);
        assert_eq!(report.dirty_value, coarse.dirty_value);
        assert_eq!(
            report.refinement_price_change,
            Some(fine.dirty_value - coarse.dirty_value)
        );

        let coarse_uniformization_work = eb_price_measured_work(
            &contract,
            &market,
            &model,
            EbTwoNameClaim::FrozenDelivery {
                delivery: &delivery,
                state: EbNameState::BothAlive,
            },
            &policy,
            &DeliveryClauseConfig::default(),
            DeliverySpreads::default(),
            &numerics,
            &EbTwoNameTangentRequest { parameters: &[] },
        )
        .unwrap();
        // The coarse solve succeeds; the refinement fails after real transport.
        checked.max_transport_work = coarse_uniformization_work;
        let mut partial = [0, 0];
        assert!(matches!(
            with_pide_work(
                &mut partial,
                [u64::MAX; 2],
                u64::MAX,
                "test work budget",
                || price(&checked),
            ),
            Err(CbPricingError::ResourceLimit(_))
        ));
        assert_eq!(partial[0], 2);
        assert!(partial[1] > coarse_work[1] && partial[1] < checked_work[1]);

        let broken = EbTwoNamePideConfig {
            max_uniformization_terms: 1,
            ..numerics
        };
        let before = partial;
        assert!(matches!(
            with_pide_work(
                &mut partial,
                [u64::MAX; 2],
                u64::MAX,
                "test work budget",
                || price(&broken),
            ),
            Err(CbPricingError::Solver(_))
        ));
        assert_eq!(partial[0], before[0] + 1);
        assert!(partial[1] > before[1]);
        let mut capped = [0, 0];
        assert!(matches!(
            with_pide_work(
                &mut capped,
                [1, u64::MAX],
                u64::MAX,
                "test work budget",
                || price(&checked),
            ),
            Err(CbPricingError::ResourceLimit(message)) if message == "test work budget"
        ));
        assert_eq!(capped, coarse_work);

        let collateral = eb_rolling_collateral_terms();
        let panel_numerics = EbRollingPledgePideConfig {
            rolling: CbRollingDeliveryPideConfig {
                pide: JumpAfvPideConfig::default(),
                positive_spot_bounds: (1.0, 200.0),
                volatility_cap: 0.5,
                subgrid: CbRollingSubgrid::CellAverage,
            },
            poisson_tail_tolerance: 1e-8,
            max_uniformization_terms: 16,
            max_collateral_states: 2,
        };
        let loadings = [EbRollingPanelLoading {
            column: 0,
            parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::CommonIntensityPillar(0),
            )),
            coefficient: 1.0,
        }];
        let rows = [EbRollingPanelRow {
            row_id: "refinement-budget",
            contract: &contract,
            market: &market,
            model: &model,
            delivery: &policy,
            collateral: &collateral,
            clauses: &DeliveryClauseConfig::default(),
            future_sessions: &[],
            spreads: DeliverySpreads::default(),
            numerics: &panel_numerics,
            instrument: EbRollingPanelInstrument::Anchor(EbTwoNameAnchor::Survival {
                name: EbCreditName::Issuer,
                time: 1.0,
            }),
            quote: DeliveryFitQuote::CashPerPosition {
                target: (-0.25_f64).exp(),
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        }];
        let mut config = EbRollingPanelFitConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                validate_refinement: true,
                bounds: vec![(-0.04, 0.1)],
                ..Default::default()
            },
            transforms: vec![],
            quote_risk_method: EbRollingPanelRiskMethod::ExactSquareIft,
            quote_tolerance: 1e-8,
            inverse_backward_tolerance: 1e-8,
            max_rows: 1,
            max_total_work: 1,
        };
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        assert!(matches!(
            calibrate_eb_rolling_pledge_panel_joint(&panel),
            Err(CbPricingError::ResourceLimit(message)) if message == "rolling panel work budget"
        ));
        config.max_total_work = 2;
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let fit = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap().fit;
        assert_eq!(fit.primal_rollbacks, 2);
        assert_eq!(fit.validation_rollbacks, 1);
        assert_eq!(fit.transport_steps, 0);
    }
}

mod governance {
    use ccb::__internal_test_hooks::{
        V11Game, V11Values, inst_action, v11_gain, v11_solve, v11_verify,
    };

    use super::*;

    struct CollectionGame {
        at: InstitutionalInstant,
    }

    impl V11Game for CollectionGame {
        type State = (bool, bool, i128);
        fn initial(&self) -> Self::State {
            (false, false, 0)
        }
        fn len(&self) -> usize {
            1
        }
        fn at(&self, _: usize) -> &InstitutionalInstant {
            &self.at
        }
        fn edges(&self, _: usize) -> &[ExactEdgeV11] {
            &[]
        }
        fn stages(&self, _: usize) -> usize {
            3
        }
        fn menu(&self, _: usize, k: usize) -> (&ActorIdV11, Vec<&str>) {
            static ACTOR: std::sync::LazyLock<ActorIdV11> =
                std::sync::LazyLock::new(|| ActorIdV11("combined-holder-controller-lender".into()));
            static OTHER: std::sync::LazyLock<ActorIdV11> =
                std::sync::LazyLock::new(|| ActorIdV11("opponent".into()));
            if k == 0 {
                (&ACTOR, vec!["initiate", "wait"])
            } else if k == 1 {
                (&ACTOR, vec!["collect", "pass"])
            } else {
                (&OTHER, vec!["allow", "refuse"])
            }
        }
        fn enter(&self, s: &Self::State, _: usize) -> Result<Self::State, CbPricingError> {
            Ok(*s)
        }
        fn action(
            &self,
            s: &Self::State,
            _: usize,
            k: usize,
            a: usize,
        ) -> Result<Self::State, CbPricingError> {
            let mut s = *s;
            match (k, a) {
                (0, 0) => {
                    s.0 = true;
                    s.2 -= 1;
                }
                (1, 0) => {
                    if !s.0 {
                        return Err(inst_action("no collection right"));
                    }
                    s.1 = true;
                }
                (2, 0) if s.1 => s.2 += 5,
                _ => {}
            }
            Ok(s)
        }
        fn finish(&self, s: &Self::State, _: usize) -> Result<Self::State, CbPricingError> {
            Ok(*s)
        }
        fn terminal(&self, s: &Self::State, _: usize) -> Result<V11Values, CbPricingError> {
            Ok(BTreeMap::from([
                (self.menu(0, 0).0.clone(), ExactValueV11::new(s.2, 1)?),
                (self.menu(0, 2).0.clone(), ExactValueV11::new(0, 1)?),
            ]))
        }
        fn actors(&self) -> Vec<ActorIdV11> {
            vec![self.menu(0, 0).0.clone(), self.menu(0, 2).0.clone()]
        }
    }

    #[test]
    fn whole_strategy_collects_five_after_one_fen_initiation_and_freezes_opponents() {
        let game = CollectionGame {
            at: InstitutionalInstant {
                date: Date::from_ymd(2024, 1, 8).unwrap(),
                phase: 0,
                sequence: 0,
            },
        };
        let mut limits = ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: 1000,
            max_action_evaluations: 1000,
            max_depth: 16,
        };
        let solved = v11_solve(&game, &limits, 2).unwrap();
        assert_eq!(
            solved.values_fen[game.menu(0, 0).0],
            ExactValueV11::new(4, 1).unwrap()
        );
        let mut profile = solved.policy;
        for (key, action) in &mut profile.choices {
            if key.stage == 0 {
                *action = "wait".into();
            } else if key.stage == 1 {
                *action = "pass".into();
            }
        }
        let root = v11_verify(&game, &limits, 2, &profile).unwrap();
        let actor = &root.actors[0];
        assert_eq!(actor.incumbent_root_fen, ExactValueV11::new(0, 1).unwrap());
        assert_eq!(actor.root_gain_fen, ExactRatio::integer(4));
        assert_eq!(actor.changed_strategy.choices.len(), 2);
        assert_eq!(root.epsilon_equilibrium, Some(false));
        limits.scope = CertificateScopeV11::RootAndEveryFeasibleSubgame;
        assert_eq!(
            v11_verify(&game, &limits, 2, &profile).unwrap().actors[0].max_subgame_gain_fen,
            ExactRatio::integer(5)
        );
        for (key, action) in &mut profile.choices {
            if key.stage == 2 {
                *action = "refuse".into();
            }
        }
        limits.scope = CertificateScopeV11::Root;
        assert_eq!(
            v11_verify(&game, &limits, 2, &profile).unwrap().actors[0].root_gain_fen,
            ExactRatio::integer(0)
        );
        limits.max_action_evaluations = 1;
        assert_eq!(
            v11_verify(&game, &limits, 2, &profile)
                .unwrap()
                .epsilon_equilibrium,
            None
        );
    }

    #[test]
    fn unsigned_gain_need_not_fit_a_signed_numerator() {
        assert_eq!(
            v11_gain(
                &ExactValueV11::new(i128::MAX, 1).unwrap(),
                &ExactValueV11::new(i128::MIN, 1).unwrap(),
            )
            .unwrap(),
            ExactRatio::integer(u128::MAX)
        );
    }
}

mod afv {
    use ccb::__internal_test_hooks::{afv_add_heston_mixed_derivative, afv_dupire_variance_at};

    use super::*;

    #[test]
    fn mixed_covariance_is_exact_and_independent_of_row_order() {
        let grid: Vec<f64> = (0..7).map(|i| 0.01 * i as f64).collect();
        let x: Vec<f64> = (0..7).map(|i| 0.1 * i as f64).collect();
        let spots: Vec<f64> = x.iter().map(|x| 100.0 * x.exp()).collect();
        for rho in [-0.6, 0.6] {
            for jdcev in [
                None,
                Some(JdcevParams {
                    cev_exponent: -0.5,
                    reference_spot: 100.0,
                    ..Default::default()
                }),
            ] {
                let config = HestonCbConfig {
                    spot_vol_correlation_rho: rho,
                    vol_of_vol_xi: 0.3,
                    jdcev,
                    ..Default::default()
                };
                let original: Vec<Vec<f64>> = grid
                    .iter()
                    .map(|v| x.iter().map(|x| x * v).collect())
                    .collect();
                let mut forward = original.clone();
                afv_add_heston_mixed_derivative(&mut forward, &grid, &spots, &config, 0.02, 0.1);
                let mut reverse = original.iter().rev().cloned().collect::<Vec<_>>();
                let reversed_grid = grid.iter().rev().copied().collect::<Vec<_>>();
                afv_add_heston_mixed_derivative(
                    &mut reverse,
                    &reversed_grid,
                    &spots,
                    &config,
                    0.02,
                    0.1,
                );
                reverse.reverse();
                for j in 1..grid.len() - 1 {
                    for i in 1..x.len() - 1 {
                        let leverage = jdcev.map_or(1.0, |p| {
                            p.local_volatility(spots[i], grid[j].sqrt()) / grid[j].sqrt()
                        });
                        let expected = original[j][i] + 0.02 * rho * 0.3 * grid[j] * leverage;
                        assert!((forward[j][i] - expected).abs() < 1e-14);
                        assert!((forward[j][i] - reverse[j][i]).abs() < 1e-14);
                    }
                }
            }
        }
    }

    #[test]
    fn shifted_essvi_calendar_and_density_arbitrage_are_invalid_market_data() {
        let shifted_theta =
            |theta: f64, t: f64, shift: f64| ((theta / t).sqrt() + shift).max(1e-6).powi(2) * t;
        let theta1 = shifted_theta(0.04, 1.0, -0.02);
        let theta2 = shifted_theta(0.041, 2.0, -0.02);
        assert!(theta2 < theta1);
        let calendar = |t: f64, _: f64| Ok(theta1 + (t - 1.0) * (theta2 - theta1));
        assert!(matches!(
            afv_dupire_variance_at(&calendar, 1.5, 0.0),
            Err(CbPricingError::InvalidMarket(_))
        ));
        let theta = shifted_theta(0.04, 1.0, -0.19);
        let butterfly = |_: f64, k: f64| Ok(0.5 * (theta + (0.39 * k).hypot(theta)));
        assert!(matches!(
            afv_dupire_variance_at(&butterfly, 1.0, 0.001),
            Err(CbPricingError::InvalidMarket(_))
        ));
        for w in [0.0, -0.04, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                afv_dupire_variance_at(&|_, _| Ok(w), 1.0, 0.0),
                Err(CbPricingError::InvalidMarket(_))
            ));
        }
        assert_eq!(
            afv_dupire_variance_at(&|_, _| Ok(0.04), 1.0, 0.0).unwrap(),
            0.0
        );
        assert!(
            (afv_dupire_variance_at(&|t, _| Ok(0.04 * t), 1.0, 0.0).unwrap() - 0.04).abs() < 1e-12
        );
    }
}

mod eb_rolling_pledge {
    use ccb::__internal_test_hooks::{
        eb_rolling_pledge_layout_cells, eb_rolling_pledge_layout_index,
    };

    use super::*;

    #[test]
    fn checked_collateral_layout_preserves_name_and_cohort_order() {
        let (histories, levels, contexts, nodes) = (2, 3, 2, 5);
        let mut next = 0;
        for r in 0..2 {
            for h in 0..2 {
                for g in 0..3 {
                    for c in 0..2 {
                        for state in [
                            EbNameState::BothAlive,
                            EbNameState::IssuerDefaulted,
                            EbNameState::UnderlyingDefaulted,
                            EbNameState::BothDefaulted,
                        ] {
                            for j in 0..5 {
                                assert_eq!(
                                    eb_rolling_pledge_layout_index(
                                        histories, levels, contexts, nodes, r, h, g, c, state, j,
                                    ),
                                    next
                                );
                                next += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            eb_rolling_pledge_layout_cells(histories, levels, contexts, nodes, 2),
            Some(next)
        );
        assert_eq!(
            eb_rolling_pledge_layout_cells(histories, levels, contexts, nodes, usize::MAX),
            None
        );
    }
}

mod lsmc {
    use ccb::__internal_test_hooks::{lsmc_halton_normal, lsmc_halton_prime};
    use ql_math::PhiloxRng;

    use super::*;

    #[test]
    fn high_dimension_halton_spreads_short_antithetic_path_sets() {
        let rng = PhiloxRng::new(LsmcConfig::default().seed);
        assert_eq!(lsmc_halton_prime(242), 1531);
        let mut bins = [0usize; 8];
        let uniforms: Vec<_> = (0..128)
            .map(|path| {
                let u = ql_math::norm_cdf(lsmc_halton_normal(path, 242, &rng));
                bins[(u * 8.0) as usize] += 1;
                u
            })
            .collect();
        assert!(
            bins.iter().all(|count| (8..=24).contains(count)),
            "{bins:?}"
        );
        let mean = uniforms.iter().sum::<f64>() / 128.0;
        let variance = uniforms.iter().map(|u| (u - mean).powi(2)).sum::<f64>() / 128.0;
        assert!((mean - 0.5).abs() < 0.04);
        assert!((variance - 1.0 / 12.0).abs() < 0.02);
    }
}
