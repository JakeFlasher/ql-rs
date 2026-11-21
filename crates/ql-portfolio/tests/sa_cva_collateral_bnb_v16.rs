use ql_ad::Dual2;
use ql_portfolio::cb_ascot_xva::curve_quote_v14::*;
use ql_portfolio::*;
use ql_time::Date;
use ql_xva::sa_ccr_capital_v15::RegulatoryProfileV15;
use ql_xva::*;

type SaCvaEvaluatorFn<T> = fn(
    &PreparedSaCvaV16,
    SaCvaInputV16<'_, T>,
    &mut SaCvaWorkspaceV16<T>,
) -> Result<SaCvaTotalsV16<T>, SaCvaErrorV16>;
const _: fn(&SaCvaSpecV16) -> Result<PreparedSaCvaV16, SaCvaErrorV16> = prepare_sa_cva_v16;
const _: SaCvaEvaluatorFn<f64> = try_evaluate_sa_cva_v16::<f64>;
const _: SaCvaEvaluatorFn<Dual2<2>> = try_evaluate_sa_cva_v16::<Dual2<2>>;
const _: fn(RegulatoryProfileV15, BaCvaSectorV16, SaCvaQualityV16) -> f64 = ba_cva_risk_weight_v16;
const _: fn(&SaCvaIndexSpecV16) -> Result<SaCvaIndexMappingV16, SaCvaErrorV16> =
    resolve_sa_cva_index_mapping_v16;
const _: fn(
    CollateralProfileV16,
    &CollateralTermsV16,
) -> Result<CollateralHaircutsV16, SaCvaErrorV16> = supervisory_collateral_haircuts_v16;

fn factor() -> SaCvaFactorV16 {
    SaCvaFactorV16 {
        factor_id: "credit".into(),
        risk_class: SaCvaRiskClassV16::CounterpartyCredit,
        risk_type: SaCvaRiskTypeV16::Delta,
        unit: SaCvaUnitV16::CashPerAbsoluteMove,
        component: SaCvaComponentV16::Spread,
        currency: None,
        bucket: 2,
        sector: Some(3),
        quality: Some(SaCvaQualityV16::InvestmentGrade),
        tenor: SaCvaTenorV16::Y5,
        name_id: Some("bank".into()),
        legal_group_id: Some("bank".into()),
        index_series: None,
        qualified_index: false,
    }
}
fn term(c: f64, powers: Vec<(usize, i32)>) -> SaCvaAnalyticTermV16 {
    SaCvaAnalyticTermV16 {
        coefficient: c,
        powers,
    }
}
fn fixture() -> SaCvaCollateralBnbSpecV16<4> {
    let as_of = Date::from_ymd(2026, 1, 1).unwrap();
    let end = Date(as_of.0 + 365);
    let middle = Date(as_of.0 + 182);
    let coupons = vec![
        ConvertibleCurveCouponV14 {
            accrual_start: as_of,
            accrual_end: middle,
            payment_date: middle,
            accrual_fraction: 182.0 / 365.0,
        },
        ConvertibleCurveCouponV14 {
            accrual_start: middle,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: 183.0 / 365.0,
        },
    ];
    let ids: Vec<String> = ["ois", "cds", "spot", "vol"].map(String::from).to_vec();
    let calibration = ConvertibleCurveQuoteSpecV14 {
        as_of,
        currency: ccb::Currency::Other("CNH".into()),
        curves: vec![
            ConvertibleCurveBlockV14 {
                id: "discount".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![end],
            },
            ConvertibleCurveBlockV14 {
                id: "credit".into(),
                role: ConvertibleCurveRoleV14::Credit {
                    issuer_id: "bank".into(),
                    recovery: 0.4,
                    discount_curve: 0,
                },
                pillar_dates: vec![end],
            },
        ],
        quote_ids: ids.clone(),
        quote_units: vec![1.0; 4],
        slots: vec![
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::OisSwap {
                    discount_curve: 0,
                    start: as_of,
                    fixed: coupons.clone(),
                    floating: coupons.clone(),
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 1,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::ParCds {
                    credit_curve: 0,
                    step_in: as_of,
                    cash_settlement: as_of,
                    coupons,
                    accrued_rebate: 0.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Spot {
                equity_id: "equity".into(),
            },
            ConvertibleCurveQuoteSlotV14::Volatility {
                factor_id: "vol".into(),
                unit: BucketedVolQuoteUnitV14::DecimalLognormal,
            },
        ],
    };
    let set = |id: &str| SaCvaLegalSetV16 {
        id: id.into(),
        counterparty: "bank".into(),
        own_party: "desk".into(),
        currency: "CNH".into(),
        governing_agreement: "ISDA".into(),
        ccr_risk_weight: 0.2,
        ba_sector: BaCvaSectorV16::Financial,
        quality: SaCvaQualityV16::InvestmentGrade,
        maturity: 5.0,
        margined: true,
        mpor_years: 0.04,
        threshold: 0.0,
        mta: 0.0,
        nica: 0.0,
        collateral_cap: 10000.0,
    };
    let base = SaCvaUnitV16Model {
        id: "trade".into(),
        legal_set: "a".into(),
        lots: 2,
        face: 1000.0,
        maturity: 5.0,
        asset_class: SaCcrAssetClass::Fx {
            pair: "CNH/USD".into(),
        },
        is_long: true,
        option: None,
        mtm: SaCvaAnalyticValueV16::constant(100.0),
        accounting_cva: SaCvaAnalyticValueV16(vec![
            term(100.0, vec![(4, 1)]),
            term(-100.0, vec![(4, 1), (5, 1)]),
        ]),
        accounting_dva: SaCvaAnalyticValueV16::constant(0.3),
        sensitivities: vec![(
            "credit".into(),
            SaCvaAnalyticValueV16(vec![term(
                100.0 / 0.6,
                vec![(4, 1), (5, 1), (2, 1), (3, 2)],
            )]),
        )],
        market_rwa: SaCvaAnalyticValueV16::constant(2.0),
    };
    let mut units = vec![base.clone()];
    for i in 0..3 {
        let mut u = base.clone();
        u.id = format!("provider{i}");
        u.lots = 0;
        u.face = 100.0;
        u.mtm = SaCvaAnalyticValueV16::constant(1.0);
        u.accounting_cva = SaCvaAnalyticValueV16::constant(0.1);
        u.sensitivities = vec![];
        units.push(u);
    }
    let hedges = (0..3)
        .map(|i| SaCvaHedgeTradeV16 {
            trade_id: format!("hedge{i}"),
            provider_unit: format!("provider{i}"),
            sensitivities: if i < 2 {
                vec![("credit".into(), SaCvaAnalyticValueV16::constant(100.0))]
            } else {
                vec![]
            },
            execution_pv_per_lot: SaCvaAnalyticValueV16::constant(0.2),
            index: None,
        })
        .collect();
    let sa_hedges = (0..3)
        .map(|i| SaCvaHedgeV16 {
            trade_id: format!("hedge{i}"),
            kind: if i == 2 {
                SaCvaHedgeKindV16::MarketRisk
            } else if i == 1 {
                SaCvaHedgeKindV16::IndexCds
            } else {
                SaCvaHedgeKindV16::SingleNameCds
            },
            recognition: SaCvaHedgeRecognitionV16::EligibleExternalWhole,
            credit_designation: (i < 2).then_some(SaCvaRiskClassV16::CounterpartyCredit),
        })
        .collect();
    let assets = vec![SaCvaCollateralAssetV16 {
        id: "cash".into(),
        owner: "desk".into(),
        custodian: "custodian".into(),
        inventory: 150.0,
        encumbered: 0.0,
        segregated: false,
        reusable: true,
        nfra_annex7_eligible: true,
        eligible_sets: vec!["a".into(), "b".into()],
        terms: CollateralTermsV16 {
            kind: CollateralKindV16::Cash,
            treatment: CollateralTreatmentV16::Cash,
            collateral_currency: "CNH".into(),
            exposure_currency: "CNH".into(),
            residual_maturity_years: 0.0,
            remargin_interval_business_days: 1,
            minimum_holding_period_business_days: 10,
        },
        price_reporting: SaCvaAnalyticValueV16::constant(1.0),
        protection_method: SaCvaProtectionMethodV16::DerivativeMargin,
        protection_original_years: 5.0,
        protection_residual_years: 5.0,
        termination_years: None,
    }];
    SaCvaCollateralBnbSpecV16 {
        context: SaCvaCollateralContextV16 {
            as_of,
            scenario_tag: "Normal".into(),
            reporting_currency: "CNH".into(),
            parameter_version: SA_CVA_PARAMETER_VERSION_V16.into(),
            quotes: ids
                .into_iter()
                .zip([0.025, 0.012, 1.0, 0.25])
                .map(|(id, raw_value)| SaCvaQuoteCoordinateV16 {
                    id,
                    raw_value,
                    unit: 1.0,
                    display_bump: 1e-4,
                })
                .collect(),
            graph: SaCvaScheduledGraphV16 {
                calibration,
                bootstrap: ConvertibleCurveBootstrapConfigV14 {
                    coordinate_brackets: vec![],
                    root_coordinate_tolerance: 1e-10,
                    residual_tolerance: 1e-10,
                    max_iterations: 100,
                    max_scaled_condition: 1e10,
                },
                curve_currencies: vec!["CNH".into(); 2],
                states: (0..4)
                    .map(|coordinate| SaCvaStateNodeV16::Quote { coordinate })
                    .chain([
                        SaCvaStateNodeV16::Discount {
                            curve: 0,
                            years: 1.0,
                        },
                        SaCvaStateNodeV16::Survival {
                            curve: 0,
                            years: 1.0,
                        },
                    ])
                    .collect(),
            },
            sa_cva: SaCvaSpecV16::new("CNH", vec![factor()], sa_hedges),
            legal_sets: vec![set("a"), set("b")],
            units,
            hedges,
            assets,
            transformation: None,
            novation: Some(SaCvaNovationV16 {
                unit: "trade".into(),
                destination: "b".into(),
                consent: true,
                max_lots: 2,
                execution_pv_per_lot: SaCvaAnalyticValueV16::constant(-0.1),
            }),
            domain: SaCvaDecisionDomainV16 {
                single_name_lots: vec![0, 1],
                index_lots: vec![0, 1],
                market_lots: vec![0, 1],
                collateral_bundles: vec![
                    vec![],
                    vec![SaCvaCollateralAllocationV16 {
                        asset: "cash".into(),
                        legal_set: "a".into(),
                        units: 100.0,
                    }],
                ],
                upgrade_units: vec![],
                novation_lots: vec![0, 1],
            },
            economics: SaCvaEconomicsV16 {
                profile: RegulatoryProfileV15::BaselIII2023,
                collateral_profile: CollateralProfileV16::BaselIII2023,
                capital_ratio: 0.08,
                discounted_hurdle_annuity: 0.2,
                funding_annuity: 0.01,
                im_funding_annuity: 0.01,
                capital_cap: 1e9,
                im_cap: 1e9,
                im_model: CheckedSensitivityImModel::new(
                    vec![SensitivityImFactor {
                        id: "credit".into(),
                        risk_weight: 0.01,
                        concentration_threshold: Some(500.0),
                    }],
                    &[vec![1.0]],
                )
                .unwrap(),
                im_version: "checked sensitivity proxy v16".into(),
                unallocated_market_rwa: SaCvaAnalyticValueV16::constant(0.0),
                repriced_curvature: false,
            },
        },
    }
}
#[test]
fn all_prefixes_have_complete_bitwise_winner_parity() {
    let p = prepare_sa_cva_collateral_grid_v16(&fixture()).unwrap();
    for budget in 0..=p.cardinality() {
        let a = solve_sa_cva_collateral_exhaustive_v16(&p, budget).unwrap();
        let b = solve_sa_cva_collateral_bnb_v16(&p, budget).unwrap();
        let parity = compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
        assert!(parity.financial_bits_equal, "budget {budget}");
        assert_eq!(parity.parity_diff, 0.0);
        assert_eq!(b.priced_leaves + b.pruned_leaves, budget);
        assert_eq!(b.search_domain_lower_bound, a.search_domain_lower_bound);
    }
}
#[test]
fn box_bound_covers_every_interior_leaf() {
    let mut s = fixture();
    s.context.domain.novation_lots = vec![0, 1, 2];
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    let enclosure =
        enclose_sa_cva_collateral_box_v16(&p, [[0, 1], [0, 1], [0, 1], [0, 1], [0, 0], [0, 2]])
            .unwrap();
    for rank in 0..p.cardinality() {
        if let Some(w) = evaluate_sa_cva_collateral_decision_v16(&p, rank).unwrap() {
            if enclosure.endpoints().is_some() {
                assert!(enclosure.contains(w.outputs[14].val));
            }
            let singleton =
                enclose_sa_cva_collateral_box_v16(&p, w.decision.indices.map(|i| [i, i])).unwrap();
            assert!(singleton.contains(w.outputs[14].val));
        }
    }
}

#[test]
fn maturity_recognition_is_not_asset_tenor() {
    use SaCvaProtectionMethodV16::*;
    assert_eq!(
        collateral_protection_factor_v16(ComprehensiveSft, 5.0, 1.0, 5.0).unwrap() * 100.0,
        300.0 / 19.0
    );
    assert_eq!(
        collateral_protection_factor_v16(ComprehensiveSft, 0.5, 0.5, 0.5).unwrap(),
        1.0
    );
    assert_eq!(
        collateral_protection_factor_v16(Simple, 5.0, 1.0, 5.0).unwrap(),
        0.0
    );
    for t in [0.25f64.next_down(), 0.25] {
        assert_eq!(
            collateral_protection_factor_v16(ComprehensiveSft, 1.0, t, 5.0).unwrap(),
            0.0
        );
    }
    assert!(
        collateral_protection_factor_v16(ComprehensiveSft, 1.0, 0.25f64.next_up(), 5.0).unwrap()
            > 0.0
    );
    assert_eq!(
        collateral_protection_factor_v16(ComprehensiveSft, 1.0f64.next_down(), 0.5, 5.0).unwrap(),
        0.0
    );
}
#[test]
fn invalid_suffix_and_missing_derivative_order_reject_before_budget() {
    let mut s = fixture();
    s.context.domain.single_name_lots.push(i64::MIN);
    assert!(prepare_sa_cva_collateral_grid_v16(&s).is_err());
    let mut s = fixture();
    s.context.economics.repriced_curvature = true;
    assert_eq!(
        prepare_sa_cva_collateral_grid_v16(&s).unwrap_err(),
        SaCvaCollateralErrorV16::UnsupportedDerivativeOrder
    );
}
#[test]
fn source_report_rejects_false_proof_and_corrupt_legal_rows() {
    let p = prepare_sa_cva_collateral_grid_v16(&fixture()).unwrap();
    let mut r = solve_sa_cva_collateral_bnb_v16(&p, usize::MAX).unwrap();
    r.incumbent_enclosure = Some(SaCvaBoundV16::checked(0.0, 0.0).unwrap());
    assert!(r.validate().is_err());
    let mut r = solve_sa_cva_collateral_bnb_v16(&p, usize::MAX).unwrap();
    r.winner.as_mut().unwrap().legal_sets[0].pfe += 1.0;
    assert!(r.validate().is_err());
}
#[test]
fn winner_has_analytic_raw_quote_mixed_curvature() {
    let mut s = fixture();
    s.context.domain = SaCvaDecisionDomainV16::default();
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    let r = solve_sa_cva_collateral_exhaustive_v16(&p, 1).unwrap();
    let jet = r.winner.unwrap().outputs[0];
    assert!(jet.d2[0][1].abs() > 1e-4);
    let h = 1e-4;
    let mut value = |a: f64, b: f64| {
        s.context.quotes[0].raw_value = 0.025 + a;
        s.context.quotes[1].raw_value = 0.012 + b;
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        solve_sa_cva_collateral_exhaustive_v16(&p, 1)
            .unwrap()
            .winner
            .unwrap()
            .outputs[0]
            .val
    };
    let fd = (value(h, h) - value(h, -h) - value(-h, h) + value(-h, -h)) / (4.0 * h * h);
    assert!((fd - jet.d2[0][1]).abs() < 1e-3, "{fd} {}", jet.d2[0][1]);
}

#[test]
fn zero_norm_fallback_and_suffix_only_feasibility_do_not_prune() {
    let mut s = fixture();
    s.context.domain = SaCvaDecisionDomainV16 {
        collateral_bundles: vec![
            vec![SaCvaCollateralAllocationV16 {
                asset: "cash".into(),
                legal_set: "a".into(),
                units: 200.0,
            }],
            vec![],
        ],
        ..Default::default()
    };
    for u in &mut s.context.units {
        u.sensitivities.clear();
    }
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    let prefix = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
    assert_eq!(prefix.status, SaCvaCollateralSearchStatusV16::BudgetLimited);
    assert!(prefix.winner.is_none());
    let a = solve_sa_cva_collateral_exhaustive_v16(&p, 2).unwrap();
    let b = solve_sa_cva_collateral_bnb_v16(&p, 2).unwrap();
    assert_eq!(b.winner.as_ref().unwrap().decision.rank, 1);
    assert!(
        compare_sa_cva_collateral_reports_v16(&a, &b)
            .unwrap()
            .financial_bits_equal
    );
}
#[test]
fn signed_zero_financial_parity_is_not_numeric_difference() {
    let p = prepare_sa_cva_collateral_grid_v16(&fixture()).unwrap();
    let a = solve_sa_cva_collateral_exhaustive_v16(&p, 1).unwrap();
    let mut b = a.clone();
    let j = &mut b.winner.as_mut().unwrap().outputs[0];
    let index = j.d1.iter().position(|x| *x == 0.0).unwrap();
    j.d1[index] = -0.0;
    let parity = compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(!parity.financial_bits_equal);
}
#[test]
fn nfra_corporate_status_and_effective_termination_are_explicit() {
    let mut s = fixture();
    let a = &mut s.context.assets[0];
    a.nfra_annex7_eligible = false;
    a.terms.kind = CollateralKindV16::AaCorpBond;
    a.terms.treatment = CollateralTreatmentV16::OtherIssuerAa;
    s.context.economics.collateral_profile = CollateralProfileV16::NfraOrder4_2023;
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    let mut feasible = 0;
    for rank in 0..p.cardinality() {
        if let Some(w) = evaluate_sa_cva_collateral_decision_v16(&p, rank).unwrap() {
            assert_eq!(w.decision.indices[3], 0);
            feasible += 1;
        }
    }
    assert!(feasible > 0);
}

fn joint_fixture<const Q: usize>(choices: u32) -> SaCvaCollateralBnbSpecV16<Q> {
    let mut c = fixture().context;
    c.quotes = (0..Q)
        .map(|i| SaCvaQuoteCoordinateV16 {
            id: format!("q{i}"),
            raw_value: 1.0,
            unit: 1.0,
            display_bump: 1e-4,
        })
        .collect();
    c.graph.calibration.curves.clear();
    c.graph.calibration.quote_ids = c.quotes.iter().map(|q| q.id.clone()).collect();
    c.graph.calibration.quote_units = vec![1.0; Q];
    c.graph.calibration.slots = c
        .quotes
        .iter()
        .map(|q| ConvertibleCurveQuoteSlotV14::Spot {
            equity_id: q.id.clone(),
        })
        .collect();
    c.graph.curve_currencies.clear();
    c.graph.states = (0..Q)
        .map(|coordinate| SaCvaStateNodeV16::Quote { coordinate })
        .collect();
    c.units[0].lots = 3;
    c.units[0].accounting_cva = SaCvaAnalyticValueV16(vec![term(2.0, vec![(0, 1), (Q - 1, 1)])]);
    c.units[0].sensitivities[0].1 =
        SaCvaAnalyticValueV16(vec![term(200.0, vec![(0, 1), (Q - 1, 1)])]);
    c.sa_cva.factors.push(SaCvaFactorV16 {
        factor_id: "fx".into(),
        risk_class: SaCvaRiskClassV16::ForeignExchange,
        risk_type: SaCvaRiskTypeV16::Delta,
        unit: SaCvaUnitV16::CashPerRelativeMove,
        component: SaCvaComponentV16::Spot,
        currency: Some("USD".into()),
        bucket: 0,
        sector: None,
        quality: None,
        tenor: SaCvaTenorV16::None,
        name_id: None,
        legal_group_id: None,
        index_series: None,
        qualified_index: false,
    });
    c.hedges[2].sensitivities = vec![("fx".into(), SaCvaAnalyticValueV16::constant(30.0))];
    c.hedges[1].index = Some(SaCvaIndexSpecV16 {
        risk_class: SaCvaRiskClassV16::CounterpartyCredit,
        risk_type: SaCvaRiskTypeV16::Delta,
        use_qualified_treatment: false,
        delta_qualified: false,
        constituent_sector_weights: vec![(3, 1.0)],
    });
    let mut input = c.assets[0].clone();
    input.id = "pledge".into();
    input.inventory = 300.0;
    input.protection_method = SaCvaProtectionMethodV16::ComprehensiveSft;
    c.assets.push(input);
    let mut provider = c.units[1].clone();
    provider.id = "financing".into();
    c.units.push(provider);
    c.transformation = Some(SaCvaTransformationV16 {
        input_asset: "pledge".into(),
        output_asset: "cash".into(),
        input_per_unit: 100.0,
        output_per_unit: 100.0,
        provider_unit: "financing".into(),
        financing_principal: 110.0,
        funding_and_fee_pv: SaCvaAnalyticValueV16::constant(0.5),
        max_units: 3,
        method: SaCvaProtectionMethodV16::ComprehensiveSft,
        haircut_floor_supported: true,
    });
    c.novation.as_mut().unwrap().max_lots = 3;
    c.domain = SaCvaDecisionDomainV16 {
        single_name_lots: (0..choices).map(i64::from).collect(),
        index_lots: (0..choices).map(i64::from).collect(),
        market_lots: (0..choices).map(i64::from).collect(),
        collateral_bundles: (0..choices)
            .map(|i| {
                if i == 0 {
                    vec![]
                } else {
                    vec![SaCvaCollateralAllocationV16 {
                        asset: "cash".into(),
                        legal_set: "a".into(),
                        units: f64::from(i) * 100.0,
                    }]
                }
            })
            .collect(),
        upgrade_units: (0..choices).collect(),
        novation_lots: (0..choices).collect(),
    };
    c.economics.im_model = CheckedSensitivityImModel::new(
        ["credit", "fx"]
            .into_iter()
            .map(|id| SensitivityImFactor {
                id: id.into(),
                risk_weight: 0.01,
                concentration_threshold: None,
            })
            .collect(),
        &[vec![1.0, 0.0], vec![0.0, 1.0]],
    )
    .unwrap();
    SaCvaCollateralBnbSpecV16 { context: c }
}

#[test]
fn joint_4096_grid_prunes_at_least_3500_with_exact_parity_and_interior_enclosures() {
    let p = prepare_sa_cva_collateral_grid_v16(&joint_fixture::<4>(4)).unwrap();
    assert_eq!(p.cardinality(), 4096);
    let a = solve_sa_cva_collateral_exhaustive_v16(&p, p.cardinality()).unwrap();
    let b = solve_sa_cva_collateral_bnb_v16(&p, p.cardinality()).unwrap();
    let parity = compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(parity.financial_bits_equal);
    assert!(
        b.pruned_leaves >= 3500,
        "priced {}, pruned {}",
        b.priced_leaves,
        b.pruned_leaves
    );
    assert_eq!(b.priced_leaves + b.pruned_leaves, 4096);
    assert_eq!(b.uncertified_nodes, 0);
    assert_eq!(
        b.search_domain_lower_bound,
        Some(b.winner.as_ref().unwrap().outputs[14].val)
    );
    for ranges in [[[0, 3]; 6], [[1, 3]; 6]] {
        let enclosure = enclose_sa_cva_collateral_box_v16(&p, ranges).unwrap();
        assert!(enclosure.endpoints().is_some());
        for indices in [
            [1; 6],
            [2; 6],
            [3; 6],
            [1, 2, 3, 2, 2, 1],
            [3, 1, 2, 1, 3, 2],
        ] {
            let rank = indices.iter().fold(0, |r, i| 4 * r + i);
            let w = evaluate_sa_cva_collateral_decision_v16(&p, rank)
                .unwrap()
                .unwrap();
            assert!(enclosure.contains(w.outputs[14].val));
            let singleton = enclose_sa_cva_collateral_box_v16(&p, indices.map(|i| [i, i])).unwrap();
            assert!(singleton.contains(w.outputs[14].val));
        }
    }
    eprintln!(
        "4096-leaf grid: priced {}, pruned {}",
        b.priced_leaves, b.pruned_leaves
    );
}

#[test]
fn q24_joint_replay_validation_and_parity_fit_default_test_stack() {
    let p = prepare_sa_cva_collateral_grid_v16(&joint_fixture::<24>(2)).unwrap();
    assert_eq!(p.cardinality(), 64);
    let a = solve_sa_cva_collateral_exhaustive_v16(&p, p.cardinality()).unwrap();
    let mut b = solve_sa_cva_collateral_bnb_v16(&p, p.cardinality()).unwrap();
    let parity = compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(parity.financial_bits_equal);
    assert!(b.winner.as_ref().unwrap().outputs[0].d2[0][23].abs() > 1.0);
    // A symmetric but inconsistent Hessian must still fail lane-wise validation.
    b.winner.as_mut().unwrap().outputs[14].d2[23][23] += 1.0;
    assert!(b.validate().is_err());
}

#[test]
fn all_tied_prefixes_keep_the_complete_canonical_key() {
    let mut s = joint_fixture::<4>(2);
    let c = &mut s.context;
    for u in &mut c.units {
        u.accounting_cva = SaCvaAnalyticValueV16::constant(0.0);
        u.accounting_dva = SaCvaAnalyticValueV16::constant(0.0);
    }
    for h in &mut c.hedges {
        h.execution_pv_per_lot = SaCvaAnalyticValueV16::constant(0.0);
    }
    c.transformation.as_mut().unwrap().funding_and_fee_pv = SaCvaAnalyticValueV16::constant(0.0);
    c.novation.as_mut().unwrap().execution_pv_per_lot = SaCvaAnalyticValueV16::constant(0.0);
    c.economics.funding_annuity = 0.0;
    c.economics.im_funding_annuity = 0.0;
    c.economics.discounted_hurdle_annuity = 0.0;
    c.domain.single_name_lots = vec![2, 0];
    c.domain.index_lots = vec![1, -1];
    c.domain.market_lots = vec![2, 0];
    c.domain.upgrade_units = vec![1, 0];
    c.domain.novation_lots = vec![1, 0];
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    for budget in 0..=p.cardinality() {
        let a = solve_sa_cva_collateral_exhaustive_v16(&p, budget).unwrap();
        let b = solve_sa_cva_collateral_bnb_v16(&p, budget).unwrap();
        let parity = compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal, "budget {budget}");
        assert_eq!(b.pruned_leaves, 0);
        assert_eq!(b.search_domain_lower_bound, a.search_domain_lower_bound);
        if let Some(w) = &b.winner {
            assert_eq!(w.decision_tie, budget > 1);
        }
    }
}

#[test]
fn margin_floor_and_sft_bounds_are_tight_with_zero_inactive_lots() {
    let mut s = joint_fixture::<4>(4);
    let c = &mut s.context;
    c.domain = SaCvaDecisionDomainV16 {
        upgrade_units: vec![0, 1, 2, 3],
        ..Default::default()
    };
    for u in &mut c.units {
        u.lots = 0;
        u.mtm = SaCvaAnalyticValueV16::constant(0.0);
        u.accounting_cva = SaCvaAnalyticValueV16::constant(0.0);
        u.accounting_dva = SaCvaAnalyticValueV16::constant(0.0);
        u.market_rwa = SaCvaAnalyticValueV16::constant(0.0);
        u.sensitivities.clear();
    }
    c.transformation.as_mut().unwrap().funding_and_fee_pv = SaCvaAnalyticValueV16::constant(0.0);
    c.economics.capital_ratio = 1.0;
    c.economics.discounted_hurdle_annuity = 1.0;
    c.economics.funding_annuity = 1.0;
    for margined in [false, true] {
        for set in &mut s.context.legal_sets {
            set.margined = margined;
            set.threshold = 8.0;
            set.mta = 5.0;
            set.nica = 2.0;
        }
        for principal in [110.0, 90.0] {
            s.context
                .transformation
                .as_mut()
                .unwrap()
                .financing_principal = principal;
            let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
            for [first, last] in [[0, 3], [1, 1], [1, 3]] {
                let enclosure = enclose_sa_cva_collateral_box_v16(
                    &p,
                    [[0, 0], [0, 0], [0, 0], [0, 0], [first, last], [0, 0]],
                )
                .unwrap();
                let mut min = f64::INFINITY;
                for rank in first..=last {
                    let w = evaluate_sa_cva_collateral_decision_v16(&p, rank)
                        .unwrap()
                        .unwrap();
                    let row = &w.legal_sets[0];
                    assert_eq!(row.rc, if margined { 11.0 } else { 0.0 });
                    assert_eq!(row.sft_exposure, (principal - 100.0).max(0.0) * rank as f64);
                    assert_eq!(w.legal_sets[1].sft_exposure, 0.0);
                    assert!(enclosure.contains(w.outputs[14].val));
                    min = min.min(w.outputs[14].val);
                }
                let lo = enclosure.endpoints().unwrap().0;
                if first == 0 || first == last || principal < 100.0 {
                    assert!((min - lo).abs() < 1e-10, "minimum {min}, lower bound {lo}");
                }
            }
        }
    }
}

#[test]
fn fx_delta_31_scalar_winner_replay_is_bitwise_exact() {
    let mut s = fixture();
    let c = &mut s.context;
    c.reporting_currency = "USD".into();
    c.sa_cva = SaCvaSpecV16::new(
        "USD",
        vec![SaCvaFactorV16 {
            factor_id: "EUR FX delta".into(),
            risk_class: SaCvaRiskClassV16::ForeignExchange,
            risk_type: SaCvaRiskTypeV16::Delta,
            unit: SaCvaUnitV16::CashPerRelativeMove,
            component: SaCvaComponentV16::Spot,
            currency: Some("EUR".into()),
            bucket: 0,
            sector: None,
            quality: None,
            tenor: SaCvaTenorV16::None,
            name_id: None,
            legal_group_id: None,
            index_series: None,
            qualified_index: false,
        }],
        vec![],
    );
    c.units.truncate(1);
    let u = &mut c.units[0];
    u.lots = 1;
    u.accounting_cva = SaCvaAnalyticValueV16::constant(0.0);
    u.accounting_dva = SaCvaAnalyticValueV16::constant(0.0);
    u.market_rwa = SaCvaAnalyticValueV16::constant(0.0);
    u.sensitivities = vec![("EUR FX delta".into(), SaCvaAnalyticValueV16::constant(31.0))];
    c.hedges.clear();
    c.assets.clear();
    c.novation = None;
    c.domain = SaCvaDecisionDomainV16::default();
    for set in &mut c.legal_sets {
        set.ccr_risk_weight = 0.0;
    }
    c.economics.funding_annuity = 0.0;
    c.economics.im_funding_annuity = 0.0;
    c.economics.discounted_hurdle_annuity = 1.0;
    c.economics.im_model = CheckedSensitivityImModel::new(
        vec![SensitivityImFactor {
            id: "EUR FX delta".into(),
            risk_weight: 0.0,
            concentration_threshold: None,
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    assert_eq!(p.cardinality(), 1);
    let bnb = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
    let exhaustive = solve_sa_cva_collateral_exhaustive_v16(&p, 1).unwrap();
    bnb.validate().unwrap();
    assert!(
        compare_sa_cva_collateral_reports_v16(&bnb, &exhaustive)
            .unwrap()
            .financial_bits_equal
    );
    let winner = bnb.winner.unwrap();
    for i in [5, 9, 11, 14] {
        assert_eq!(winner.outputs[i].val.to_bits(), 3.41_f64.to_bits());
    }
    assert_eq!(winner.outputs[7].val.to_bits(), 42.625_f64.to_bits());
    assert!(winner.outputs[14].d1.iter().all(|&v| v == 0.0));
    assert!(winner.outputs[14].d2.iter().flatten().all(|&v| v == 0.0));
    let replay = evaluate_sa_cva_collateral_decision_v16(&p, 0)
        .unwrap()
        .unwrap();
    assert_eq!(replay.outputs, winner.outputs);
}
