use ql_ad::{Dual2, Real};
use ql_portfolio::cb_ascot_xva::curve_quote::*;
use ql_portfolio::*;
use ql_time::Date;
use ql_xva::sa_ccr_capital::RegulatoryProfileV15;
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
fn grouped_ba_cva_preserves_currency_scale() {
    let comparison = |scale| {
        let mut s = fixture();
        s.context.domain = SaCvaDecisionDomainV16 {
            novation_lots: vec![1],
            ..Default::default()
        };
        s.context.units[0].face *= scale;
        s.context.units[0].mtm = SaCvaAnalyticValueV16::constant(100. * scale);
        s.context.economics.capital_cap = 1e205;
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        evaluate_sa_cva_collateral_decision_v16(&p, 0)
            .unwrap()
            .unwrap()
            .outputs[6]
            .val
            / scale
    };
    let expected = comparison(1.);
    assert!(expected > 0.);
    for scale in [1e-200, 1e200] {
        assert!((comparison(scale) - expected).abs() < 1e-12 * expected);
    }
}

#[test]
fn reduced_ba_cva_groups_discounted_exposures_by_counterparty() {
    let mut s = fixture();
    s.context.domain = SaCvaDecisionDomainV16 {
        novation_lots: vec![0, 1, 2],
        ..Default::default()
    };
    s.context.units[0].mtm = SaCvaAnalyticValueV16(vec![term(100., vec![(2, 2)])]);
    for same_bank in [true, false] {
        if !same_bank {
            s.context.legal_sets[1].counterparty = "other".into();
        }
        for maturity in [5., 2.] {
            s.context.legal_sets[1].maturity = maturity;
            let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
            let comparison = |rank| {
                evaluate_sa_cva_collateral_decision_v16(&p, rank)
                    .unwrap()
                    .unwrap()
                    .outputs[6]
            };
            // Both agreements have the same economics except for maturity.
            // Half of each unsplit contribution remains after a one-lot transfer.
            let left = comparison(0) * 0.5;
            let right = comparison(2) * 0.5;
            let sum = left + right;
            let expected = if same_bank {
                sum
            } else {
                (sum * sum * 0.25 + (left * left + right * right) * 0.75).sqrt()
            };
            let got = comparison(1);
            assert!((got.val - expected.val).abs() < 1e-12);
            assert!((got.d1[2] - expected.d1[2]).abs() < 1e-12);
            assert!((got.d2[2][2] - expected.d2[2][2]).abs() < 1e-12);
        }
    }
}

#[test]
fn capped_exposures_remain_feasible_under_the_capital_bound() {
    let mut s = fixture();
    s.context.domain.novation_lots = vec![0, 1, 2];
    s.context.economics.capital_cap = 100.;
    for nica in [30., -30.] {
        for set in &mut s.context.legal_sets {
            set.threshold = 1e6;
            set.nica = nica;
        }
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        let first = evaluate_sa_cva_collateral_decision_v16(&p, 0)
            .unwrap()
            .unwrap();
        let r = &first.legal_sets[0];
        assert_eq!(r.rc, 200. - nica);
        assert_eq!(r.ead, 1.4 * (r.rc + 2_000. * 0.04));
        for budget in 1..=p.cardinality() {
            let a = solve_sa_cva_collateral_exhaustive_v16(&p, budget).unwrap();
            let b = solve_sa_cva_collateral_bnb_v16(&p, budget).unwrap();
            assert!(
                compare_sa_cva_collateral_reports_v16(&a, &b)
                    .unwrap()
                    .financial_bits_equal
            );
            assert!(b.winner.is_some());
        }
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
    s.context.assets[0].termination_years = Some(1.);
    assert!(prepare_sa_cva_collateral_grid_v16(&s).is_ok());
    for bad in [6., f64::INFINITY, f64::NAN] {
        s.context.assets[0].protection_residual_years = bad;
        assert!(prepare_sa_cva_collateral_grid_v16(&s).is_err());
    }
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
fn invalid_hedge_designation_cannot_hide_behind_zero_lots_or_quotes() {
    let mut s = fixture();
    s.context.domain.market_lots = vec![0, -1];
    let mut set_credit = |terms| {
        s.context.hedges[2].sensitivities = vec![("credit".into(), SaCvaAnalyticValueV16(terms))];
        prepare_sa_cva_collateral_grid_v16(&s)
    };
    assert!(set_credit(vec![term(0., vec![])]).is_ok());
    // At spot one the second expression has zero value and a live tangent.
    // The third also has zero first and second derivatives at this quote.
    for terms in [
        vec![term(1., vec![])],
        vec![term(1., vec![(2, 1)]), term(-1., vec![])],
        vec![
            term(1., vec![(2, 3)]),
            term(-3., vec![(2, 2)]),
            term(3., vec![(2, 1)]),
            term(-1., vec![]),
        ],
    ] {
        assert!(matches!(
            set_credit(terms),
            Err(SaCvaCollateralErrorV16::Financial(_))
        ));
    }
}

#[test]
fn source_report_rejects_false_proof_and_corrupt_legal_rows() {
    let p = prepare_sa_cva_collateral_grid_v16(&fixture()).unwrap();
    let mut r = solve_sa_cva_collateral_exhaustive_v16(&p, usize::MAX).unwrap();
    r.uncertified_nodes = usize::MAX;
    assert!(r.validate().is_err());
    r.uncertified_nodes = 0;
    r.priced_leaves -= 1;
    r.pruned_leaves = 1;
    assert!(r.validate().is_err());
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
fn desk_margin_is_posted_against_signed_independent_collateral() {
    let mut s = fixture();
    s.context.domain = SaCvaDecisionDomainV16 {
        collateral_bundles: vec![
            vec![],
            vec![SaCvaCollateralAllocationV16 {
                asset: "cash".into(),
                legal_set: "a".into(),
                units: 10.,
            }],
            vec![SaCvaCollateralAllocationV16 {
                asset: "cash".into(),
                legal_set: "a".into(),
                units: 100.,
            }],
        ],
        ..Default::default()
    };
    for (kind, treatment, haircut) in [
        (CollateralKindV16::Cash, CollateralTreatmentV16::Cash, 0.),
        (
            CollateralKindV16::MainIndexEquity,
            CollateralTreatmentV16::MainIndexEquity,
            0.2,
        ),
    ] {
        s.context.assets[0].terms.kind = kind;
        s.context.assets[0].terms.treatment = treatment;
        for nica in [-50., 0., 50.] {
            s.context.legal_sets[0].nica = nica;
            let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
            for (rank, units) in [0., 10., 100.].into_iter().enumerate() {
                let w = evaluate_sa_cva_collateral_decision_v16(&p, rank)
                    .unwrap()
                    .unwrap();
                let row = &w.legal_sets[0];
                let posted = units * (1. + haircut);
                let margined = 1.4 * (200. - (nica - posted) + 24.);
                let cap = 1.4 * (200. - nica + 80.);
                assert_eq!(row.collateral, posted);
                assert_eq!(w.pledged_inventory[0], units);
                assert_eq!(w.remaining_inventory[0], 150. - units);
                assert!((row.ead - f64::min(margined, cap)).abs() < 1e-12);
            }
            let b = solve_sa_cva_collateral_bnb_v16(&p, p.cardinality()).unwrap();
            let e = solve_sa_cva_collateral_exhaustive_v16(&p, p.cardinality()).unwrap();
            assert!(
                compare_sa_cva_collateral_reports_v16(&e, &b)
                    .unwrap()
                    .financial_bits_equal
            );
            assert_eq!(b.winner.unwrap().decision.rank, 0);
        }
    }
}

fn unmargined_posting_grid() -> SaCvaCollateralBnbSpecV16<4> {
    let mut s = joint_fixture::<4>(1);
    let c = &mut s.context;
    for set in &mut c.legal_sets {
        set.margined = false;
    }
    c.legal_sets[1].currency = "USD".into();
    for unit in &mut c.units {
        unit.mtm = SaCvaAnalyticValueV16::constant(0.);
    }
    c.units[1].maturity = 0.1;
    c.units[2].maturity = 0.04;
    c.economics.funding_annuity = 1.;
    let mut asset = c.assets[0].clone();
    asset.id = "equity".into();
    asset.terms.kind = CollateralKindV16::MainIndexEquity;
    asset.terms.treatment = CollateralTreatmentV16::MainIndexEquity;
    asset.price_reporting = SaCvaAnalyticValueV16(vec![term(1., vec![(0, 1), (3, 1)])]);
    c.assets.push(asset);
    c.domain.single_name_lots = vec![0, -1, 1];
    c.domain.index_lots = vec![0, 1];
    c.domain.upgrade_units = vec![0, 1];
    c.domain.novation_lots = vec![0, 2, 3];
    c.domain.collateral_bundles = vec![
        [
            ("equity", "a", 100.),
            ("equity", "b", 50.),
            ("cash", "b", 10.),
        ]
        .into_iter()
        .map(|(asset, id, units)| SaCvaCollateralAllocationV16 {
            asset: asset.into(),
            legal_set: id.into(),
            units,
        })
        .collect(),
    ];
    s
}

#[test]
fn unmargined_postings_follow_longest_live_derivative_in_each_set() {
    let s = unmargined_posting_grid();
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    let enclosure =
        enclose_sa_cva_collateral_box_v16(&p, [[0, 2], [0, 1], [0, 0], [0, 0], [0, 1], [0, 2]])
            .unwrap();
    let fully_novated =
        enclose_sa_cva_collateral_box_v16(&p, [[0, 2], [0, 1], [0, 0], [0, 0], [0, 1], [2, 2]])
            .unwrap();
    for rank in 0..p.cardinality() {
        let w = evaluate_sa_cva_collateral_decision_v16(&p, rank)
            .unwrap()
            .unwrap();
        let d = &w.decision;
        // The SFT and dormant providers cannot extend the derivative horizon.
        let a = if d.novation_lots < 3 {
            200.
        } else if d.hedge_lots[0] != 0 {
            100. + 20. * 3.4_f64.sqrt()
        } else if d.hedge_lots[1] != 0 {
            // Only the ten-day hedge remains. The posting drops from $200 to $127.57.
            100. + 20. * 1.9_f64.sqrt()
        } else {
            120.
        };
        // The FX-only posting exercises the 250-day cap before the 100% limit.
        let (b, cash) = if d.novation_lots == 0 {
            (64., 10.8)
        } else {
            (100., 10. + 0.8 * 25.9_f64.sqrt())
        };
        for (row, posted) in w.legal_sets.iter().zip([a, b + cash]) {
            assert!((row.collateral - posted).abs() < 1e-12, "{d:?}, {row:?}");
            assert_eq!(row.rc, row.collateral);
            assert!((row.ead - 1.4 * (posted + row.addon)).abs() < 1e-12);
        }
        let funding = &w.outputs[2];
        for value in [funding.val - cash, funding.d1[0], funding.d2[0][3]] {
            assert!((value - (a + b)).abs() < 1e-12);
        }
        assert_eq!(w.pledged_inventory[2], 150.);
        assert!(enclosure.contains(w.outputs[14].val));
        if d.novation_lots == 3 {
            assert!(fully_novated.contains(w.outputs[14].val));
        }
        assert!(
            enclose_sa_cva_collateral_box_v16(&p, d.indices.map(|i| [i, i]))
                .unwrap()
                .contains(w.outputs[14].val)
        );
    }
}

#[test]
fn unmargined_posting_caps_keep_only_feasible_descendants() {
    let mut s = unmargined_posting_grid();
    s.context.assets[2].terms.remargin_interval_business_days = 250;
    s.context.legal_sets[0].collateral_cap = 150.;
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    for budget in 0..=p.cardinality() {
        let a = solve_sa_cva_collateral_exhaustive_v16(&p, budget).unwrap();
        let b = solve_sa_cva_collateral_bnb_v16(&p, budget).unwrap();
        assert!(
            compare_sa_cva_collateral_reports_v16(&a, &b)
                .unwrap()
                .financial_bits_equal
        );
    }
    let mut report = solve_sa_cva_collateral_bnb_v16(&p, p.cardinality()).unwrap();
    let w = report.winner.as_ref().unwrap();
    assert_eq!(w.decision.novation_lots, 3);
    assert_ne!(w.decision.hedge_lots, [0; 3]);
    report.context.units[1].maturity = 5.;
    report.context.units[2].maturity = 5.;
    assert!(report.validate().is_err());
    // The Basel cap does not relax validation of an oversized fixed NFRA haircut.
    s.context.economics.collateral_profile = CollateralProfileV16::NfraOrder4_2023;
    assert!(matches!(
        prepare_sa_cva_collateral_grid_v16(&s),
        Err(SaCvaCollateralErrorV16::InvalidInput(_))
    ));
    s.context.economics.collateral_profile = CollateralProfileV16::BaselIII2023;
    s.context.assets[2].terms.remargin_interval_business_days = 0;
    assert!(matches!(
        prepare_sa_cva_collateral_grid_v16(&s),
        Err(SaCvaCollateralErrorV16::Financial(_))
    ));
}

#[test]
fn negative_provider_lots_match_reversing_the_trade_and_hedge() {
    let reverse = |expr: &mut SaCvaAnalyticValueV16| {
        for term in &mut expr.0 {
            term.coefficient = -term.coefficient;
        }
    };
    for option in [false, true] {
        let mut s = joint_fixture::<4>(1);
        let c = &mut s.context;
        c.units[1].mtm = SaCvaAnalyticValueV16(vec![term(4., vec![(2, 2)])]);
        c.units[1].sensitivities.push((
            "fx".into(),
            SaCvaAnalyticValueV16(vec![term(50., vec![(3, 2)])]),
        ));
        if option {
            c.sa_cva.hedges[0].recognition = SaCvaHedgeRecognitionV16::EligibleInternalWholeMatched;
            c.units[1].market_rwa = SaCvaAnalyticValueV16(vec![term(2., vec![(2, 2)])]);
            c.units[1].option = Some(SaCcrOptionSpec {
                underlying_price: 1.,
                strike: 1.04,
                expiry: 1.,
                supervisory_vol: 0.15,
                shift: 0.,
                is_call: true,
                is_bought: true,
            });
        }
        c.domain.single_name_lots = vec![10, -10, 0];
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        let short = evaluate_sa_cva_collateral_decision_v16(&p, 1)
            .unwrap()
            .unwrap();
        let long = evaluate_sa_cva_collateral_decision_v16(&p, 0)
            .unwrap()
            .unwrap();
        assert_ne!(short.legal_sets[0].ead, long.legal_sets[0].ead);
        assert_eq!(short.outputs[8].val, if option { 26. } else { 6. });
        for i in [0, 1, 8, 12] {
            let (a, b) = (short.outputs[i], long.outputs[i]);
            assert_eq!((a.val, a.d1, a.d2), (b.val, b.d1, b.d2));
        }
        for budget in 1..=p.cardinality() {
            let b = solve_sa_cva_collateral_bnb_v16(&p, budget).unwrap();
            let e = solve_sa_cva_collateral_exhaustive_v16(&p, budget).unwrap();
            assert!(
                compare_sa_cva_collateral_reports_v16(&e, &b)
                    .unwrap()
                    .financial_bits_equal
            );
        }
        let c = &mut s.context;
        let u = &mut c.units[1];
        u.is_long = !u.is_long;
        if let Some(o) = &mut u.option {
            o.is_bought = !o.is_bought;
        }
        reverse(&mut u.mtm);
        for (_, v) in &mut u.sensitivities {
            reverse(v);
        }
        for (_, v) in &mut c.hedges[0].sensitivities {
            reverse(v);
        }
        let mirrored = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        let opposite = evaluate_sa_cva_collateral_decision_v16(&mirrored, 0)
            .unwrap()
            .unwrap();
        for (a, b) in short.outputs.iter().zip(opposite.outputs) {
            assert_eq!((a.val, a.d1, a.d2), (b.val, b.d1, b.d2));
        }
    }
}

#[test]
fn a_short_hedge_can_win_and_only_its_provider_lots_can_be_negative() {
    let mut s = fixture();
    s.context.domain = SaCvaDecisionDomainV16 {
        single_name_lots: vec![-1],
        novation_lots: vec![2],
        ..Default::default()
    };
    for u in &mut s.context.units {
        u.accounting_cva = SaCvaAnalyticValueV16::constant(1.);
    }
    for set in &mut s.context.legal_sets {
        set.ccr_risk_weight = 0.;
    }
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    let mut b = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
    let a = solve_sa_cva_collateral_exhaustive_v16(&p, 1).unwrap();
    assert!(
        compare_sa_cva_collateral_reports_v16(&a, &b)
            .unwrap()
            .financial_bits_equal
    );
    let winner = b.winner.as_mut().unwrap();
    // One short lot on A, two long lots novated to B. The per-lot
    // accounting exposures used for attribution are all gross.
    assert!((winner.attribution[0].required_capital - winner.outputs[9].val / 3.).abs() < 1e-12);
    let row = &mut winner.legal_sets[0];
    assert_eq!(row.lots[1], -1.);
    row.lots[0] = -1.;
    assert!(b.validate().is_err());
}

#[test]
fn borrower_haircuts_the_security_and_the_received_cash_on_the_correct_sides() {
    let mut s = joint_fixture::<4>(1);
    let c = &mut s.context;
    c.assets[1].terms.kind = CollateralKindV16::MainIndexEquity;
    c.assets[1].terms.treatment = CollateralTreatmentV16::MainIndexEquity;
    c.assets[1].terms.collateral_currency = "USD".into();
    c.transformation.as_mut().unwrap().financing_principal = 90.;
    c.domain.upgrade_units = vec![1];
    let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
    let b = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
    let w = b.winner.unwrap();
    // 20% on the 100 of equity lent, 8% FX mismatch on 90 of cash received.
    let expected = 100. * 1.2 - 90. * (1. - 0.08);
    assert!((w.legal_sets[0].sft_exposure - expected).abs() < 1e-12);
    assert_eq!(w.pledged_inventory[1], 100.);
    assert_eq!(w.remaining_inventory[0], 250.);
}

#[test]
fn sft_upgrade_requires_eligible_desk_inventory() {
    for variant in 0..4 {
        let mut s = joint_fixture::<4>(1);
        let c = &mut s.context;
        c.domain.upgrade_units = vec![0, 1];
        match variant {
            0 => c.assets[1].owner = "other".into(),
            1 => c.assets[1].eligible_sets = vec!["b".into()],
            2 => c.assets[0].owner = "other".into(),
            _ => c.assets[1].protection_method = SaCvaProtectionMethodV16::DerivativeMargin,
        }
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        assert!(
            evaluate_sa_cva_collateral_decision_v16(&p, 0)
                .unwrap()
                .is_some()
        );
        assert!(
            evaluate_sa_cva_collateral_decision_v16(&p, 1)
                .unwrap()
                .is_none()
        );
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
    // At zero MTM and add-on, the unmargined cap removes an otherwise
    // positive threshold floor. Posted independent collateral survives it.
    for (margined, threshold, mta, nica, expected_rc) in [
        (false, 8., 5., 2., 0.),
        (true, 8., 5., 2., 0.),
        (true, 0., 0., -11., 11.),
    ] {
        for set in &mut s.context.legal_sets {
            set.margined = margined;
            set.threshold = threshold;
            set.mta = mta;
            set.nica = nica;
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
                    assert_eq!(row.rc, expected_rc);
                    assert_eq!(row.sft_exposure, (100.0 - principal).max(0.0) * rank as f64);
                    assert_eq!(w.legal_sets[1].sft_exposure, 0.0);
                    assert!(enclosure.contains(w.outputs[14].val));
                    min = min.min(w.outputs[14].val);
                }
                let lo = enclosure.endpoints().unwrap().0;
                if first == 0 || first == last || principal > 100.0 {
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
    assert_eq!(
        replay.outputs.map(|v| v.into_parts()),
        winner.outputs.map(|v| v.into_parts())
    );
}

#[test]
fn signed_trade_and_analytic_sensitivities_keep_net_margin_and_capital() {
    let run = |x: f64, bundled: bool, zero_cash: bool| {
        let mut s = fixture();
        let c = &mut s.context;
        c.domain = Default::default();
        c.units[0].lots = 0;
        for (i, amt) in [x, 1., -x].into_iter().enumerate() {
            let mut u = c.units[0].clone();
            u.id = format!("z{i}");
            u.lots = 1;
            let amounts = if bundled && i == 1 {
                vec![x, 1., -x]
            } else if bundled {
                vec![0.]
            } else {
                vec![amt]
            };
            let mut terms = Vec::new();
            for a in amounts {
                terms.push(term(a, vec![(2, 2)]));
                if zero_cash {
                    terms.push(term(-a, vec![]));
                }
            }
            if zero_cash && i == 1 {
                terms.push(term(1., vec![]));
            }
            u.sensitivities[0].1 = SaCvaAnalyticValueV16(terms);
            c.units.push(u);
        }
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        let ex = solve_sa_cva_collateral_exhaustive_v16(&p, 1).unwrap();
        let opt = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
        assert!(
            compare_sa_cva_collateral_reports_v16(&ex, &opt)
                .unwrap()
                .financial_bits_equal
        );
        opt.winner.unwrap().outputs
    };
    let direct = run(0., false, false);
    assert_eq!(direct[5].val, 0.05);
    assert_eq!(direct[10].val, 0.01);
    assert_eq!(direct[10].d2[2][2], 0.02);
    for bundled in [false, true] {
        for zero_cash in [false, true] {
            let hedged = run(1e17, bundled, zero_cash);
            for (a, b) in hedged.into_iter().zip(direct) {
                assert_eq!(a.val, b.val);
                assert_eq!(a.d1, b.d1);
                assert_eq!(a.d2, b.d2);
            }
        }
    }
}

#[test]
fn capital_and_kva_retain_small_standalone_shares_in_both_orders() {
    let mut s = fixture();
    let c = &mut s.context;
    c.domain = Default::default();
    c.units[0].lots = 1;
    c.units[0].accounting_cva = SaCvaAnalyticValueV16::constant(1e-200);
    let mut u = c.units[0].clone();
    u.id = "big".into();
    u.legal_set = "b".into();
    u.accounting_cva = SaCvaAnalyticValueV16::constant(1e200);
    c.units.push(u);
    for l in &mut c.legal_sets {
        l.ccr_risk_weight = 0.;
    }
    c.economics.unallocated_market_rwa = SaCvaAnalyticValueV16::constant(1e200);
    c.economics.capital_cap = 1e205;
    for idx in 0..2 {
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        let w = evaluate_sa_cva_collateral_decision_v16(&p, 0)
            .unwrap()
            .unwrap();
        let small = &w.attribution[idx];
        assert_eq!(small.legal_set.as_deref(), Some("a"));
        assert!((small.required_capital / 1e-200 - 0.08).abs() < 1e-15);
        assert!((small.kva / 1e-200 - 0.016).abs() < 1e-15);
        s.context.legal_sets.swap(0, 1);
    }
}

#[test]
fn report_replays_selected_decision_against_quotes_and_inventory() {
    let p = prepare_sa_cva_collateral_grid_v16(&fixture()).unwrap();
    let report = solve_sa_cva_collateral_bnb_v16(&p, p.cardinality()).unwrap();
    for index in 0..10 {
        let mut r = report.clone();
        let w = r.winner.as_mut().unwrap();
        match index {
            0 => w.decision.indices = [usize::MAX; 6],
            1 => w.decision.novation_lots = u32::MAX,
            2 => w.remaining_inventory[0] = 1e20,
            3 => w.legal_sets[0].lots[0] += 1.,
            4 => w.pledged_inventory[0] += 1.,
            5 => r.context.domain.index_lots.push(12),
            6 => w.legal_sets[0].collateral += 1.,
            7 => w.sa_buckets.clear(),
            8 => r.context.quotes[1].raw_value *= 1.1,
            _ => {
                // Preserve both the objective and every decomposition identity.
                w.outputs[0].d1[0] += 1.;
                w.outputs[1].d1[0] += 1.;
            }
        }
        assert!(r.validate().is_err(), "{index}");
    }
}

#[test]
fn signed_inventory_contact_is_independent_of_posting_order() {
    let stock = 1e16;
    let posting = |set: &str, units| SaCvaCollateralAllocationV16 {
        asset: "cash".into(),
        legal_set: set.into(),
        units,
    };
    for extra in [1., f64::from_bits(1)] {
        for (encumbered, bundle) in [
            (0., vec![posting("a", extra), posting("b", stock)]),
            (0., vec![posting("b", stock), posting("a", extra)]),
            (extra, vec![posting("b", stock)]),
        ] {
            let mut s = joint_fixture::<4>(1);
            let c = &mut s.context;
            c.assets[0].inventory = stock;
            c.assets[0].encumbered = encumbered;
            c.assets[0].price_reporting = SaCvaAnalyticValueV16::constant(1e-14);
            c.transformation.as_mut().unwrap().output_per_unit = extra;
            c.domain.collateral_bundles = vec![bundle];
            c.domain.upgrade_units = vec![0, 1];
            let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
            assert!(
                evaluate_sa_cva_collateral_decision_v16(&p, 0)
                    .unwrap()
                    .is_none()
            );
            let reference = solve_sa_cva_collateral_exhaustive_v16(&p, 2).unwrap();
            let fast = solve_sa_cva_collateral_bnb_v16(&p, 2).unwrap();
            assert!(
                compare_sa_cva_collateral_reports_v16(&reference, &fast)
                    .unwrap()
                    .financial_bits_equal
            );
            let winner = fast.winner.unwrap();
            assert_eq!(winner.decision.upgrade_units, 1);
            assert_eq!(winner.remaining_inventory[0], 0.);
        }
    }
}

#[test]
fn legal_sets_keep_offsetting_quote_risk_in_funding_capital_and_margin() {
    #[derive(Clone, Copy)]
    enum Risk {
        Mark,
        Sensitivity,
        PostedPrice,
    }
    for source in [Risk::Mark, Risk::Sensitivity, Risk::PostedPrice] {
        let run = |gross: f64| {
            let mut s = joint_fixture::<4>(1);
            let c = &mut s.context;
            c.economics.capital_cap = 1e30;
            c.economics.im_cap = 1e30;
            let mut third = c.legal_sets[0].clone();
            third.id = "c".into();
            c.legal_sets.push(third);
            c.units[0].lots = 0;
            c.legal_sets[0].margined = false;
            c.legal_sets[0].collateral_cap = 1e20;
            for (i, slope) in [gross, 1., -gross].into_iter().enumerate() {
                let amount = SaCvaAnalyticValueV16(vec![
                    term(slope, vec![(0, 2)]),
                    term(-slope, vec![]),
                    term(1e15, vec![]),
                ]);
                if matches!(source, Risk::PostedPrice) {
                    let mut a = c.assets[0].clone();
                    a.id = format!("z{i}");
                    a.price_reporting = amount;
                    c.domain.collateral_bundles[0].push(SaCvaCollateralAllocationV16 {
                        asset: a.id.clone(),
                        legal_set: "a".into(),
                        units: 1.,
                    });
                    c.assets.push(a);
                } else {
                    let mut u = c.units[0].clone();
                    u.id = format!("z{i}");
                    u.lots = 1;
                    u.legal_set = c.legal_sets[i].id.clone();
                    u.accounting_cva = SaCvaAnalyticValueV16::constant(0.);
                    u.sensitivities.clear();
                    if matches!(source, Risk::Mark) {
                        u.mtm = amount;
                    } else {
                        u.sensitivities = vec![("credit".into(), amount)];
                    }
                    c.units.push(u);
                }
            }
            let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
            solve_sa_cva_collateral_bnb_v16(&p, 1)
                .unwrap()
                .winner
                .unwrap()
                .outputs
        };
        let direct = run(0.);
        let offset = run(1e17);
        assert_ne!(direct[14].d1[0], 0.);
        assert_eq!(
            offset.map(|x| x.into_parts()),
            direct.map(|x| x.into_parts())
        );
    }
}

#[test]
fn capital_and_objective_keep_risk_across_offsetting_components() {
    fn run(gross: f64, capital: bool) -> [Dual2<4>; 15] {
        let mut s = joint_fixture::<4>(1);
        let c = &mut s.context;
        c.domain.single_name_lots = vec![1];
        c.economics.capital_cap = 1e30;
        c.economics.im_cap = 1e30;
        c.economics.im_funding_annuity = 0.;
        let v = |x: f64| {
            SaCvaAnalyticValueV16(vec![
                term(x, vec![(0, 2)]),
                term(-x, vec![]),
                term(1e15, vec![]),
            ])
        };
        let u = &mut c.units[0];
        u.lots = 1;
        u.accounting_cva = SaCvaAnalyticValueV16::constant(0.);
        u.sensitivities.clear();
        if capital {
            c.economics.funding_annuity = 0.;
            u.mtm = v(gross);
            u.market_rwa = v(-gross * 1.4 * 0.2);
            u.sensitivities = vec![(
                "credit".into(),
                SaCvaAnalyticValueV16(vec![term(1., vec![(0, 2)])]),
            )];
            c.hedges[0].sensitivities.clear();
        } else {
            c.economics.discounted_hurdle_annuity = 0.;
            u.mtm = v(1.);
            u.accounting_cva = v(gross);
            c.hedges[0].execution_pv_per_lot = v(-gross);
        }
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        let r = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
        r.validate().unwrap();
        r.winner.unwrap().outputs
    }
    for capital in [false, true] {
        let control = run(0., capital);
        let offset = run(1e17, capital);
        // One residual SA charge survives in capital, or one funding charge
        // survives between opposing accounting CVA and execution cost.
        for k in [9, 14] {
            assert_ne!(control[k].d1[0], 0.);
            assert_eq!(offset[k].into_parts(), control[k].into_parts());
        }
    }
}

#[test]
fn positive_trade_totals_keep_offsetting_quote_risk_in_the_objective() {
    for output in [0, 1, 8, 12] {
        let run = |gross: f64| {
            let mut s = fixture();
            let c = &mut s.context;
            c.domain = SaCvaDecisionDomainV16 {
                single_name_lots: vec![1],
                index_lots: vec![1],
                market_lots: vec![1],
                ..Default::default()
            };
            c.units[0].lots = 0;
            for (i, x) in [gross, 1., -gross].into_iter().enumerate() {
                // Keep both sides positive over a neighbourhood of q = 1.
                let amount =
                    SaCvaAnalyticValueV16(vec![term(x, vec![(2, 2)]), term(1e15 - x, vec![])]);
                let mut u = c.units[0].clone();
                u.id = format!("z{i}");
                u.lots = 1;
                u.sensitivities.clear();
                match output {
                    0 => u.accounting_cva = amount,
                    1 => u.accounting_dva = amount,
                    8 => u.market_rwa = amount,
                    _ => c.hedges[i].execution_pv_per_lot = amount,
                }
                c.units.push(u);
            }
            c.economics.capital_cap = 1e20;
            let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
            solve_sa_cva_collateral_bnb_v16(&p, 1)
                .unwrap()
                .winner
                .unwrap()
                .outputs
        };
        let direct = run(0.);
        let offset = run(1e17);
        for k in [output, 14] {
            assert_eq!(offset[k].val, direct[k].val);
            assert_eq!(offset[k].d1, direct[k].d1);
            assert_eq!(offset[k].d2, direct[k].d2);
            assert_ne!(direct[k].d1[2], 0.);
        }
    }
}
