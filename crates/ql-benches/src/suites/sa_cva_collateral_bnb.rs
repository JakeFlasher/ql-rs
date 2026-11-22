//! Suite 165: common scheduled calibration outside timing, prepared joint search
//! plus complete winner risk replay inside timing. IM/market capital are proxies.
use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison_ordered};
use ql_portfolio::cb_ascot_xva::curve_quote_v14::*;
use ql_portfolio::*;
use ql_time::Date;
use ql_xva::sa_ccr_capital_v15::RegulatoryProfileV15;
use ql_xva::*;

fn monomial(coefficient: f64, powers: Vec<(usize, i32)>) -> SaCvaAnalyticValueV16 {
    SaCvaAnalyticValueV16(vec![SaCvaAnalyticTermV16 {
        coefficient,
        powers,
    }])
}
fn factor(class: SaCvaRiskClassV16, vega: bool) -> SaCvaFactorV16 {
    use SaCvaRiskClassV16::*;
    use SaCvaTenorV16 as Tenor;
    let mut f = SaCvaFactorV16 {
        factor_id: format!("{class:?}/{}", if vega { "vega" } else { "delta" }),
        risk_class: class,
        risk_type: if vega {
            SaCvaRiskTypeV16::Vega
        } else {
            SaCvaRiskTypeV16::Delta
        },
        unit: if !vega && matches!(class, InterestRate | CounterpartyCredit | ReferenceCredit) {
            SaCvaUnitV16::CashPerAbsoluteMove
        } else {
            SaCvaUnitV16::CashPerRelativeMove
        },
        component: if vega {
            SaCvaComponentV16::Volatility
        } else {
            SaCvaComponentV16::Spot
        },
        currency: None,
        bucket: 1,
        sector: None,
        quality: None,
        tenor: Tenor::None,
        name_id: None,
        legal_group_id: None,
        index_series: None,
        qualified_index: false,
    };
    match class {
        InterestRate => {
            f.bucket = 0;
            f.currency = Some("USD".into());
            f.tenor = if vega { Tenor::Parallel } else { Tenor::Y1 };
            if !vega {
                f.component = SaCvaComponentV16::Yield;
            }
        }
        ForeignExchange => {
            f.bucket = 0;
            f.currency = Some("CNH".into());
        }
        CounterpartyCredit => {
            f.component = SaCvaComponentV16::Spread;
            f.tenor = Tenor::Y5;
            f.bucket = 2;
            f.sector = Some(3);
            f.quality = Some(SaCvaQualityV16::InvestmentGrade);
            f.name_id = Some("bank".into());
        }
        ReferenceCredit => {
            f.sector = Some(1);
            f.quality = Some(SaCvaQualityV16::InvestmentGrade);
            if !vega {
                f.component = SaCvaComponentV16::Spread;
                f.tenor = Tenor::Parallel;
            }
        }
        Equity => f.sector = Some(1),
        Commodity => {}
    }
    f
}
fn fixture<const Q: usize>(wide: bool) -> SaCvaCollateralBnbSpecV16<Q> {
    let as_of = Date::from_ymd(2026, 1, 1).unwrap();
    let end = Date(as_of.0 + 730);
    let currencies = ["CNY", "CNH", "HKD", "USD"];
    let ncurves = if wide { 4 } else { 1 };
    let ncredit = if wide { 4 } else { 1 };
    let mut values = if wide {
        vec![
            0.025, 0.027, 0.029, 0.031, 0.033, 0.035, 0.037, 0.039, 1.01, 0.92, 7.2, 1.015, 0.925,
            7.22, 0.001, 0.0015, 0.012, 0.014, 0.016, 0.018, 100.0, 0.24, 0.008, 80.0,
        ]
    } else {
        vec![0.025, 0.012, 100.0, 0.24]
    };
    assert_eq!(values.len(), Q);
    let ids: Vec<_> = (0..Q).map(|i| format!("native-quote-{i}")).collect();
    let mut slots: Vec<_> = (0..Q)
        .map(|i| ConvertibleCurveQuoteSlotV14::Spot {
            equity_id: ids[i].clone(),
        })
        .collect();
    let mut curves = Vec::new();
    let mut curve_currencies = Vec::new();
    let coupons = |years: usize| {
        (0..years * 2)
            .map(|i| {
                let a = Date(as_of.0 + (i as i32 * 365) / 2);
                let b = Date(as_of.0 + ((i + 1) as i32 * 365) / 2);
                ConvertibleCurveCouponV14 {
                    accrual_start: a,
                    accrual_end: b,
                    payment_date: b,
                    accrual_fraction: f64::from(b - a) / 365.0,
                }
            })
            .collect::<Vec<_>>()
    };
    for (curve, currency) in currencies.iter().enumerate().take(ncurves) {
        let dates = if wide {
            vec![Date(as_of.0 + 365), end]
        } else {
            vec![end]
        };
        curves.push(ConvertibleCurveBlockV14 {
            id: format!("{currency}-OIS"),
            role: ConvertibleCurveRoleV14::Discount,
            pillar_dates: dates,
        });
        curve_currencies.push((*currency).into());
        for pillar in 0..if wide { 2 } else { 1 } {
            let schedule = coupons(if wide { pillar + 1 } else { 2 });
            slots[if wide { curve * 2 + pillar } else { 0 }] =
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve,
                    pillar,
                    helper: ConvertibleCurveHelperV14::OisSwap {
                        discount_curve: curve,
                        start: as_of,
                        fixed: schedule.clone(),
                        floating: schedule,
                    },
                };
        }
    }
    for (curve, currency) in currencies.iter().enumerate().take(ncredit) {
        curves.push(ConvertibleCurveBlockV14 {
            id: format!("{currency}-CDS"),
            role: ConvertibleCurveRoleV14::Credit {
                issuer_id: format!("counterparty-{curve}"),
                recovery: if curve % 2 == 0 { 0.4 } else { 0.2 },
                discount_curve: curve,
            },
            pillar_dates: vec![end],
        });
        curve_currencies.push((*currency).into());
        slots[if wide { 16 + curve } else { 1 }] = ConvertibleCurveQuoteSlotV14::Pillar {
            curve: ncurves + curve,
            pillar: 0,
            helper: ConvertibleCurveHelperV14::ParCds {
                credit_curve: curve,
                step_in: as_of,
                cash_settlement: as_of,
                coupons: coupons(2),
                accrued_rebate: 0.0,
            },
        };
    }
    let calibration = ConvertibleCurveQuoteSpecV14 {
        as_of,
        currency: ccb::Currency::Other("CNH".into()),
        curves,
        quote_ids: ids.clone(),
        quote_units: vec![1.0; Q],
        slots,
    };
    let bootstrap = ConvertibleCurveBootstrapConfigV14 {
        coordinate_brackets: vec![],
        root_coordinate_tolerance: 1e-10,
        residual_tolerance: 1e-10,
        max_iterations: 100,
        max_scaled_condition: 1e12,
    };
    let mut states: Vec<_> = (0..Q)
        .map(|coordinate| SaCvaStateNodeV16::Quote { coordinate })
        .collect();
    for curve in 0..ncurves {
        states.push(SaCvaStateNodeV16::Discount { curve, years: 2.0 });
    }
    for curve in 0..ncredit {
        states.push(SaCvaStateNodeV16::Survival { curve, years: 2.0 });
    }
    if wide {
        // One-year forward quotes and two-year basis quotes are separate pillars,
        // not incompatible observations of a single constant basis parameter.
        let pull = bootstrap_convertible_curve_quotes_v14::<Q>(
            &calibration,
            std::array::from_fn(|i| values[i]),
            &bootstrap,
        )
        .unwrap();
        use ql_curves::YieldTermStructure;
        for i in 0..3 {
            let d = pull.curves.discount_and_projection[0]
                .discount_factor(1.0)
                .val;
            let f = pull.curves.discount_and_projection[i + 1]
                .discount_factor(1.0)
                .val;
            values[11 + i] = values[8 + i] * f / d * (0.0005f64 * (i + 1) as f64).exp();
        }
        for i in 0..3 {
            let domestic = states.len();
            states.push(SaCvaStateNodeV16::Discount {
                curve: 0,
                years: 1.0,
            });
            let foreign = states.len();
            states.push(SaCvaStateNodeV16::Discount {
                curve: i + 1,
                years: 1.0,
            });
            states.push(SaCvaStateNodeV16::ImpliedBasis {
                forward: 11 + i,
                spot: 8 + i,
                domestic,
                foreign,
                years: 1.0,
            });
        }
        for i in 0..2 {
            states.push(SaCvaStateNodeV16::FxForward {
                spot: 8 + i,
                domestic: Q,
                foreign: Q + i + 1,
                basis: 14 + i,
                years: 2.0,
            });
        }
    }
    let factors: Vec<_> = [
        SaCvaRiskClassV16::InterestRate,
        SaCvaRiskClassV16::ForeignExchange,
        SaCvaRiskClassV16::CounterpartyCredit,
        SaCvaRiskClassV16::ReferenceCredit,
        SaCvaRiskClassV16::Equity,
        SaCvaRiskClassV16::Commodity,
    ]
    .into_iter()
    .flat_map(|c| {
        [false, true]
            .into_iter()
            .filter(move |v| !(*v && c == SaCvaRiskClassV16::CounterpartyCredit))
            .map(move |v| factor(c, v))
    })
    .collect();
    let legal_sets = currencies
        .iter()
        .enumerate()
        .map(|(i, ccy)| SaCvaLegalSetV16 {
            id: format!("csa-{ccy}"),
            counterparty: format!("counterparty-{}", if i == 3 { 0 } else { i % 2 }),
            own_party: "desk".into(),
            currency: (*ccy).into(),
            governing_agreement: "ISDA/CSA and approved novation".into(),
            ccr_risk_weight: if i == 1 { 0.0 } else { 0.2 + 0.1 * i as f64 },
            ba_sector: if i % 2 == 0 {
                BaCvaSectorV16::Financial
            } else {
                BaCvaSectorV16::TechnologyTelecom
            },
            quality: SaCvaQualityV16::InvestmentGrade,
            maturity: 5.0,
            margined: true,
            mpor_years: 0.04,
            threshold: 0.0,
            mta: 0.0,
            nica: 0.0,
            collateral_cap: 20000.0,
        })
        .collect::<Vec<_>>();
    let eq = if wide { 20 } else { 2 };
    let vol = if wide { 21 } else { 3 };
    let mut units = Vec::new();
    for i in 0..3 {
        let df = Q + i % ncurves;
        let survival = Q + ncurves + i % ncredit;
        let sensitivities = factors
            .iter()
            .enumerate()
            .map(|(k, f)| {
                let coefficient = if f.risk_class == SaCvaRiskClassV16::CounterpartyCredit {
                    4000.0
                } else {
                    10.0 * (k + 1) as f64
                };
                let mut powers = vec![(df, 1), (survival, 1), (eq, 1), (vol, 2)];
                if wide && f.risk_class == SaCvaRiskClassV16::ForeignExchange {
                    powers.push((states.len() - 1, 1));
                }
                (f.factor_id.clone(), monomial(coefficient, powers))
            })
            .collect();
        units.push(SaCvaUnitV16Model {
            id: format!("trade-{i}"),
            legal_set: legal_sets[i].id.clone(),
            lots: 4,
            face: 100000.0,
            maturity: 5.0,
            asset_class: SaCcrAssetClass::Fx {
                pair: format!("{}/USD", currencies[i]),
            },
            is_long: true,
            option: None,
            mtm: SaCvaAnalyticValueV16::constant(1000.0 + 200.0 * i as f64),
            accounting_cva: SaCvaAnalyticValueV16(vec![
                SaCvaAnalyticTermV16 {
                    coefficient: 3000.0,
                    powers: vec![(df, 1), (vol, 2)],
                },
                SaCvaAnalyticTermV16 {
                    coefficient: -3000.0,
                    powers: vec![(df, 1), (survival, 1), (vol, 2)],
                },
            ]),
            accounting_dva: monomial(0.02, vec![(df, 1), (eq, 1)]),
            sensitivities,
            market_rwa: monomial(1.0, vec![(eq, 1)]),
        });
    }
    for i in 0..4 {
        let mut u = units[i % 3].clone();
        u.id = format!("provider-{i}");
        u.lots = 0;
        u.face = 5000.0;
        u.mtm = SaCvaAnalyticValueV16::constant(20.0);
        u.accounting_cva = monomial(0.1, vec![(vol, 2), (eq, 1)]);
        u.accounting_dva = SaCvaAnalyticValueV16::constant(0.05);
        u.sensitivities
            .iter_mut()
            .for_each(|(_, e)| e.0.iter_mut().for_each(|t| t.coefficient *= 0.002));
        units.push(u);
    }
    let hedge_specs = (0..3)
        .map(|i| SaCvaHedgeV16 {
            trade_id: format!("hedge-{i}"),
            kind: [
                SaCvaHedgeKindV16::SingleNameCds,
                SaCvaHedgeKindV16::IndexCds,
                SaCvaHedgeKindV16::MarketRisk,
            ][i],
            recognition: SaCvaHedgeRecognitionV16::EligibleExternalWhole,
            credit_designation: (i < 2).then_some(SaCvaRiskClassV16::CounterpartyCredit),
        })
        .collect();
    let hedges = (0..3)
        .map(|i| SaCvaHedgeTradeV16 {
            trade_id: format!("hedge-{i}"),
            provider_unit: format!("provider-{i}"),
            sensitivities: factors
                .iter()
                .filter(|f| {
                    if i < 2 {
                        f.risk_class == SaCvaRiskClassV16::CounterpartyCredit
                    } else {
                        !matches!(
                            f.risk_class,
                            SaCvaRiskClassV16::CounterpartyCredit
                                | SaCvaRiskClassV16::ReferenceCredit
                        )
                    }
                })
                .map(|f| {
                    (
                        f.factor_id.clone(),
                        monomial(if i < 2 { 90000.0 } else { 4000.0 }, vec![(Q, 1), (vol, 1)]),
                    )
                })
                .collect(),
            execution_pv_per_lot: monomial(if i < 2 { 8.0 } else { 3.0 }, vec![(eq, 1), (vol, 1)]),
            index: (i == 1).then_some(SaCvaIndexSpecV16 {
                risk_class: SaCvaRiskClassV16::CounterpartyCredit,
                risk_type: SaCvaRiskTypeV16::Delta,
                use_qualified_treatment: true,
                delta_qualified: true,
                constituent_sector_weights: vec![(3, 0.6), (6, 0.4)],
            }),
        })
        .collect();
    let assets = [
        (CollateralKindV16::Cash, CollateralTreatmentV16::Cash),
        (
            CollateralKindV16::SovereignCgb,
            CollateralTreatmentV16::SovereignHighGradeOrZeroRw,
        ),
        (
            CollateralKindV16::PolicyBank,
            CollateralTreatmentV16::SovereignHighGradeOrZeroRw,
        ),
        (
            CollateralKindV16::AaCorpBond,
            CollateralTreatmentV16::OtherIssuerAa,
        ),
        (
            CollateralKindV16::MainIndexEquity,
            CollateralTreatmentV16::MainIndexEquity,
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (kind, treatment))| SaCvaCollateralAssetV16 {
        id: format!("asset-{i}"),
        owner: "desk".into(),
        custodian: "custodian".into(),
        inventory: if i == 3 { 200.0 } else { 120.0 },
        encumbered: if i == 0 { 20.0 } else { 0.0 },
        segregated: false,
        reusable: true,
        nfra_annex7_eligible: i != 3,
        eligible_sets: legal_sets.iter().map(|s| s.id.clone()).collect(),
        terms: CollateralTermsV16 {
            kind,
            treatment,
            collateral_currency: currencies[i % 4].into(),
            exposure_currency: "CNY".into(),
            residual_maturity_years: 3.0,
            remargin_interval_business_days: 1,
            minimum_holding_period_business_days: 10,
        },
        price_reporting: if i == 4 {
            monomial(1.0, vec![(eq, 1)])
        } else {
            SaCvaAnalyticValueV16::constant(100.0)
        },
        protection_method: if i == 3 {
            SaCvaProtectionMethodV16::ComprehensiveSft
        } else {
            SaCvaProtectionMethodV16::DerivativeMargin
        },
        protection_original_years: 5.0,
        protection_residual_years: if i == 3 { 1.0 } else { 5.0 },
        termination_years: None,
    })
    .collect();
    let choices = if wide { 4 } else { 2 };
    let bundles = (0..choices)
        .map(|j| {
            vec![
                SaCvaCollateralAllocationV16 {
                    asset: "asset-0".into(),
                    legal_set: legal_sets[0].id.clone(),
                    units: (j * 35) as f64,
                },
                SaCvaCollateralAllocationV16 {
                    asset: "asset-1".into(),
                    legal_set: legal_sets[1].id.clone(),
                    units: (30 + j * 20) as f64,
                },
                SaCvaCollateralAllocationV16 {
                    asset: "asset-2".into(),
                    legal_set: legal_sets[2].id.clone(),
                    units: (20 + j * 15) as f64,
                },
                SaCvaCollateralAllocationV16 {
                    asset: "asset-4".into(),
                    legal_set: legal_sets[0].id.clone(),
                    units: (j * 10) as f64,
                },
            ]
        })
        .collect();
    let im_factors = factors
        .iter()
        .map(|f| SensitivityImFactor {
            id: f.factor_id.clone(),
            risk_weight: 0.005,
            concentration_threshold: Some(50000.0),
        })
        .collect();
    let correlation: Vec<Vec<_>> = (0..factors.len())
        .map(|i| {
            (0..factors.len())
                .map(|j| if i == j { 1.0 } else { 0.1 })
                .collect()
        })
        .collect();
    SaCvaCollateralBnbSpecV16 {
        context: SaCvaCollateralContextV16 {
            as_of,
            scenario_tag: "Normal".into(),
            reporting_currency: "CNY".into(),
            parameter_version: SA_CVA_PARAMETER_VERSION_V16.into(),
            quotes: ids
                .into_iter()
                .zip(values)
                .map(|(id, raw_value)| SaCvaQuoteCoordinateV16 {
                    id,
                    raw_value,
                    unit: 1.0,
                    display_bump: 1e-4,
                })
                .collect(),
            graph: SaCvaScheduledGraphV16 {
                calibration,
                bootstrap,
                curve_currencies,
                states,
            },
            sa_cva: SaCvaSpecV16::new("CNY", factors, hedge_specs),
            legal_sets,
            units,
            hedges,
            assets,
            transformation: Some(SaCvaTransformationV16 {
                input_asset: "asset-3".into(),
                output_asset: "asset-0".into(),
                input_per_unit: 80.0,
                output_per_unit: 35.0,
                provider_unit: "provider-3".into(),
                financing_principal: 3500.0,
                funding_and_fee_pv: monomial(10.0, vec![(Q, 1)]),
                max_units: 3,
                method: SaCvaProtectionMethodV16::ComprehensiveSft,
                haircut_floor_supported: true,
            }),
            novation: Some(SaCvaNovationV16 {
                unit: "trade-0".into(),
                destination: "csa-USD".into(),
                consent: true,
                max_lots: 3,
                execution_pv_per_lot: SaCvaAnalyticValueV16::constant(1.5),
            }),
            domain: SaCvaDecisionDomainV16 {
                single_name_lots: (0..choices).map(i64::from).collect(),
                index_lots: (0..choices).map(i64::from).collect(),
                market_lots: (0..choices).map(i64::from).collect(),
                collateral_bundles: bundles,
                // The small grid includes an inventory-infeasible upgrade so it
                // exercises resource pruning as well as all six decision axes.
                upgrade_units: if wide {
                    (0..choices).collect()
                } else {
                    vec![0, 1, 3]
                },
                novation_lots: (0..choices).collect(),
            },
            economics: SaCvaEconomicsV16 {
                profile: RegulatoryProfileV15::BaselIII2023,
                collateral_profile: CollateralProfileV16::BaselIII2023,
                capital_ratio: 0.08,
                discounted_hurdle_annuity: 0.3,
                funding_annuity: 0.04,
                im_funding_annuity: 0.03,
                capital_cap: 400000.0,
                im_cap: 25000.0,
                im_model: CheckedSensitivityImModel::new(im_factors, &correlation).unwrap(),
                im_version: "checked concentration sensitivity-IM proxy v16".into(),
                unallocated_market_rwa: SaCvaAnalyticValueV16::constant(0.0),
                repriced_curvature: false,
            },
        },
    }
}
fn measured<const Q: usize>(spec: SaCvaCollateralBnbSpecV16<Q>, reversed: bool) -> ComparisonRow {
    let p =
        prepare_sa_cva_collateral_grid_v16(&spec).expect("Suite 165 common scheduled preparation");
    let a = solve_sa_cva_collateral_exhaustive_v16(&p, usize::MAX).unwrap();
    let b = solve_sa_cva_collateral_bnb_v16(&p, usize::MAX).unwrap();
    let parity = compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(parity.financial_bits_equal);
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);
    let (warmup_iters, samples) = configured_counts(2, 7);
    let mut row = run_comparison_ordered(
        "165_sa_cva_collateral_hedge_bnb_v16",
        "Prepared scheduled-XCY joint SA-CVA/SA-CCR, sensitivity-IM proxy and financed collateral search + full winner quote risk",
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        0.0,
        reversed,
        || {
            let report = solve_sa_cva_collateral_exhaustive_v16(&p, usize::MAX).unwrap();
            std::hint::black_box(&report);
            report.winner.as_ref().unwrap().outputs[14].val
        },
        || {
            let report = solve_sa_cva_collateral_bnb_v16(&p, usize::MAX).unwrap();
            std::hint::black_box(&report);
            report.winner.as_ref().unwrap().outputs[14].val
        },
    );
    row.category = "8".to_owned();
    row
}
pub fn benchmark_sa_cva_collateral_bnb_v16(scale: usize) -> ComparisonRow {
    benchmark_sa_cva_collateral_bnb_v16_ordered(scale, false)
}
pub fn benchmark_sa_cva_collateral_bnb_v16_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    if scale >= 5 {
        measured(fixture::<24>(true), reversed)
    } else {
        measured(fixture::<4>(false), reversed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn small_joint_fixture_has_real_axes_and_full_financial_parity() {
        let p = prepare_sa_cva_collateral_grid_v16(&fixture::<4>(false)).unwrap();
        assert_eq!(p.cardinality(), 96);
        let a = solve_sa_cva_collateral_exhaustive_v16(&p, p.cardinality()).unwrap();
        let b = solve_sa_cva_collateral_bnb_v16(&p, p.cardinality()).unwrap();
        let parity = compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
        assert_eq!(parity.parity_diff, 0.0);
        assert!(parity.financial_bits_equal);
        assert!(a.winner.is_some());
        assert!(b.pruned_leaves > 0);
    }
}
