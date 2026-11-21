use ql_xva::sa_ccr_capital_v15::RegulatoryProfileV15;
use ql_xva::sa_cva_v16::*;

type SaCvaEvaluatorFn<T> = fn(
    &PreparedSaCvaV16,
    SaCvaInputV16<'_, T>,
    &mut SaCvaWorkspaceV16<T>,
) -> Result<SaCvaTotalsV16<T>, SaCvaErrorV16>;

const _: fn(&SaCvaSpecV16) -> Result<PreparedSaCvaV16, SaCvaErrorV16> = prepare_sa_cva_v16;
const _: SaCvaEvaluatorFn<f64> = try_evaluate_sa_cva_v16::<f64>;
const _: SaCvaEvaluatorFn<ql_ad::Dual2<2>> = try_evaluate_sa_cva_v16::<ql_ad::Dual2<2>>;
const _: fn(RegulatoryProfileV15, BaCvaSectorV16, SaCvaQualityV16) -> f64 = ba_cva_risk_weight_v16;
const _: fn(&SaCvaIndexSpecV16) -> Result<SaCvaIndexMappingV16, SaCvaErrorV16> =
    resolve_sa_cva_index_mapping_v16;
const _: fn(
    CollateralProfileV16,
    &CollateralTermsV16,
) -> Result<CollateralHaircutsV16, SaCvaErrorV16> = supervisory_collateral_haircuts_v16;

use ql_ad::{Dual, Dual2, Real};

fn factor(class: SaCvaRiskClassV16, risk_type: SaCvaRiskTypeV16, bucket: u16) -> SaCvaFactorV16 {
    use SaCvaComponentV16::*;
    use SaCvaRiskClassV16::*;
    use SaCvaTenorV16 as Tenor;
    let vega = risk_type == SaCvaRiskTypeV16::Vega;
    let mut f = SaCvaFactorV16 {
        factor_id: format!("{class:?}/{risk_type:?}/{bucket}"),
        risk_class: class,
        risk_type,
        unit: if !vega && matches!(class, InterestRate | CounterpartyCredit | ReferenceCredit) {
            SaCvaUnitV16::CashPerAbsoluteMove
        } else {
            SaCvaUnitV16::CashPerRelativeMove
        },
        component: if vega { Volatility } else { Spot },
        currency: None,
        bucket,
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
            f.currency = Some("USD".into());
            f.tenor = if vega { Tenor::Parallel } else { Tenor::Y1 };
            if !vega {
                f.component = Yield;
            }
        }
        ForeignExchange => f.currency = Some("EUR".into()),
        CounterpartyCredit => {
            f.component = Spread;
            f.tenor = Tenor::Y1;
            f.name_id = Some(format!("cp{bucket}"));
            f.quality = Some(SaCvaQualityV16::InvestmentGrade);
            if bucket == 8 {
                f.qualified_index = true;
                f.index_series = Some("s1".into());
            } else {
                f.sector = Some(if bucket == 1 { 1 } else { (bucket + 1) as u8 });
            }
        }
        ReferenceCredit => {
            f.tenor = if vega { Tenor::None } else { Tenor::Parallel };
            if !vega {
                f.component = Spread;
            }
            match bucket {
                1..=7 => {
                    f.sector = Some(bucket as u8);
                    f.quality = Some(SaCvaQualityV16::InvestmentGrade);
                }
                8..=14 => {
                    f.sector = Some((bucket - 7) as u8);
                    f.quality = Some(SaCvaQualityV16::HighYieldOrUnrated);
                }
                15 => f.sector = Some(8),
                16 | 17 => {
                    f.qualified_index = true;
                    f.quality = Some(if bucket == 16 {
                        SaCvaQualityV16::InvestmentGrade
                    } else {
                        SaCvaQualityV16::HighYieldOrUnrated
                    });
                }
                _ => {}
            }
        }
        Equity => {
            f.sector = if bucket <= 8 {
                Some(((bucket - 1) % 4 + 1) as u8)
            } else {
                None
            };
            f.qualified_index = bucket >= 12;
        }
        Commodity => {}
    }
    f
}
fn hedge(id: &str) -> SaCvaHedgeV16 {
    SaCvaHedgeV16 {
        trade_id: id.into(),
        kind: SaCvaHedgeKindV16::MarketRisk,
        recognition: SaCvaHedgeRecognitionV16::EligibleExternalWhole,
        credit_designation: None,
    }
}
fn prepared(factors: Vec<SaCvaFactorV16>, hedges: Vec<SaCvaHedgeV16>) -> PreparedSaCvaV16 {
    prepare_sa_cva_v16(&SaCvaSpecV16::new("USD", factors, hedges)).unwrap()
}
fn eval<T: Real>(p: &PreparedSaCvaV16, cva: &[T], hedges: &[T]) -> SaCvaTotalsV16<T> {
    try_evaluate_sa_cva_v16(
        p,
        SaCvaInputV16 { cva, hedges },
        &mut SaCvaWorkspaceV16::new(p),
    )
    .unwrap()
}
fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() <= 3e-13 * y.abs().max(1e-290),
        "{x:e} != {y:e}"
    );
}

#[test]
fn frozen_interface_classes_defaults_and_empty() {
    let p = prepared(vec![], vec![]);
    assert_eq!(p.classes().len(), 11);
    assert_eq!(p.spec().m_cva, 1.0);
    assert_eq!(DEFAULT_M_CVA_V16, 1.0);
    assert_eq!(DS_CVA_V16, 0.65);
    assert_eq!(SA_CVA_HEDGE_DISALLOWANCE_R_V16, 0.01);
    assert_eq!(
        SA_CVA_PARAMETER_VERSION_V16,
        "Basel-MAR50-2023-01-01/2020-07-08"
    );
    let r = eval::<f64>(&p, &[], &[]);
    assert_eq!(r.total.to_bits(), 0.0f64.to_bits());
    assert!(!r.non_differentiable);
    assert!(matches!(
        prepare_sa_cva_v16(&SaCvaSpecV16::new(
            "USD",
            vec![factor(
                SaCvaRiskClassV16::CounterpartyCredit,
                SaCvaRiskTypeV16::Vega,
                1
            )],
            vec![]
        )),
        Err(SaCvaErrorV16::InvalidFactor(_))
    ));
}

#[test]
fn one_factor_whole_hedges_net_disallowance_and_overhedging() {
    let f = factor(
        SaCvaRiskClassV16::ForeignExchange,
        SaCvaRiskTypeV16::Vega,
        0,
    );
    let p = prepared(vec![f.clone()], vec![]);
    let r = eval(&p, &[-5.0], &[]);
    assert_eq!(r.total, 5.0);
    assert!(!r.non_differentiable);
    assert_eq!(r.rwa, 62.5);
    let p = prepared(vec![f.clone()], vec![hedge("h")]);
    close(eval(&p, &[5.0], &[5.0]).total, 0.5);
    close(eval(&p, &[5.0], &[7.0]).total, (4.0f64 + 0.49).sqrt());
    let p = prepared(vec![f], vec![hedge("h"), hedge("offset")]);
    assert_eq!(eval(&p, &[5.0], &[7.0, -7.0]).total, 5.0);
    let mut w = SaCvaWorkspaceV16::new(&p);
    try_evaluate_sa_cva_v16(
        &p,
        SaCvaInputV16 {
            cva: &[5.0],
            hedges: &[7.0, -7.0],
        },
        &mut w,
    )
    .unwrap();
    assert_eq!(w.bucket_numbers()[0].hedge_square_sum, 0.0);
}

#[test]
fn intra_rho_cross_gamma_and_multiplier_hand_oracles() {
    let a = factor(SaCvaRiskClassV16::InterestRate, SaCvaRiskTypeV16::Vega, 0);
    let mut b = a.clone();
    b.factor_id = "inflation".into();
    b.component = SaCvaComponentV16::InflationVolatility;
    let p = prepared(vec![a, b], vec![]);
    close(eval(&p, &[3.0, -4.0], &[]).total, (25.0_f64 - 9.6).sqrt());
    assert_eq!(p.buckets()[0].rho, vec![1.0, 0.4, 0.4, 1.0]);
    let a = factor(
        SaCvaRiskClassV16::ForeignExchange,
        SaCvaRiskTypeV16::Vega,
        0,
    );
    let mut b = a.clone();
    b.factor_id = "JPY".into();
    b.currency = Some("JPY".into());
    let p = prepared(vec![b, a], vec![]);
    close(eval(&p, &[3.0, -4.0], &[]).total, (25.0_f64 - 14.4).sqrt());
    assert_eq!(p.buckets()[0].factor_indices, vec![1]);
    let mut spec = p.spec().clone();
    spec.m_cva = 1.25;
    close(
        eval(&prepare_sa_cva_v16(&spec).unwrap(), &[3.0, -4.0], &[]).total,
        1.25 * eval(&p, &[3.0, -4.0], &[]).total,
    );
}

#[test]
fn class_additivity_covers_six_delta_five_vega() {
    use SaCvaRiskClassV16::*;
    let mut factors = Vec::new();
    for c in [
        InterestRate,
        ForeignExchange,
        CounterpartyCredit,
        ReferenceCredit,
        Equity,
        Commodity,
    ] {
        for t in [SaCvaRiskTypeV16::Delta, SaCvaRiskTypeV16::Vega] {
            if c == CounterpartyCredit && t == SaCvaRiskTypeV16::Vega {
                continue;
            }
            factors.push(factor(
                c,
                t,
                if matches!(c, InterestRate | ForeignExchange) {
                    0
                } else {
                    1
                },
            ));
        }
    }
    let p = prepared(factors, vec![]);
    let r = eval(&p, &[1.0; 11], &[]);
    close(r.total, p.risk_weights().iter().sum());
    assert_eq!(r.vega_by_class[2].to_bits(), 0.0_f64.to_bits());
    close(r.total, r.delta + r.vega);
}

#[test]
fn sa_cva_analytic_dual_dual2_tape_jets() {
    let p = prepared(
        vec![factor(
            SaCvaRiskClassV16::ForeignExchange,
            SaCvaRiskTypeV16::Vega,
            0,
        )],
        vec![hedge("h")],
    );
    let r = eval(
        &p,
        &[Dual::<4>::variable(5.0, 0)],
        &[Dual::variable(2.0, 1)],
    );
    let k = (9.0_f64 + 0.04).sqrt();
    close(r.total.val, k);
    close(r.total.d[0], 3.0 / k);
    close(r.total.d[1], -2.98 / k);
    let r = eval(
        &p,
        &[Dual2::<2>::variable(5.0, 0)],
        &[Dual2::variable(2.0, 1)],
    );
    close(r.total.d2[0][0], 0.04 / k.powi(3));
    close(r.total.d2[0][1], -0.1 / k.powi(3));
    close(r.total.d2[1][1], 0.25 / k.powi(3));
    let _guard = ql_ad::TapeScope::guard();
    let (c, h) = ql_ad::TapeScope::with_active(|tape| (tape.variable(5.0), tape.variable(2.0)));
    let r = eval(&p, &[c], &[h]);
    close(r.total.val, k);
    let grad = ql_ad::TapeScope::gradient_from(r.total);
    close(grad.gradient(c), 3.0 / k);
    close(grad.gradient(h), -2.98 / k);
}

#[test]
fn zero_norms_psd_nullspace_caps_and_poison() {
    let f = factor(
        SaCvaRiskClassV16::CounterpartyCredit,
        SaCvaRiskTypeV16::Delta,
        1,
    );
    let mut g = f.clone();
    g.factor_id = "second".into();
    g.sector = Some(2); // Same spread coordinate cannot be split by conflicting sector metadata.
    assert!(matches!(
        prepare_sa_cva_v16(&SaCvaSpecV16::new("USD", vec![f, g], vec![])),
        Err(SaCvaErrorV16::InvalidFactor(_))
    ));
    let p = prepared(
        vec![factor(
            SaCvaRiskClassV16::ForeignExchange,
            SaCvaRiskTypeV16::Vega,
            0,
        )],
        vec![],
    );
    let r = eval(&p, &[Dual::<4>::variable(0.0, 0)], &[]);
    assert!(r.non_differentiable);
    assert!(r.total.all_lanes_finite());
    let r = eval(
        &p,
        &[Dual2::<2> {
            val: 0.0,
            d1: [0.0; 2],
            d2: [[1.0, 0.0], [0.0, 0.0]],
        }],
        &[],
    );
    assert!(r.non_differentiable);
    assert!(r.total.all_lanes_finite());
    let mut w = SaCvaWorkspaceV16::new(&p);
    let poison = Dual2::<2> {
        val: 0.0,
        d1: [0.0; 2],
        d2: [[f64::NAN, 0.0], [0.0, 0.0]],
    };
    assert!(matches!(
        try_evaluate_sa_cva_v16(
            &p,
            SaCvaInputV16 {
                cva: &[poison],
                hedges: &[]
            },
            &mut w
        ),
        Err(SaCvaErrorV16::NonFinite(_))
    ));
    assert!(w.bucket_numbers().is_empty());
    // A nonstructural clamp contact at w2=0 has competing jets.
    let a = factor(SaCvaRiskClassV16::InterestRate, SaCvaRiskTypeV16::Vega, 0);
    let mut b = a.clone();
    b.factor_id = "infl".into();
    b.component = SaCvaComponentV16::InflationVolatility;
    let p = prepared(vec![a, b], vec![]);
    assert!(eval(&p, &[1.0, 0.0], &[]).non_differentiable);
}

#[test]
fn scale_before_squares_and_workspace_shape_failure() {
    let p = prepared(
        vec![factor(
            SaCvaRiskClassV16::ForeignExchange,
            SaCvaRiskTypeV16::Vega,
            0,
        )],
        vec![],
    );
    for x in [1e-200, 1e200] {
        close(eval(&p, &[x], &[]).total, x);
    }
    let mut w = SaCvaWorkspaceV16::new(&p);
    try_evaluate_sa_cva_v16(
        &p,
        SaCvaInputV16 {
            cva: &[1.0],
            hedges: &[],
        },
        &mut w,
    )
    .unwrap();
    assert!(
        try_evaluate_sa_cva_v16(
            &p,
            SaCvaInputV16 {
                cva: &[],
                hedges: &[]
            },
            &mut w
        )
        .is_err()
    );
    assert!(w.bucket_numbers().is_empty());
    let empty = prepared(vec![], vec![]);
    assert_eq!(
        try_evaluate_sa_cva_v16(
            &empty,
            SaCvaInputV16 {
                cva: &[],
                hedges: &[]
            },
            &mut w
        )
        .unwrap()
        .total,
        0.0
    );
    let p = prepared(p.spec().factors.clone(), vec![hedge("h")]);
    assert!(matches!(
        try_evaluate_sa_cva_v16(
            &p,
            SaCvaInputV16 {
                cva: &[1e200],
                hedges: &[1e200]
            },
            &mut w
        ),
        Err(SaCvaErrorV16::Numerical(_))
    ));
}

#[test]
fn all_ir_weights_tenors_and_correlations() {
    let mut fs = Vec::new();
    for tenor in [
        SaCvaTenorV16::Y1,
        SaCvaTenorV16::Y2,
        SaCvaTenorV16::Y5,
        SaCvaTenorV16::Y10,
        SaCvaTenorV16::Y30,
    ] {
        let mut f = factor(SaCvaRiskClassV16::InterestRate, SaCvaRiskTypeV16::Delta, 0);
        f.tenor = tenor;
        f.factor_id = format!("{tenor:?}");
        fs.push(f);
    }
    let mut inflation = fs[0].clone();
    inflation.factor_id = "infl".into();
    inflation.component = SaCvaComponentV16::Inflation;
    inflation.tenor = SaCvaTenorV16::Parallel;
    fs.push(inflation);
    let p = prepared(fs, vec![]);
    assert_eq!(
        p.risk_weights(),
        &[0.0111, 0.0093, 0.0074, 0.0074, 0.0074, 0.0111]
    );
    let rho = &p.buckets()[0].rho;
    assert_eq!(
        [rho[1], rho[2], rho[3], rho[4], rho[5]],
        [0.91, 0.72, 0.55, 0.31, 0.4]
    );
    assert_eq!(
        [rho[8], rho[9], rho[10], rho[15], rho[16], rho[22]],
        [0.87, 0.72, 0.45, 0.91, 0.68, 0.83]
    );
    for currency in ["USD", "EUR", "GBP", "AUD", "CAD", "SEK", "JPY"] {
        let mut f = p.spec().factors[0].clone();
        f.currency = Some(currency.into());
        assert_eq!(prepared(vec![f], vec![]).risk_weights(), &[0.0111]);
    }
    let mut f = p.spec().factors[0].clone();
    f.currency = Some("CNY".into());
    f.tenor = SaCvaTenorV16::Parallel;
    assert_eq!(prepared(vec![f.clone()], vec![]).risk_weights(), &[0.0158]);
    f.tenor = SaCvaTenorV16::Y1;
    assert!(prepare_sa_cva_v16(&SaCvaSpecV16::new("USD", vec![f.clone()], vec![])).is_err());
    assert_eq!(
        prepare_sa_cva_v16(&SaCvaSpecV16::new("CNY", vec![f], vec![]))
            .unwrap()
            .risk_weights(),
        &[0.0111]
    );
}

#[test]
fn credit_tables_and_index_correlation_exceptions() {
    use SaCvaRiskClassV16::*;
    for (quality, expected) in [
        (
            SaCvaQualityV16::InvestmentGrade,
            [0.005, 0.01, 0.05, 0.03, 0.03, 0.02, 0.015, 0.05, 0.015],
        ),
        (
            SaCvaQualityV16::HighYieldOrUnrated,
            [0.02, 0.04, 0.12, 0.07, 0.085, 0.055, 0.05, 0.12, 0.05],
        ),
    ] {
        let mut fs = Vec::new();
        for i in 0..9 {
            let mut f = factor(
                CounterpartyCredit,
                SaCvaRiskTypeV16::Delta,
                if i < 2 { 1 } else { i as u16 },
            );
            f.factor_id = format!("cc{i}");
            f.name_id = Some(format!("n{i}"));
            f.quality = Some(quality);
            if i < 8 {
                f.sector = Some((i + 1) as u8);
            }
            fs.push(f);
        }
        assert_eq!(prepared(fs, vec![]).risk_weights(), &expected);
    }
    let p = prepared(
        (1..=17)
            .map(|b| factor(ReferenceCredit, SaCvaRiskTypeV16::Delta, b))
            .collect(),
        vec![],
    );
    assert_eq!(
        p.risk_weights(),
        &[
            0.005, 0.01, 0.05, 0.03, 0.03, 0.02, 0.015, 0.02, 0.04, 0.12, 0.07, 0.085, 0.055, 0.05,
            0.12, 0.015, 0.05
        ]
    );
    let g = &p
        .classes()
        .iter()
        .find(|c| c.risk_class == ReferenceCredit && c.risk_type == SaCvaRiskTypeV16::Delta)
        .unwrap()
        .gamma;
    assert_eq!(g[7], 0.5);
    assert_eq!(g[8], 0.375);
    assert_eq!(g[15], 0.45);
    assert_eq!(g[16], 0.45);
    assert_eq!(g[15 * 17 + 16], 0.75);
    for i in 0..17 {
        if i != 14 {
            assert_eq!(g[i * 17 + 14], 0.0);
        }
    }
    let p = prepared(
        (1..=8)
            .map(|b| factor(CounterpartyCredit, SaCvaRiskTypeV16::Delta, b))
            .collect(),
        vec![],
    );
    let g = &p
        .classes()
        .iter()
        .find(|c| c.risk_class == CounterpartyCredit)
        .unwrap()
        .gamma;
    assert_eq!(&g[1..8], &[0.10, 0.20, 0.25, 0.20, 0.15, 0.0, 0.45]);
    assert_eq!(g[6 * 8 + 7], 0.0);
}

#[test]
fn name_quality_tenor_and_qualified_index_rho() {
    let a = factor(
        SaCvaRiskClassV16::CounterpartyCredit,
        SaCvaRiskTypeV16::Delta,
        2,
    );
    let mut b = a.clone();
    b.factor_id = "b".into();
    b.tenor = SaCvaTenorV16::Y5;
    b.quality = Some(SaCvaQualityV16::HighYieldOrUnrated);
    b.name_id = Some("other".into());
    close(
        prepared(vec![a.clone(), b.clone()], vec![]).buckets()[0].rho[1],
        0.9 * 0.5 * 0.8,
    );
    let mut a = a;
    a.legal_group_id = Some("group".into());
    b.legal_group_id = a.legal_group_id.clone();
    close(
        prepared(vec![a, b], vec![]).buckets()[0].rho[1],
        0.9 * 0.9 * 0.8,
    );
    let a = factor(
        SaCvaRiskClassV16::CounterpartyCredit,
        SaCvaRiskTypeV16::Delta,
        8,
    );
    let mut b = a.clone();
    b.factor_id = "second".into();
    b.index_series = Some("s2".into());
    assert_eq!(
        prepared(vec![a.clone(), b.clone()], vec![]).buckets()[0].rho[1],
        0.9
    );
    b.name_id = Some("other index".into());
    assert_eq!(prepared(vec![a, b], vec![]).buckets()[0].rho[1], 0.8);
}

#[test]
fn equity_commodity_delta_vega_tables() {
    use SaCvaRiskClassV16::*;
    for (class, weights) in [
        (
            Equity,
            vec![
                0.55, 0.60, 0.45, 0.55, 0.30, 0.35, 0.40, 0.50, 0.70, 0.50, 0.70, 0.15, 0.25,
            ],
        ),
        (
            Commodity,
            vec![
                0.30, 0.35, 0.60, 0.80, 0.40, 0.45, 0.20, 0.35, 0.25, 0.35, 0.50,
            ],
        ),
    ] {
        let p = prepared(
            (1..=weights.len())
                .map(|b| factor(class, SaCvaRiskTypeV16::Delta, b as u16))
                .collect(),
            vec![],
        );
        assert_eq!(p.risk_weights(), weights);
        let p = prepared(
            (1..=weights.len())
                .map(|b| factor(class, SaCvaRiskTypeV16::Vega, b as u16))
                .collect(),
            vec![],
        );
        for (b, &rw) in p.risk_weights().iter().enumerate() {
            assert_eq!(
                rw,
                if class == Equity && (b < 8 || b == 11) {
                    0.78
                } else {
                    1.0
                }
            );
        }
        let gamma = &p
            .classes()
            .iter()
            .find(|c| c.risk_class == class && c.risk_type == SaCvaRiskTypeV16::Vega)
            .unwrap()
            .gamma;
        let n = weights.len();
        for i in 0..n {
            if i != 10 {
                assert_eq!(gamma[i * n + 10], 0.0);
            }
        }
        if class == Equity {
            assert_eq!(gamma[11 * n + 12], 0.75);
            assert_eq!(gamma[11], 0.45);
            assert_eq!(gamma[1], 0.15);
        } else {
            assert_eq!(gamma[1], 0.20);
        }
    }
}

#[test]
fn typed_ba_table_both_profiles() {
    use BaCvaSectorV16::*;
    for profile in [
        RegulatoryProfileV15::BaselIII2023,
        RegulatoryProfileV15::NfraOrder4_2023,
    ] {
        assert_eq!(profile.default_ig_financial_cva_rw(), 0.05);
        for ((sector, ig), hy) in [
            Sovereign,
            PublicSector,
            Financial,
            BasicMaterialsEnergyIndustrial,
            ConsumerTransport,
            TechnologyTelecom,
            HealthcareUtilitiesProfessional,
            Other,
        ]
        .into_iter()
        .zip([0.005, 0.01, 0.05, 0.03, 0.03, 0.02, 0.015, 0.05])
        .zip([0.02, 0.04, 0.12, 0.07, 0.085, 0.055, 0.05, 0.12])
        {
            assert_eq!(
                ba_cva_risk_weight_v16(profile, sector, SaCvaQualityV16::InvestmentGrade),
                ig
            );
            assert_eq!(
                ba_cva_risk_weight_v16(profile, sector, SaCvaQualityV16::HighYieldOrUnrated),
                hy
            );
        }
    }
}

#[test]
fn index_strict_concentration_and_validation() {
    let mut s = SaCvaIndexSpecV16 {
        risk_class: SaCvaRiskClassV16::ReferenceCredit,
        risk_type: SaCvaRiskTypeV16::Delta,
        use_qualified_treatment: true,
        delta_qualified: true,
        constituent_sector_weights: vec![(3, 0.5), (3, 0.25), (4, 0.25)],
    };
    assert_eq!(
        resolve_sa_cva_index_mapping_v16(&s).unwrap(),
        SaCvaIndexMappingV16::QualifiedIndex
    );
    s.constituent_sector_weights = vec![(3, 0.750001), (4, 0.249999)];
    assert_eq!(
        resolve_sa_cva_index_mapping_v16(&s).unwrap(),
        SaCvaIndexMappingV16::SingleSector { sector: 3 }
    );
    s.delta_qualified = false;
    assert_eq!(
        resolve_sa_cva_index_mapping_v16(&s).unwrap(),
        SaCvaIndexMappingV16::LookThrough
    );
    s.risk_type = SaCvaRiskTypeV16::Vega;
    assert_eq!(
        resolve_sa_cva_index_mapping_v16(&s).unwrap(),
        SaCvaIndexMappingV16::SingleSector { sector: 3 }
    );
    s.constituent_sector_weights = vec![(9, 1.0)];
    assert!(resolve_sa_cva_index_mapping_v16(&s).is_err());
    s.constituent_sector_weights = vec![(1, 0.0)];
    assert!(resolve_sa_cva_index_mapping_v16(&s).is_err());
}

#[test]
fn invalid_registry_units_and_whole_hedge_designation() {
    let f = factor(
        SaCvaRiskClassV16::ForeignExchange,
        SaCvaRiskTypeV16::Delta,
        0,
    );
    let mut duplicate = f.clone();
    duplicate.factor_id = "alias".into();
    assert!(
        prepare_sa_cva_v16(&SaCvaSpecV16::new(
            "USD",
            vec![f.clone(), duplicate],
            vec![]
        ))
        .is_err()
    );
    for mutate in [0, 1, 2, 3] {
        let mut f = f.clone();
        match mutate {
            0 => f.currency = Some("USD".into()),
            1 => f.currency = Some("eur".into()),
            2 => f.unit = SaCvaUnitV16::CashPerAbsoluteMove,
            _ => f.tenor = SaCvaTenorV16::Y1,
        };
        assert!(prepare_sa_cva_v16(&SaCvaSpecV16::new("USD", vec![f], vec![])).is_err());
    }
    let mut h = hedge("credit");
    h.kind = SaCvaHedgeKindV16::SingleNameCds;
    h.credit_designation = Some(SaCvaRiskClassV16::CounterpartyCredit);
    let p = prepared(
        vec![factor(
            SaCvaRiskClassV16::ReferenceCredit,
            SaCvaRiskTypeV16::Delta,
            1,
        )],
        vec![h],
    );
    let mut w = SaCvaWorkspaceV16::new(&p);
    assert!(matches!(
        try_evaluate_sa_cva_v16(
            &p,
            SaCvaInputV16 {
                cva: &[Dual::<4>::zero()],
                hedges: &[Dual::variable(0.0, 0)]
            },
            &mut w
        ),
        Err(SaCvaErrorV16::InvalidHedge(_))
    ));
    let mut h = hedge("ineligible");
    h.recognition = SaCvaHedgeRecognitionV16::Ineligible;
    let p = prepared(vec![f], vec![h]);
    assert_eq!(eval(&p, &[1.0], &[100.0]).total, 0.11);
    assert!(
        try_evaluate_sa_cva_v16(
            &p,
            SaCvaInputV16 {
                cva: &[1.0],
                hedges: &[f64::NAN]
            },
            &mut SaCvaWorkspaceV16::new(&p)
        )
        .is_err()
    );
    let mut s = p.spec().clone();
    s.m_cva = 0.65;
    assert!(prepare_sa_cva_v16(&s).is_err());
    s.m_cva = 1.0;
    s.hedges[0].kind = SaCvaHedgeKindV16::TranchedCredit;
    s.hedges[0].recognition = SaCvaHedgeRecognitionV16::EligibleInternalWholeMatched;
    assert!(matches!(
        prepare_sa_cva_v16(&s),
        Err(SaCvaErrorV16::InvalidHedge(_))
    ));
}

#[test]
fn collateral_haircuts_all_rows_boundaries_fx_and_days() {
    use CollateralTreatmentV16::*;
    let mut t = CollateralTermsV16 {
        kind: CollateralKindV16::SovereignCgb,
        treatment: SovereignHighGradeOrZeroRw,
        collateral_currency: "CNY".into(),
        exposure_currency: "CNH".into(),
        residual_maturity_years: 0.5,
        remargin_interval_business_days: 1,
        minimum_holding_period_business_days: 10,
    };
    for profile in [
        CollateralProfileV16::BaselIII2023,
        CollateralProfileV16::NfraOrder4_2023,
    ] {
        for (kind, treatment, row) in [
            (CollateralKindV16::Cash, Cash, [0.0; 5]),
            (
                CollateralKindV16::SovereignCgb,
                SovereignHighGradeOrZeroRw,
                [0.005, 0.02, 0.02, 0.04, 0.04],
            ),
            (
                CollateralKindV16::PolicyBank,
                SovereignAtoBbb,
                [0.01, 0.03, 0.03, 0.06, 0.06],
            ),
            (
                CollateralKindV16::AaCorpBond,
                OtherIssuerAa,
                [0.01, 0.03, 0.04, 0.06, 0.12],
            ),
            (
                CollateralKindV16::MainIndexEquity,
                MainIndexEquity,
                [0.20; 5],
            ),
        ] {
            t.kind = kind;
            t.treatment = treatment;
            for (m, h) in [1.0, 3.0, 5.0, 10.0, 11.0].into_iter().zip(row) {
                t.residual_maturity_years = m;
                let r = supervisory_collateral_haircuts_v16(profile, &t).unwrap();
                assert_eq!(r.h_c, h);
                assert_eq!(r.h_fx, 0.08);
                assert!(r.eligible);
            }
        }
    }
    t.kind = CollateralKindV16::MainIndexEquity;
    t.treatment = MainIndexEquity;
    t.remargin_interval_business_days = 6;
    t.minimum_holding_period_business_days = 5;
    assert_eq!(
        supervisory_collateral_haircuts_v16(CollateralProfileV16::BaselIII2023, &t)
            .unwrap()
            .h_c,
        0.20
    );
    t.remargin_interval_business_days = 11;
    t.minimum_holding_period_business_days = 10;
    let r = supervisory_collateral_haircuts_v16(CollateralProfileV16::BaselIII2023, &t).unwrap();
    close(r.h_c, 0.2 * 2f64.sqrt());
    close(r.h_fx, 0.08 * 2f64.sqrt());
    t.remargin_interval_business_days = u32::MAX;
    t.minimum_holding_period_business_days = u32::MAX;
    assert!(
        supervisory_collateral_haircuts_v16(CollateralProfileV16::BaselIII2023, &t)
            .unwrap()
            .h_c
            > 1.0
    );
    t.kind = CollateralKindV16::SovereignCgb;
    t.treatment = SovereignHighGradeOrZeroRw;
    t.residual_maturity_years = 3.0;
    assert!(
        !supervisory_collateral_haircuts_v16(CollateralProfileV16::BaselIII2023, &t)
            .unwrap()
            .non_differentiable
    );
    t.residual_maturity_years = 5.0;
    assert!(
        supervisory_collateral_haircuts_v16(CollateralProfileV16::BaselIII2023, &t)
            .unwrap()
            .non_differentiable
    );
    t.kind = CollateralKindV16::Cash;
    assert!(supervisory_collateral_haircuts_v16(CollateralProfileV16::BaselIII2023, &t).is_err());
    t.treatment = Ineligible;
    assert!(
        !supervisory_collateral_haircuts_v16(CollateralProfileV16::NfraOrder4_2023, &t)
            .unwrap()
            .eligible
    );
}

#[test]
fn annuity_zero_rate_jet_and_negative_rate() {
    let r =
        ql_xva::try_discounted_annuity_v16(Dual2::<2>::variable(0.0, 0), Dual2::from_value(1.0))
            .unwrap();
    assert_eq!(r.val, 1.0);
    assert_eq!(r.d1[0], -0.5);
    close(r.d2[0][0], 1.0 / 3.0);
    for x in [0.01f64.next_down(), 0.01, 0.01f64.next_up(), -0.1] {
        let r =
            ql_xva::try_discounted_annuity_v16(Dual2::<2>::variable(x, 0), Dual2::from_value(1.0))
                .unwrap();
        close(r.val, -(-x).exp_m1() / x);
        // Independent convergent series for value derivatives.
        let mut d = 0.0;
        let mut d2 = 0.0;
        let mut factorial = 1.0;
        for k in 1..=24 {
            factorial *= (k + 1) as f64;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            d += sign * k as f64 * x.powi(k - 1) / factorial;
            if k >= 2 {
                d2 += sign * (k * (k - 1)) as f64 * x.powi(k - 2) / factorial;
            }
        }
        close(r.d1[0], d);
        close(r.d2[0][0], d2);
    }
}

#[test]
fn shared_v16_quadratic_kernel_selects_finite_psd_null_jet() {
    let x = Dual2::<2>::variable(1.0, 0);
    let y = Dual2::<2>::variable(-1.0, 1);
    let bucket = ql_xva::SimmBucket {
        sensitivities: vec![x, y],
        risk_weights: vec![1.0; 2],
        concentration_threshold: 10.0,
        intra_corr: vec![vec![1.0; 2]; 2],
    };
    let r = ql_xva::try_compute_isda_simm(&[bucket], &[vec![1.0]]).unwrap();
    assert_eq!(r.margin.val, 0.0);
    assert!(r.non_differentiable);
    assert!(r.margin.all_lanes_finite());
}

#[test]
fn all_counterparty_tenors_and_whole_credit_hedges() {
    let fs = [
        SaCvaTenorV16::M6,
        SaCvaTenorV16::Y1,
        SaCvaTenorV16::Y3,
        SaCvaTenorV16::Y5,
        SaCvaTenorV16::Y10,
    ]
    .into_iter()
    .map(|tenor| {
        let mut f = factor(
            SaCvaRiskClassV16::CounterpartyCredit,
            SaCvaRiskTypeV16::Delta,
            2,
        );
        f.tenor = tenor;
        f.factor_id = format!("{tenor:?}");
        f
    })
    .collect();
    let p = prepared(fs, vec![]);
    for i in 0..5 {
        for j in 0..5 {
            assert_eq!(
                p.buckets()[0].rho[i * 5 + j],
                if i == j { 1.0 } else { 0.9 }
            );
        }
    }
    for (kind, recognition, bucket, rw) in [
        (
            SaCvaHedgeKindV16::SingleNameCds,
            SaCvaHedgeRecognitionV16::EligibleExternalWhole,
            2,
            0.05,
        ),
        (
            SaCvaHedgeKindV16::SingleNameContingentCds,
            SaCvaHedgeRecognitionV16::EligibleExternalWhole,
            2,
            0.05,
        ),
        (
            SaCvaHedgeKindV16::IndexCds,
            SaCvaHedgeRecognitionV16::EligibleInternalWholeMatched,
            8,
            0.015,
        ),
    ] {
        let credit = SaCvaHedgeV16 {
            trade_id: "whole".into(),
            kind,
            recognition,
            credit_designation: Some(SaCvaRiskClassV16::CounterpartyCredit),
        };
        let p = prepared(
            vec![
                factor(
                    SaCvaRiskClassV16::CounterpartyCredit,
                    SaCvaRiskTypeV16::Delta,
                    bucket,
                ),
                factor(SaCvaRiskClassV16::InterestRate, SaCvaRiskTypeV16::Vega, 0),
            ],
            vec![credit],
        );
        close(eval(&p, &[1.0, 1.0], &[1.0, 1.0]).total, 0.1 * rw + 0.1);
    }
    let p = prepared(
        vec![factor(
            SaCvaRiskClassV16::CounterpartyCredit,
            SaCvaRiskTypeV16::Delta,
            2,
        )],
        vec![SaCvaHedgeV16 {
            trade_id: "excluded tranche".into(),
            kind: SaCvaHedgeKindV16::TranchedCredit,
            recognition: SaCvaHedgeRecognitionV16::Ineligible,
            credit_designation: None,
        }],
    );
    close(eval(&p, &[1.0], &[1e6]).total, 0.05);
}

#[test]
fn collateral_invalid_terms_and_currency_match() {
    let base = CollateralTermsV16 {
        kind: CollateralKindV16::AaCorpBond,
        treatment: CollateralTreatmentV16::OtherIssuerAa,
        collateral_currency: "CNY".into(),
        exposure_currency: "CNY".into(),
        residual_maturity_years: 2.0,
        remargin_interval_business_days: 1,
        minimum_holding_period_business_days: 10,
    };
    assert_eq!(
        supervisory_collateral_haircuts_v16(CollateralProfileV16::NfraOrder4_2023, &base)
            .unwrap()
            .h_fx,
        0.0
    );
    for case in 0..6 {
        let mut t = base.clone();
        match case {
            0 => t.residual_maturity_years = f64::NAN,
            1 => t.residual_maturity_years = -1.0,
            2 => t.remargin_interval_business_days = 0,
            3 => t.minimum_holding_period_business_days = 4,
            4 => t.collateral_currency = "cny".into(),
            _ => t.treatment = CollateralTreatmentV16::SovereignHighGradeOrZeroRw,
        };
        assert!(
            supervisory_collateral_haircuts_v16(CollateralProfileV16::BaselIII2023, &t).is_err()
        );
    }
}

#[test]
fn extreme_scale_preserves_representable_norm_hessians() {
    let a = factor(SaCvaRiskClassV16::InterestRate, SaCvaRiskTypeV16::Vega, 0);
    let mut b = a.clone();
    b.component = SaCvaComponentV16::InflationVolatility;
    b.factor_id = "infl".into();
    let p = prepared(vec![a, b], vec![]);
    for scale in [1e-200, 1e200] {
        let r = eval(
            &p,
            &[Dual2::<2>::variable(scale, 0), Dual2::variable(scale, 1)],
            &[],
        );
        let k = 2.8_f64.sqrt();
        close(r.total.val, k * scale);
        close(r.total.d1[0], 1.4 / k);
        close(r.total.d2[0][0], 0.84 / (k * k * k) / scale);
        close(r.total.d2[0][1], -0.84 / (k * k * k) / scale);
    }
    let curved = Dual2::<2> {
        val: 1e200,
        d1: [0.0; 2],
        d2: [[1.0, 0.0], [0.0, 0.0]],
    };
    close(
        eval(&p, &[curved, Dual2::from_value(1e200)], &[]).total.d2[0][0],
        1.4 / 2.8_f64.sqrt(),
    );
    let mut a = factor(
        SaCvaRiskClassV16::ForeignExchange,
        SaCvaRiskTypeV16::Vega,
        0,
    );
    let b = a.clone();
    a.currency = Some("JPY".into());
    a.factor_id = "JPY".into();
    let p = prepared(vec![a, b], vec![]);
    let r = eval(
        &p,
        &[Dual2::<2>::variable(1e200, 0), Dual2::variable(1e200, 1)],
        &[],
    );
    let k = 3.2_f64.sqrt();
    close(r.total.d2[0][0], 0.64 / (k * k * k) / 1e200);
    close(r.total.d2[0][1], -0.64 / (k * k * k) / 1e200);
}

#[test]
fn fx_delta_31_has_bitwise_scalar_and_ad_capital() {
    use ql_ad::{TapeScope, TapeVar};
    let p = prepared(
        vec![factor(
            SaCvaRiskClassV16::ForeignExchange,
            SaCvaRiskTypeV16::Delta,
            0,
        )],
        vec![],
    );
    assert_eq!(p.spec().reporting_currency, "USD");
    assert_eq!(p.spec().factors[0].currency.as_deref(), Some("EUR"));
    assert_eq!(p.risk_weights(), [0.11]);
    let scalar = eval(&p, &[31.0], &[]);
    assert_eq!(scalar.total.to_bits(), 3.41_f64.to_bits());
    assert_eq!(scalar.rwa.to_bits(), 42.625_f64.to_bits());
    for seeded in [false, true] {
        let d = eval(
            &p,
            &[if seeded {
                Dual::<1>::variable(31.0, 0)
            } else {
                Dual::from_value(31.0)
            }],
            &[],
        );
        let dd = eval(
            &p,
            &[if seeded {
                Dual2::<1>::variable(31.0, 0)
            } else {
                Dual2::from_value(31.0)
            }],
            &[],
        );
        for (k, rwa) in [(d.total.val, d.rwa.val), (dd.total.val, dd.rwa.val)] {
            assert_eq!(k.to_bits(), scalar.total.to_bits());
            assert_eq!(rwa.to_bits(), scalar.rwa.to_bits());
        }
        assert_eq!(dd.total.d2[0][0], 0.0);
        let guard = TapeScope::guard_with_hessian();
        let x = if seeded {
            TapeScope::with_active(|t| t.input(31.0))
        } else {
            TapeVar::from_f64(31.0)
        };
        let r = eval(&p, &[x], &[]);
        assert_eq!(r.total.val.to_bits(), scalar.total.to_bits());
        assert_eq!(r.rwa.val.to_bits(), scalar.rwa.to_bits());
        let mut tape = guard.stop().unwrap();
        if seeded {
            close(d.total.d[0], 0.11);
            close(dd.total.d1[0], 0.11);
            let (_, g, h) = tape.value_grad_and_hessian(&r.total, &[x]);
            close(g[0], 0.11);
            assert_eq!(h[0][0], 0.0);
        }
        tape.clear();
    }
}

fn ir_vega_pair() -> PreparedSaCvaV16 {
    let a = factor(SaCvaRiskClassV16::InterestRate, SaCvaRiskTypeV16::Vega, 0);
    let mut b = a.clone();
    b.component = SaCvaComponentV16::InflationVolatility;
    b.factor_id = "inflation volatility".into();
    prepared(vec![a, b], vec![])
}

#[test]
fn subnormal_radial_and_near_radial_norm_jets() {
    let p = ir_vega_pair();
    assert_eq!(p.buckets()[0].rho, [1.0, 0.4, 0.4, 1.0]);
    let s = 1e-310;
    for a in [[1.0, 1.0], [1.0, 2.0]] {
        let r = (a[0] * a[0] + a[1] * a[1] + 0.8_f64 * a[0] * a[1]).sqrt();
        let x = a.map(|v| Dual2::<1> {
            val: v * s,
            d1: [v],
            d2: [[0.0]],
        });
        let out = eval(&p, &x, &[]).total;
        assert_eq!(
            out.val.to_bits(),
            eval(&p, &a.map(|v| v * s), &[]).total.to_bits()
        );
        assert!((out.val / s - r).abs() < 1e-13);
        close(out.d1[0], r);
        assert_eq!(out.d2[0][0], 0.0);
        let curved = x.map(|x| Dual2 {
            d2: [[x.d1[0]]],
            ..x
        });
        close(eval(&p, &curved, &[]).total.d2[0][0], r);
        let curvature_only = curved.map(|x| Dual2 { d1: [0.0], ..x });
        close(eval(&p, &curvature_only, &[]).total.d2[0][0], r);
    }
    let eps = 2.0_f64.powi(-20);
    let x = [1.0, 1.0 + eps].map(|v| Dual2::<1> {
        val: s,
        d1: [v],
        d2: [[0.0]],
    });
    let out = eval(&p, &x, &[]).total;
    close(out.d1[0], (2.0 + eps) * 1.4 / 2.8_f64.sqrt());
    let expected = 0.84 / 2.8_f64.powf(1.5) * eps * eps / s;
    // Tangent formation rounds once; its relative error is amplified near the ray.
    assert!((out.d2[0][0] / expected - 1.0).abs() < 1e-9);
}

fn fx_vega_three() -> PreparedSaCvaV16 {
    prepared(
        ["EUR", "JPY", "GBP"]
            .map(|currency| {
                let mut f = factor(
                    SaCvaRiskClassV16::ForeignExchange,
                    SaCvaRiskTypeV16::Vega,
                    0,
                );
                f.currency = Some(currency.into());
                f.factor_id = currency.into();
                f
            })
            .to_vec(),
        vec![],
    )
}

#[test]
fn three_factor_pivot_tangent_mixed_hessian_and_subnormal_rays() {
    let p = fx_vega_three();
    let a = [1.0, 2.0, 4.0];
    let c = |i, j| if i == j { 1.0 } else { 0.6 };
    let ca: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| c(i, j) * a[j]).sum());
    let q: f64 = (0..3).map(|i| a[i] * ca[i]).sum();
    let r = q.sqrt();
    let out = eval(
        &p,
        &std::array::from_fn::<_, 3, _>(|i| Dual2::<3>::variable(a[i], i)),
        &[],
    )
    .total;
    close(out.val, r);
    for i in 0..3 {
        close(out.d1[i], ca[i] / r);
        for j in 0..3 {
            close(out.d2[i][j], c(i, j) / r - ca[i] * ca[j] / (r * q));
        }
    }
    let s = 1e-310;
    let eps = 2.0_f64.powi(-20);
    for perturb in [0.0, eps] {
        let x = std::array::from_fn::<_, 3, _>(|i| Dual2::<1> {
            val: a[i] * s,
            d1: [a[i] + if i == 2 { perturb } else { 0.0 }],
            d2: [[0.0]],
        });
        let out = eval(&p, &x, &[]).total;
        close(out.d1[0], r + ca[2] / r * perturb);
        if perturb == 0.0 {
            assert_eq!(out.d2[0][0], 0.0);
        } else {
            let expected = (q - ca[2] * ca[2]) / (r * q) * eps * eps / s;
            assert!((out.d2[0][0] / expected - 1.0).abs() < 2e-8);
        }
    }
}

#[test]
fn subnormal_norm_curved_tape_and_marked_range_parity() {
    use ql_ad::TapeScope;
    let s = 1e-310;
    for (p, a) in [
        (ir_vega_pair(), vec![1.0, 1.0]),
        (ir_vega_pair(), vec![1.0, 2.0]),
        (fx_vega_three(), vec![1.0, 2.0, 4.0]),
    ] {
        for curved in [false, true] {
            let guard = TapeScope::guard();
            let x = TapeScope::with_active(|t| {
                t.enable_hessian();
                let x = t.input(s);
                t.set_mark();
                x
            });
            let delta = x - s;
            let y = if curved { x + delta * delta * 0.5 } else { x };
            let out = eval(&p, &a.iter().map(|&v| y * v).collect::<Vec<_>>(), &[]).total;
            let mut tape = guard.stop().unwrap();
            let (_, g, h) = tape.value_grad_and_hessian(&out, &[x]);
            let forward = eval(
                &p,
                &a.iter()
                    .map(|&v| Dual2::<1> {
                        val: v * s,
                        d1: [v],
                        d2: [[if curved { v } else { 0.0 }]],
                    })
                    .collect::<Vec<_>>(),
                &[],
            )
            .total;
            assert_eq!(out.val.to_bits(), forward.val.to_bits());
            close(g[0], forward.d1[0]);
            if curved {
                close(h[0][0], forward.d2[0][0]);
            } else {
                assert_eq!(h[0][0], 0.0);
            }
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            tape.propagate_mark_to_start(&mut adj);
            assert_eq!(
                adj[x.idx as usize].to_bits(),
                tape.gradient_from(out).gradient(x).to_bits()
            );
            close(adj[x.idx as usize], forward.d1[0]);
            tape.clear();
        }
    }
}

#[test]
fn multi_currency_fx_and_multi_tenor_girr_norm_jets() {
    use SaCvaTenorV16 as Tenor;
    use ql_ad::TapeScope;
    let mut factors: Vec<_> = [
        "EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK", "DKK",
    ]
    .into_iter()
    .map(|currency| {
        let mut f = factor(
            SaCvaRiskClassV16::ForeignExchange,
            SaCvaRiskTypeV16::Delta,
            0,
        );
        f.currency = Some(currency.into());
        f.factor_id = format!("FX/{currency}");
        f
    })
    .collect();
    for currency in ["USD", "EUR"] {
        for tenor in [Tenor::Y1, Tenor::Y2, Tenor::Y5, Tenor::Y10, Tenor::Y30] {
            let mut f = factor(SaCvaRiskClassV16::InterestRate, SaCvaRiskTypeV16::Delta, 0);
            f.currency = Some(currency.into());
            f.tenor = tenor;
            f.factor_id = format!("GIRR/{currency}/{tenor:?}");
            factors.push(f);
        }
    }
    let p = prepared(factors, vec![hedge("market hedge")]);
    assert!(p.classes().iter().any(|c| {
        c.risk_class == SaCvaRiskClassV16::ForeignExchange && c.bucket_indices.len() == 10
    }));
    assert_eq!(
        p.buckets()
            .iter()
            .filter(|b| b.key.risk_class == SaCvaRiskClassV16::InterestRate
                && b.factor_indices.len() == 5)
            .count(),
        2
    );
    fn book<T: Real>(p: &PreparedSaCvaV16, x: [T; 2]) -> SaCvaTotalsV16<T> {
        let n = p.spec().factors.len();
        let cva: Vec<_> = (0..n)
            .map(|i| x[0] * (1.0 + (i % 5) as f64) + (10.0 + i as f64 * 0.5))
            .collect();
        let hedges: Vec<_> = (0..n)
            .map(|i| x[1] * (0.5 + (i % 3) as f64) + (2.0 + i as f64 * 0.0625))
            .collect();
        eval(p, &cva, &hedges)
    }
    let scalar = book(&p, [0.0; 2]);
    let forward = book(&p, [Dual2::<2>::variable(0.0, 0), Dual2::variable(0.0, 1)]);
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
    let reverse = book(&p, x);
    assert!(!scalar.non_differentiable);
    assert_eq!(forward.non_differentiable, scalar.non_differentiable);
    assert_eq!(reverse.non_differentiable, scalar.non_differentiable);
    let mut tape = guard.stop().unwrap();
    for (s, d, t) in [
        (scalar.total, forward.total, reverse.total),
        (scalar.delta, forward.delta, reverse.delta),
        (scalar.rwa, forward.rwa, reverse.rwa),
    ] {
        assert_eq!(d.val.to_bits(), s.to_bits());
        assert_eq!(t.val.to_bits(), s.to_bits());
        let (_, g, h) = tape.value_grad_and_hessian(&t, &x);
        for i in 0..2 {
            close(g[i], d.d1[i]);
            for j in 0..2 {
                close(h[i][j], d.d2[i][j]);
            }
        }
    }
    tape.clear();
    let step = 1e-3;
    for i in 0..2 {
        let mut plus = [0.0; 2];
        let mut minus = [0.0; 2];
        plus[i] = step;
        minus[i] = -step;
        let fp = book(&p, plus).total;
        let fm = book(&p, minus).total;
        let fd_g = (fp - fm) / (2.0 * step);
        let fd_h = (fp - 2.0 * scalar.total + fm) / (step * step);
        assert!((fd_g - forward.total.d1[i]).abs() < 2e-7);
        assert!((fd_h - forward.total.d2[i][i]).abs() < 2e-7);
    }
    let mixed = (book(&p, [step, step]).total
        - book(&p, [step, -step]).total
        - book(&p, [-step, step]).total
        + book(&p, [-step, -step]).total)
        / (4.0 * step * step);
    assert!((mixed - forward.total.d2[0][1]).abs() < 2e-7);
}

mod unbounded_norm {
    use super::*;
    use ql_ad::{TapeScope, TapeVar};
    use ql_xva::simm::{SimmBucket, try_compute_isda_simm};

    const N: usize = 40;

    fn relative(actual: f64, expected: f64) {
        assert!(actual.is_finite(), "{actual:?} != {expected:?}");
        assert!(
            (actual / expected - 1.0).abs() < 1e-12,
            "{actual:?} != {expected:?}"
        );
    }

    fn simm<T: Real>(sensitivities: Vec<T>, coupled: bool) -> T {
        let bucket = SimmBucket {
            sensitivities,
            risk_weights: vec![1.0; N],
            concentration_threshold: 1.0,
            intra_corr: (0..N)
                .map(|i| {
                    (0..N)
                        .map(|j| {
                            if i == j {
                                1.0
                            } else if coupled && i + j == 1 {
                                0.25
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect(),
        };
        let out = try_compute_isda_simm(&[bucket], &[vec![1.0]]).unwrap();
        assert!(!out.non_differentiable);
        out.margin
    }

    #[test]
    fn r1_subnormal_forty_factor_single_contraction() {
        let s = 1e-309;
        let expected = 6.324_555_320_336_77e-309;
        let first = 39.0 / 40.0_f64.sqrt();
        let second = 39.0 / (40.0 * 40.0_f64.sqrt() * s);
        let scalar = simm(vec![s; N], false);
        relative(scalar, expected);
        let d = simm(
            (0..N)
                .map(|i| Dual::<1> {
                    val: s,
                    d: [if i == 0 { 0.0 } else { 1.0 }],
                })
                .collect(),
            false,
        );
        let dd = simm(
            (0..N)
                .map(|i| Dual2::<1> {
                    val: s,
                    d1: [if i == 0 { 0.0 } else { 1.0 }],
                    d2: [[0.0]],
                })
                .collect(),
            false,
        );
        assert_eq!(d.val.to_bits(), scalar.to_bits());
        assert_eq!(dd.val.to_bits(), scalar.to_bits());
        relative(d.d[0], first);
        relative(dd.d1[0], first);
        relative(dd.d2[0][0], second);
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(s));
        let out = simm(
            (0..N)
                .map(|i| if i == 0 { TapeVar::from_f64(s) } else { x })
                .collect(),
            false,
        );
        let mut tape = guard.stop().unwrap();
        assert_eq!(out.val.to_bits(), scalar.to_bits());
        let (value, g, h) = tape.value_grad_and_hessian(&out, &[x]);
        relative(value, expected);
        relative(g[0], first);
        relative(h[0][0], second);
        tape.clear();
    }

    #[test]
    fn scaled_subnormal_forty_factor_seeds_and_input_curvature() {
        let s = 1e-310;
        let slope = 0.25;
        for curvature in [0.0, 1e306] {
            let first = slope * 39.0 / 40.0_f64.sqrt();
            let second = slope * slope * 39.0 / (40.0 * 40.0_f64.sqrt() * s)
                + curvature * (39.0 / 40.0_f64.sqrt());
            let dd = simm(
                (0..N)
                    .map(|i| Dual2::<1> {
                        val: s,
                        d1: [if i == 0 { 0.0 } else { slope }],
                        d2: [[if i == 0 { 0.0 } else { curvature }]],
                    })
                    .collect(),
                false,
            );
            relative(dd.val, s * 40.0_f64.sqrt());
            relative(dd.d1[0], first);
            relative(dd.d2[0][0], second);
            let guard = TapeScope::guard_with_hessian();
            let t = TapeScope::with_active(|tape| tape.input(0.0));
            let moving = t * slope + (t * t) * (0.5 * curvature) + s;
            let out = simm(
                (0..N)
                    .map(|i| if i == 0 { TapeVar::from_f64(s) } else { moving })
                    .collect(),
                false,
            );
            let mut tape = guard.stop().unwrap();
            assert_eq!(out.val.to_bits(), dd.val.to_bits());
            let (_, g, h) = tape.value_grad_and_hessian(&out, &[t]);
            relative(g[0], first);
            relative(h[0][0], second);
            tape.clear();
        }
    }

    #[test]
    fn forty_factor_curved_inputs_and_live_concentration_correlations() {
        fn book<T: Real>(x: [T; 2]) -> Vec<T> {
            (0..N)
                .map(|i| match i {
                    0 => T::from_f64(0.5),
                    1 => x[0] * 0.25 + x[1] * 0.5 + x[0] * x[0] * 0.125 + 4.0,
                    _ => x[0] * (i as f64 / 64.0) + x[1] * 0.125 + x[0] * x[1] * 0.0625 + 0.5,
                })
                .collect()
        }
        let args = book([Dual2::<2>::variable(0.0, 0), Dual2::variable(0.0, 1)]);
        // Only coordinate 1 is concentrated: w1 = s1^(3/2), rho01 = .25/sqrt(s1).
        // The live correlation cancels one sqrt(s1) in the cross term.
        let expected = (args[0] * args[0]
            + args[1] * args[1] * args[1]
            + args[2..].iter().fold(Dual2::zero(), |sum, &s| sum + s * s)
            + args[0] * args[1] * 0.5)
            .sqrt();
        let dd = simm(args, true);
        let scalar = simm(book([0.0; 2]), true);
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
        let out = simm(book(x), true);
        let mut tape = guard.stop().unwrap();
        assert_eq!(dd.val.to_bits(), scalar.to_bits());
        assert_eq!(out.val.to_bits(), scalar.to_bits());
        let (_, g, h) = tape.value_grad_and_hessian(&out, &x);
        relative(dd.val, expected.val);
        for i in 0..2 {
            relative(dd.d1[i], expected.d1[i]);
            relative(g[i], expected.d1[i]);
            for j in 0..2 {
                relative(dd.d2[i][j], expected.d2[i][j]);
                relative(h[i][j], expected.d2[i][j]);
            }
        }
        tape.clear();
    }
}
