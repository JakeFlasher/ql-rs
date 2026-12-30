mod common;

use ql_xva::sa_ccr_capital::RegulatoryProfileV15;
use ql_xva::sa_cva::*;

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
fn cva_disallowance_uses_the_residual_of_all_eligible_hedges() {
    let f = factor(
        SaCvaRiskClassV16::ForeignExchange,
        SaCvaRiskTypeV16::Vega,
        0,
    );
    let p = prepared(vec![f], vec![hedge("long"), hedge("small"), hedge("short")]);
    let total = eval(&p, &[0.], &[1e200, 1., -1e200]).total;
    close(total, 1.01_f64.sqrt());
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
fn discounted_annuity_and_seeds_can_fit_beyond_the_discount_factor_range() {
    let v = Dual2::<2>::from_value;
    let rate = Dual2::variable(-710., 0);
    let time = v(1.) + Dual2::variable(0., 1) * 0.01;
    let r = try_discounted_annuity_v16(rate, time).unwrap();
    // Two half-period exponentials give the independent full-period integral.
    let half = 355_f64.exp();
    let annuity = half / 710. * half;
    close(r.val, annuity);
    close(r.d1[0], -annuity * (1. - 1. / 710.));
    close(
        r.d2[0][0],
        annuity * (1. - 2. / 710. + 2. / 710_f64.powi(2)),
    );
    close(r.d1[1], annuity * 7.1);
    close(r.d2[1][1], annuity * 7.1 * 7.1);
    close(r.d2[0][1], -annuity * 7.1);
    // A unit maturity derivative truly overflows and must be rejected.
    assert!(try_discounted_annuity_v16(rate, Dual2::variable(1., 1)).is_err());

    for r in [-5e82_f64, 5e-78] {
        let t = 500. / r.abs();
        let q = try_discounted_annuity_v16(v(r), Dual2::variable(t, 1)).unwrap();
        close(q.d1[1], (-r * t).exp());
        close(q.d2[1][1], -r * (-r * t).exp());
    }
    let positive = try_discounted_annuity_v16(v(40.), Dual2::variable(1., 1)).unwrap();
    close(positive.d1[1], (-40_f64).exp());
    close(positive.d2[1][1], -40. * (-40_f64).exp());
    let time = v(1.) + Dual2::variable(0., 1) * 1e180;
    let tail = try_discounted_annuity_v16(v(780.), time).unwrap();
    let half = (-390_f64).exp();
    let seeded = half * 1e180;
    close(tail.val, 1. / 780.);
    close(tail.d1[1], half * seeded);
    close(tail.d2[1][1], -780. * seeded * seeded);
    for (r, t, seed) in [(1e80_f64, 1e-82, 1e100), (-5e-81, 1e80, 1e-100)] {
        let term = v(t) + Dual2::variable(0., 1) * seed;
        let q = try_discounted_annuity_v16(v(r), term).unwrap();
        close(q.d1[1], (-r * t).exp() * seed);
        close(q.d2[1][1], -r * (-r * t).exp() * seed * seed);
    }
    let guard = ql_ad::TapeScope::guard_with_hessian();
    let x = ql_ad::TapeScope::with_active(|t| t.input(0.));
    let out = try_discounted_annuity_v16(ql_ad::TapeVar::from_f64(-710.), x * 0.01 + 1.).unwrap();
    let (price, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&out, &[x]);
    close(price, r.val);
    close(grad[0], r.d1[1]);
    close(hess[0][0], r.d2[1][1]);
    for (t, discount) in [(0., 1.), (1e-200, (-1_f64).exp())] {
        let exact = try_discounted_annuity_v16(v(1e200), Dual2::variable(t, 1)).unwrap();
        close(exact.d1[1], discount);
        close(exact.d2[1][1], -1e200 * discount);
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
fn shared_quadratic_preserves_hedge_residuals_and_their_jet() {
    fn risk<T: Real>(values: &[T], split: bool) -> T {
        let buckets: Vec<_> = values
            .chunks(if split { 1 } else { values.len() })
            .map(|xs| ql_xva::SimmBucket {
                sensitivities: xs.to_vec(),
                risk_weights: vec![1.; xs.len()],
                concentration_threshold: f64::MAX,
                intra_corr: vec![vec![1.; xs.len()]; xs.len()],
            })
            .collect();
        let corr = vec![vec![1.; buckets.len()]; buckets.len()];
        let report = ql_xva::try_compute_isda_simm(&buckets, &corr).unwrap();
        assert!(!report.non_differentiable);
        let checked = report.margin;
        let compatibility = ql_xva::compute_isda_simm(&buckets, &corr);
        assert_eq!(checked.val(), compatibility.val());
        compatibility
    }
    for split in [false, true] {
        let (r, _) = common::check_jet2_and_tape_parity_1d!(
            1e8,
            common::Jet1dExpect::Exact { d1: 1., d2: 0. },
            |x| risk(&[x, Real::from_f64(-99_999_999.)], split)
        );
        assert_eq!(r, 1.);
        let (r, _) = common::check_jet2_and_tape_parity_1d!(
            1e-200,
            common::Jet1dExpect::Exact { d1: 1., d2: 0. },
            |x| risk(&[Real::from_f64(1e200), Real::from_f64(-1e200), x], split)
        );
        assert_eq!(r, 1e-200);
    }
}

#[test]
fn legacy_simm_keeps_the_midpoint_slope_at_a_concentration_threshold() {
    let b = ql_xva::SimmBucket {
        sensitivities: vec![Dual::<1>::variable(1., 0)],
        risk_weights: vec![1.],
        concentration_threshold: 1.,
        intra_corr: vec![vec![1.]],
    };
    let legacy = ql_xva::compute_isda_simm(std::slice::from_ref(&b), &[vec![1.]]);
    let checked = ql_xva::try_compute_isda_simm(&[b], &[vec![1.]]).unwrap();
    assert_eq!(legacy.d, [1.25]);
    assert_eq!(checked.margin.d, [1.]);
    assert!(checked.non_differentiable);
}

#[test]
fn simm_capped_sums_keep_hedge_residuals_in_both_entry_points() {
    fn price<T: Real>(x: T, checked: bool) -> T {
        let b = |v: Vec<T>| ql_xva::SimmBucket {
            risk_weights: vec![1.; v.len()],
            concentration_threshold: f64::MAX,
            intra_corr: vec![vec![1.; v.len()]; v.len()],
            sensitivities: v,
        };
        let buckets = [
            b(vec![T::from_f64(1e200), x, T::from_f64(-1e200)]),
            b(vec![T::one()]),
        ];
        let corr = [vec![1.; 2], vec![1.; 2]];
        if checked {
            ql_xva::try_compute_isda_simm(&buckets, &corr)
                .unwrap()
                .margin
        } else {
            ql_xva::compute_isda_simm(&buckets, &corr)
        }
    }
    for checked in [true, false] {
        let (r, _) = common::check_jet2_and_tape_parity_1d!(
            1.,
            common::Jet1dExpect::Exact { d1: 1., d2: 0. },
            |x| price(x, checked)
        );
        assert_eq!(r, 2.);
    }
}

#[test]
fn simm_concentration_contracts_the_weight_before_extracting_cash_and_derivatives() {
    for (x, threshold, weight) in [
        (1e220_f64, 1e9_f64, 1e-200_f64),
        (1e-200, 1e-210, 1.),
        (1e200, 1e-200, 1e-200),
    ] {
        let b = ql_xva::SimmBucket {
            sensitivities: vec![Dual2::<1>::variable(x, 0)],
            risk_weights: vec![weight],
            concentration_threshold: threshold,
            intra_corr: vec![vec![1.]],
        };
        let corr = [vec![1.]];
        let margin = ql_xva::try_compute_isda_simm(std::slice::from_ref(&b), &corr)
            .unwrap()
            .margin;
        let scale = weight * (x.sqrt() / threshold.sqrt());
        close(margin.val, x * scale);
        close(margin.d1[0], 1.5 * scale);
        close(margin.d2[0][0], 0.75 * scale / x);
        if threshold >= 1e-12 {
            let old = ql_xva::compute_isda_simm(&[b], &corr);
            close(old.val, margin.val);
            close(old.d1[0], margin.d1[0]);
        }
    }
}

#[test]
fn single_active_class_legacy_hessian_is_zero_across_cash_scales() {
    for x in [1e-200, 1e200] {
        let (price, _) = common::check_jet2_and_tape_parity_1d!(
            x,
            common::Jet1dExpect::Exact { d1: 1., d2: 0. },
            |s| {
                let z = Real::zero();
                ql_xva::compute_isda_simm_6_risk_classes(&[s, z, z, z, z, z])
            }
        );
        assert_eq!(price, x);
    }
}

#[test]
fn checked_mva_keeps_finite_discounted_costs_with_large_rates_or_spreads() {
    close(
        ql_xva::try_discounted_annuity_v16(1e200, 1e200).unwrap(),
        1e-200,
    );
    let s = ql_xva::GregoryBilateralSimmVsCcpMvaSpec {
        portfolio_annual_volatility: 1e200,
        bilateral_mpor_years: 1.,
        ccp_mpor_years: 1.,
        exposure_decay_kappa: 0.,
        im_funding_spread: 1e150,
        cpty_hazard_rate: 0.,
        cpty_lgd: 0.6,
        risk_free_rate: 0.,
        ccp_default_fund_contribution: 0.,
        capital_hurdle_rate: 0.,
        maturity_years: 1e-100,
    };
    let r = ql_xva::try_evaluate_gregory_bilateral_simm_vs_ccp_mva(&s).unwrap();
    close(r.bilateral_mva_charge, 2.326_347_874_040_840_8e250);
    close(r.ccp_mva_charge, r.bilateral_mva_charge);
    assert_eq!(r.central_clearing_xva_savings, 0.);
}

#[test]
fn partially_hedged_semidefinite_risk_retains_transverse_curvature() {
    fn risk<T: Real>([x, z]: [T; 2]) -> T {
        let bucket = ql_xva::SimmBucket {
            sensitivities: vec![x, T::from_f64(-99_999_999.), z],
            risk_weights: vec![1.; 3],
            concentration_threshold: f64::MAX,
            intra_corr: vec![vec![1., 1., 0.], vec![1., 1., 0.], vec![0., 0., 1.]],
        };
        ql_xva::try_compute_isda_simm(&[bucket], &[vec![1.]])
            .unwrap()
            .margin
    }
    // The true norm is hypot(x - 99_999_999, z).
    let m = 5_f64.sqrt();
    let y = risk([Dual2::<2>::variable(1e8, 0), Dual2::variable(2., 1)]);
    let (price, grad, hess) = common::eval_tape_nd([1e8, 2.], risk);
    close(price, m);
    close(y.val, m);
    for (i, xi) in [1., 2.].into_iter().enumerate() {
        close(grad[i], xi / m);
        close(y.d1[i], xi / m);
        for (j, xj) in [1., 2.].into_iter().enumerate() {
            let expected = (f64::from(i == j) - xi * xj / 5.) / m;
            close(y.d2[i][j], expected);
            close(hess[i][j], expected);
        }
    }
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
    let rwa_bits = scalar.rwa.to_bits();
    for seeded in [false, true] {
        let expect = if seeded {
            common::Jet1dExpect::RelCloseZeroD2 {
                d1: 0.11,
                tol: 3e-13,
            }
        } else {
            common::Jet1dExpect::Unseeded
        };
        common::check_jet2_and_tape_parity_1d!(31.0, expect, |x| {
            let r = eval(&p, &[x], &[]);
            assert_eq!(r.rwa.val().to_bits(), rwa_bits);
            r.total
        });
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
    use ql_ad::TapeVar;
    use ql_xva::simm::{SimmBucket, try_compute_isda_simm};

    const N: usize = 40;

    fn relative(actual: f64, expected: f64) {
        common::assert_rel_close(actual, expected, 1e-12);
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
        let (scalar, _) = common::check_jet2_and_tape_parity_1d!(
            s,
            common::Jet1dExpect::RelClose {
                d1: first,
                d2: second,
                tol: 1e-12,
            },
            |x| simm(
                (0..N)
                    .map(|i| if i == 0 { Real::from_f64(s) } else { x })
                    .collect(),
                false,
            )
        );
        relative(scalar, expected);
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
            let (out_val, gh) = common::eval_tape_1d(0.0, true, |t| {
                let moving = t * slope + (t * t) * (0.5 * curvature) + s;
                simm(
                    (0..N)
                        .map(|i| if i == 0 { TapeVar::from_f64(s) } else { moving })
                        .collect(),
                    false,
                )
            });
            assert_eq!(out_val.to_bits(), dd.val.to_bits());
            let (g, h) = gh.unwrap();
            relative(g, first);
            relative(h, second);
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
        let (out_val, g, h) = common::eval_tape_nd([0.0; 2], |x| simm(book(x), true));
        assert_eq!(dd.val.to_bits(), scalar.to_bits());
        assert_eq!(out_val.to_bits(), scalar.to_bits());
        relative(dd.val, expected.val);
        for i in 0..2 {
            relative(dd.d1[i], expected.d1[i]);
            relative(g[i], expected.d1[i]);
            for j in 0..2 {
                relative(dd.d2[i][j], expected.d2[i][j]);
                relative(h[i][j], expected.d2[i][j]);
            }
        }
    }

    #[test]
    fn equal_concentration_ratio_kink_sets_non_differentiable_flag() {
        let kink_bucket = SimmBucket {
            sensitivities: vec![Dual2::<1>::variable(40.0, 0), Dual2::from_f64(40.0)],
            risk_weights: vec![1.0, 1.0],
            concentration_threshold: 10.0,
            intra_corr: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        };
        let rep_kink = try_compute_isda_simm(&[kink_bucket], &[vec![1.0]]).unwrap();
        assert!(
            rep_kink.non_differentiable,
            "CR_0 == CR_1 == 2.0 > 1.0 with nonzero corr must flag non_differentiable"
        );

        // Distinct concentration ratios above 1.0 remain smooth.
        let smooth_bucket = SimmBucket {
            sensitivities: vec![Dual2::<1>::variable(41.0, 0), Dual2::from_f64(40.0)],
            risk_weights: vec![1.0, 1.0],
            concentration_threshold: 10.0,
            intra_corr: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        };
        let rep_smooth = try_compute_isda_simm(&[smooth_bucket], &[vec![1.0]]).unwrap();
        assert!(!rep_smooth.non_differentiable);

        // Equal unconcentrated sensitivities (CR_0 == CR_1 == 1.0) remain smooth.
        let unconcentrated = SimmBucket {
            sensitivities: vec![Dual2::<1>::variable(5.0, 0), Dual2::from_f64(5.0)],
            risk_weights: vec![1.0, 1.0],
            concentration_threshold: 10.0,
            intra_corr: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        };
        assert!(
            !try_compute_isda_simm(&[unconcentrated], &[vec![1.0]])
                .unwrap()
                .non_differentiable
        );

        // Zero intra-bucket correlation suppresses the f_ij cross-term kink.
        let uncorr = SimmBucket {
            sensitivities: vec![Dual2::<1>::variable(40.0, 0), Dual2::from_f64(40.0)],
            risk_weights: vec![1.0, 1.0],
            concentration_threshold: 10.0,
            intra_corr: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        };
        assert!(
            !try_compute_isda_simm(&[uncorr], &[vec![1.0]])
                .unwrap()
                .non_differentiable
        );
    }
}

#[test]
fn derivative_only_hedges_net_before_the_disallowance() {
    let f = factor(
        SaCvaRiskClassV16::ForeignExchange,
        SaCvaRiskTypeV16::Vega,
        0,
    );
    let p = prepared(
        vec![f],
        vec![hedge("long"), hedge("residual"), hedge("short")],
    );
    let x = Dual2::<1>::variable(1., 0);
    let b = (x * x - 1.) * 1e17;
    let r = eval(&p, &[Dual2::zero()], &[b, x * x, -b]);
    let k = 1.01_f64.sqrt();
    close(r.total.val, k);
    close(r.total.d1[0], 2. * k);
    close(r.total.d2[0][0], 2. * k);
}

#[test]
fn checked_clearing_savings_retain_residual_cva_at_equal_mpor() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::<1>::variable(1., 0);
    for funding in [x * x * 1e17, (x * x - 1.) * 1e17] {
        let s = ql_xva::GregoryBilateralSimmVsCcpMvaSpec {
            portfolio_annual_volatility: c(1.),
            bilateral_mpor_years: c(1.),
            ccp_mpor_years: c(1.),
            exposure_decay_kappa: c(-1e17),
            im_funding_spread: funding,
            cpty_hazard_rate: c(1.),
            cpty_lgd: x * x * 0.6,
            risk_free_rate: c(1e17),
            ccp_default_fund_contribution: c(0.),
            capital_hurdle_rate: c(0.),
            maturity_years: c(1.),
        };
        let r = ql_xva::try_evaluate_gregory_bilateral_simm_vs_ccp_mva(&s).unwrap();
        let expected = 0.6 * (-(-1_f64).exp_m1()) / (2. * std::f64::consts::PI).sqrt();
        let savings = r.central_clearing_xva_savings;
        close(r.bilateral_residual_mpor_cva.val, expected);
        close(savings.val, expected);
        close(savings.d1[0], 2. * expected);
        close(savings.d2[0][0], 2. * expected);
    }
}

#[test]
fn counterparty_classification_is_common_to_all_tenors_of_one_name_or_series() {
    use SaCvaRiskClassV16::CounterpartyCredit;
    for bucket in [2, 8] {
        let a = factor(CounterpartyCredit, SaCvaRiskTypeV16::Delta, bucket);
        let mut b = a.clone();
        b.factor_id = "five-year".into();
        b.tenor = SaCvaTenorV16::Y5;
        let check = |x| prepare_sa_cva_v16(&SaCvaSpecV16::new("USD", vec![a.clone(), x], vec![]));
        assert!(check(b.clone()).is_ok());
        let mut hy = b.clone();
        hy.quality = Some(SaCvaQualityV16::HighYieldOrUnrated);
        assert!(matches!(
            check(hy.clone()),
            Err(SaCvaErrorV16::InvalidFactor(_))
        ));
        if bucket == 8 {
            hy.index_series = Some("s2".into());
            assert!(check(hy).is_ok());
        } else {
            let mut other = b.clone();
            other.bucket = 3;
            other.sector = Some(4);
            assert!(matches!(check(other), Err(SaCvaErrorV16::InvalidFactor(_))));
            b.legal_group_id = Some("G".into());
            assert!(matches!(check(b), Err(SaCvaErrorV16::InvalidFactor(_))));
        }
    }
}

#[test]
fn mapping_compares_sector_weight_to_three_times_the_remainder_before_rounding() {
    for (a, b) in [(3., 1.), (3. * 2_f64.powi(1022), 2_f64.powi(1022))] {
        for sector in [1, 2] {
            for at in 0..3 {
                let mut weights = vec![(1, a), (2, b)];
                weights.insert(at, (sector, f64::from_bits(1)));
                let x = resolve_sa_cva_index_mapping_v16(&SaCvaIndexSpecV16 {
                    risk_class: SaCvaRiskClassV16::ReferenceCredit,
                    risk_type: SaCvaRiskTypeV16::Delta,
                    use_qualified_treatment: true,
                    delta_qualified: true,
                    constituent_sector_weights: weights,
                })
                .unwrap();
                assert_eq!(
                    x,
                    if sector == 1 {
                        SaCvaIndexMappingV16::SingleSector { sector: 1 }
                    } else {
                        SaCvaIndexMappingV16::QualifiedIndex
                    }
                );
            }
        }
    }
}

#[test]
fn eligible_hedges_and_cva_net_once_before_weighting_across_buckets() {
    let a = factor(
        SaCvaRiskClassV16::ForeignExchange,
        SaCvaRiskTypeV16::Delta,
        0,
    );
    let mut b = a.clone();
    b.factor_id = "yen".into();
    b.currency = Some("JPY".into());
    let p = prepared(vec![a, b], vec![hedge("large"), hedge("small")]);
    let c = Dual2::<1>::from_value;
    let mut w = SaCvaWorkspaceV16::new(&p);
    for tiny in [1., 1e-100] {
        let x = Dual2::variable(1., 0);
        let hedges = [c(1e16), c(0.), x * x * tiny, c(0.)];
        let r = try_evaluate_sa_cva_v16(
            &p,
            SaCvaInputV16 {
                cva: &[c(1e16), c(1.)],
                hedges: &hedges,
            },
            &mut w,
        )
        .unwrap();
        let first = &w.bucket_numbers()[0];
        let net = -0.11 * tiny;
        assert_eq!(first.net_sum.val, net);
        assert_eq!(first.net_sum.d1, [2. * net]);
        assert_eq!(first.net_sum.d2, [[2. * net]]);
        assert_eq!(first.capped_sum.into_parts(), first.net_sum.into_parts());
        assert_eq!(first.hedge_square_sum.val, (1e16_f64 * 0.11).powi(2));
        assert!(r.total.all_lanes_finite());
    }
}

#[test]
fn opposing_risk_directions_survive_both_class_and_hedge_square_sums() {
    use SaCvaRiskClassV16::*;
    let p = prepared(
        [InterestRate, ForeignExchange, ReferenceCredit]
            .into_iter()
            .zip([0, 0, 1])
            .map(|(class, bucket)| factor(class, SaCvaRiskTypeV16::Vega, bucket))
            .collect(),
        vec![],
    );
    let xyz = [1e17, 1., -1e17].map(|z| Dual2::<1> {
        val: 1.,
        d1: [z],
        d2: [[z]],
    });
    let v = eval(&p, &xyz, &[]).vega;
    assert_eq!((v.val, v.d1, v.d2), (3., [1.], [[1.]]));

    let p = prepared(
        [SaCvaTenorV16::Y5, SaCvaTenorV16::Y10, SaCvaTenorV16::Y30]
            .map(|tenor| {
                let mut f = factor(InterestRate, SaCvaRiskTypeV16::Delta, 0);
                f.factor_id = format!("{tenor:?}");
                f.tenor = tenor;
                f
            })
            .into(),
        vec![hedge("rates")],
    );
    let h = [1e17, 1., -1e17].map(|z| Dual::<1> {
        val: 1. / 0.0074,
        d: [z / 0.0074],
    });
    let mut w = SaCvaWorkspaceV16::new(&p);
    try_evaluate_sa_cva_v16(
        &p,
        SaCvaInputV16 {
            cva: &[Dual::zero(); 3],
            hedges: &h,
        },
        &mut w,
    )
    .unwrap();
    let hs = w.bucket_numbers()[0].hedge_square_sum;
    assert_eq!((hs.val, hs.d), (3., [2.]));
}

#[test]
fn net_fx_risk_applies_the_weight_before_extracting_large_derivative_lanes() {
    let p = prepared(
        vec![factor(
            SaCvaRiskClassV16::ForeignExchange,
            SaCvaRiskTypeV16::Delta,
            0,
        )],
        vec![hedge("first"), hedge("second")],
    );
    let h = Dual::<1> {
        val: 1.,
        d: [1e308],
    };
    let mut w = SaCvaWorkspaceV16::new(&p);
    let r = try_evaluate_sa_cva_v16(
        &p,
        SaCvaInputV16 {
            cva: &[Dual {
                val: 0.,
                d: [1e308],
            }],
            hedges: &[h, h],
        },
        &mut w,
    )
    .unwrap();
    let slope = 0.11 * 1e308;
    assert_eq!(w.bucket_numbers()[0].net_sum.d, [-slope]);
    let factor = 1.02 / 1.01_f64.sqrt();
    close(r.total.d[0] / slope, factor);
    close(r.rwa.d[0] / slope, 12.5 * factor);
    // Without the CVA offset, capital still fits but RWA does not.
    let err = try_evaluate_sa_cva_v16(
        &p,
        SaCvaInputV16 {
            cva: &[Dual::zero()],
            hedges: &[h, h],
        },
        &mut w,
    );
    assert!(matches!(err, Err(SaCvaErrorV16::Numerical(_))));
    assert!(w.bucket_numbers().is_empty());
}
