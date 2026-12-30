//! Suite 163: real multi-pillar quote calibration and staged upfront search.

use crate::harness::{self, BenchConfig, ComparisonRow, def_ordered_forwarders};
use ql_ad::Dual2;
use ql_portfolio::*;
use ql_time::Date;
use ql_xva::{
    BucketedCurvatureConventionV14, BucketedVegaCurvatureImSpecV14, BucketedVegaFactorV14,
    BucketedVolQuoteUnitV14, CheckedBucketedVegaCurvatureImModel, SimmRiskClass,
};
use std::hint::black_box;

fn config(scale: usize) -> BenchConfig {
    let (warmup_iters, samples) = harness::configured_counts(1, 3);
    BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: scale.max(1),
    }
}

fn coupon(as_of: Date, start: i64, end: i64) -> ConvertibleCurveCouponV14 {
    ConvertibleCurveCouponV14 {
        accrual_start: as_of.add_days(start as i32),
        accrual_end: as_of.add_days(end as i32),
        payment_date: as_of.add_days(end as i32),
        accrual_fraction: (end - start) as f64 / 365.0,
    }
}

struct LegalFixture {
    currency: ccb::Currency,
    horizon: Vec<f64>,
    factors: ConvertibleNettingFactorConfig,
    im_model: ccb::CheckedSensitivityImModel,
    im_mapping: Vec<ConvertibleImFactor>,
    bucketed: CheckedBucketedVegaCurvatureImModel,
    limits: Vec<ConvertibleStressLimit>,
}

impl LegalFixture {
    fn new() -> Self {
        let currency = ccb::Currency::Usd;
        let horizon = vec![0.0, 1.0, 2.0];
        let factors = ConvertibleNettingFactorConfig {
            rate_loadings: vec![0.0],
            equity_loadings: Default::default(),
            issuer_loadings: Default::default(),
            counterparty_loadings: vec![0.0],
            counterparty_base_hazard: 0.0,
            counterparty_mean_reversion: 0.0,
            counterparty_log_volatility: 0.0,
            counterparty_recovery: 0.4,
            own_hazard_rate: 0.0,
            own_recovery: 0.4,
        };
        let im_corr = vec![vec![1.0]];
        let im_model = ccb::CheckedSensitivityImModel::new(
            vec![ccb::SensitivityImFactor {
                id: "rate".into(),
                risk_weight: 0.01,
                concentration_threshold: None,
            }],
            &im_corr,
        )
        .unwrap();
        let im_mapping = vec![ConvertibleImFactor::DomesticRateState];
        let bucketed = CheckedBucketedVegaCurvatureImModel::new(BucketedVegaCurvatureImSpecV14 {
            parameter_version: "v14".into(),
            factors: vec![
                BucketedVegaFactorV14 {
                    id: "eq-vol".into(),
                    risk_class: SimmRiskClass::Equity,
                    bucket_id: "eq".into(),
                    underlying_id: "eq".into(),
                    expiry_days: 365.0,
                    underlying_tenor_years: 1.0,
                    unit: BucketedVolQuoteUnitV14::DecimalNormal,
                    risk_weight: 1.0,
                    concentration_group: 0,
                },
                BucketedVegaFactorV14 {
                    id: "swaption-vol".into(),
                    risk_class: SimmRiskClass::InterestRate,
                    bucket_id: "usd".into(),
                    underlying_id: "usd".into(),
                    expiry_days: 365.0,
                    underlying_tenor_years: 2.0,
                    unit: BucketedVolQuoteUnitV14::DecimalNormal,
                    risk_weight: 1.0,
                    concentration_group: 0,
                },
            ],
            concentration_thresholds: vec![100.0],
            within_bucket_correlations: vec![vec![vec![1.0]], vec![vec![1.0]]],
            between_bucket_correlations: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            curvature_within_bucket_correlations: vec![vec![vec![1.0]], vec![vec![1.0]]],
            curvature_between_bucket_correlations: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            curvature_convention: BucketedCurvatureConventionV14::VegaMappedProxy,
        })
        .unwrap();
        let limits = vec![ConvertibleStressLimit {
            id: "base-xva-cap".into(),
            scenario_id: "base".into(),
            netting_set_id: None,
            metric: ConvertibleStressLimitMetric::TotalXvaCost,
            lower: None,
            upper: Some(100.0),
        }];
        Self {
            currency,
            horizon,
            factors,
            im_model,
            im_mapping,
            bucketed,
            limits,
        }
    }
}

type SuiteFixture = (
    ConvertibleCurveQuotePullbackV14<10>,
    Vec<ConvertibleUpfrontHedgeAxisV14>,
    LegalFixture,
    Vec<ConvertibleDecisionNodeV14>,
    Vec<(String, f64)>,
);

fn fixture() -> SuiteFixture {
    let as_of = Date::from_ymd(2024, 1, 1).unwrap();
    let y1 = as_of.add_days(365);
    let y2 = as_of.add_days(730);
    let y3 = as_of.add_days(1095);
    let q1 = (0..4)
        .map(|i| coupon(as_of, i * 91, (i + 1) * 91))
        .collect::<Vec<_>>();
    let q2 = (0..8)
        .map(|i| coupon(as_of, i * 91, (i + 1) * 91))
        .collect::<Vec<_>>();
    let ois12 = vec![coupon(as_of, 365, 730)];
    let ois23 = vec![coupon(as_of, 730, 1095)];
    let irs1 = vec![coupon(as_of, 0, 365)];
    let irs2 = vec![coupon(as_of, 365, 730)];
    let spec = ConvertibleCurveQuoteSpecV14 {
        as_of,
        currency: ccb::Currency::Usd,
        curves: vec![
            ConvertibleCurveBlockV14 {
                id: "usd-ois".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![y1, y2, y3],
            },
            ConvertibleCurveBlockV14 {
                id: "usd-sofr".into(),
                role: ConvertibleCurveRoleV14::Projection,
                pillar_dates: vec![y1, y2],
            },
            ConvertibleCurveBlockV14 {
                id: "issuer".into(),
                role: ConvertibleCurveRoleV14::Credit {
                    issuer_id: "issuer".into(),
                    recovery: 0.4,
                    discount_curve: 0,
                },
                pillar_dates: vec![y1, y2],
            },
        ],
        quote_ids: [
            "ois-deposit",
            "ois-2y",
            "ois-3y",
            "irs-1y",
            "irs-2y",
            "cds-1y",
            "cds-2y",
            "eq-vol",
            "swaption-vol",
            "spot",
        ]
        .map(String::from)
        .to_vec(),
        quote_units: vec![1.0; 10],
        slots: vec![
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: as_of,
                    end: y1,
                    accrual: 1.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 1,
                helper: ConvertibleCurveHelperV14::OisSwap {
                    discount_curve: 0,
                    start: y1,
                    fixed: ois12.clone(),
                    floating: ois12,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 2,
                helper: ConvertibleCurveHelperV14::OisSwap {
                    discount_curve: 0,
                    start: y2,
                    fixed: ois23.clone(),
                    floating: ois23,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 1,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::IrsSwap {
                    discount_curve: 0,
                    projection_curve: 1,
                    fixed: irs1.clone(),
                    floating: irs1,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 1,
                pillar: 1,
                helper: ConvertibleCurveHelperV14::IrsSwap {
                    discount_curve: 0,
                    projection_curve: 1,
                    fixed: irs2.clone(),
                    floating: irs2,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 2,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::ParCds {
                    credit_curve: 0,
                    step_in: as_of,
                    cash_settlement: as_of.add_days(3),
                    coupons: q1,
                    accrued_rebate: 0.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 2,
                pillar: 1,
                helper: ConvertibleCurveHelperV14::ParCds {
                    credit_curve: 0,
                    step_in: as_of,
                    cash_settlement: as_of.add_days(3),
                    coupons: q2,
                    accrued_rebate: 0.0,
                },
            },
            ConvertibleCurveQuoteSlotV14::Volatility {
                factor_id: "eq-vol".into(),
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
            },
            ConvertibleCurveQuoteSlotV14::Volatility {
                factor_id: "swaption-vol".into(),
                unit: BucketedVolQuoteUnitV14::DecimalNormal,
            },
            ConvertibleCurveQuoteSlotV14::Spot {
                equity_id: "eq".into(),
            },
        ],
    };
    let config = ConvertibleCurveBootstrapConfigV14 {
        coordinate_brackets: vec![[0.5, 1.2]; 5]
            .into_iter()
            .chain(vec![[1e-8, 1.0]; 2])
            .chain(vec![[0.1, 2.0]; 3])
            .collect(),
        root_coordinate_tolerance: 1e-11,
        residual_tolerance: 1e-12,
        max_iterations: 64,
        max_scaled_condition: 1e12,
    };
    let pullback = bootstrap_convertible_curve_quotes_v14(
        &spec,
        [
            0.02, 0.022, 0.024, 0.025, 0.026, 0.03, 0.032, 0.2, 0.25, 100.0,
        ],
        &config,
    )
    .unwrap();
    let mut hedges = Vec::new();
    for i in 0..8 {
        let instrument = match i % 5 {
            0 => ConvertibleUpfrontHedgeKindV14::EquityOption {
                equity_id: "eq".into(),
                vol_factor_id: "eq-vol".into(),
                strike: 100.0,
                expiry: y1,
                is_call: true,
            },
            1 => ConvertibleUpfrontHedgeKindV14::StandardCouponCds {
                credit_curve: 0,
                running_coupon: 0.03,
                step_in: as_of,
                coupons: vec![coupon(as_of, 0, 365), coupon(as_of, 365, 730)],
                buyer: true,
                accrued_rebate: 0.0,
            },
            2 => ConvertibleUpfrontHedgeKindV14::Irs {
                discount_curve: 0,
                projection_curve: 1,
                fixed_rate: 0.025,
                fixed: vec![coupon(as_of, 0, 365)],
                floating: vec![coupon(as_of, 0, 365)],
            },
            3 => ConvertibleUpfrontHedgeKindV14::Swaption {
                discount_curve: 0,
                projection_curve: 1,
                vol_factor_id: "swaption-vol".into(),
                expiry: y1,
                strike: 0.025,
                fixed: vec![coupon(as_of, 365, 730)],
                floating: vec![coupon(as_of, 365, 730)],
                payer: true,
                settlement: ql_rates::SwaptionSettlement::CashParYield,
            },
            _ => ConvertibleUpfrontHedgeKindV14::AscotRecall {
                claim_id: "ascot".into(),
                recall_dates: vec![y1, y2],
                alternative: 0,
            },
        };
        hedges.push(ConvertibleUpfrontHedgeAxisV14 {
            id: format!("h-{i}"),
            node: if i < 4 { 0 } else { 1 },
            netting_set_id: "desk".into(),
            currency: ccb::Currency::Usd,
            instrument,
            settlement_date: y1,
            premium_cash_per_long_unit: 0.01 * (i + 1) as f64,
            quantity_choices: vec![0, 1, 2],
            execution: ConvertibleHedgeExecutionCost::default(),
        });
    }
    let legal = LegalFixture::new();
    let nodes = vec![
        ConvertibleDecisionNodeV14 {
            id: "t0".into(),
            parent: None,
            decision_date: as_of,
            scenario_ids: vec!["base".into(), "stress".into()],
        },
        ConvertibleDecisionNodeV14 {
            id: "t1".into(),
            parent: Some(0),
            decision_date: as_of.add_days(180),
            scenario_ids: vec!["base".into(), "stress".into()],
        },
    ];
    let weights = vec![("base".into(), 0.5), ("stress".into(), 0.5)];
    (pullback, hedges, legal, nodes, weights)
}

def_ordered_forwarders! {
    benchmark_ccb_multipillar_curve_quote_ift_and_upfront_hedge_bnb
        => benchmark_ccb_multipillar_curve_quote_ift_and_upfront_hedge_bnb_ordered,
}

pub fn benchmark_ccb_multipillar_curve_quote_ift_and_upfront_hedge_bnb_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "163_ccb_multipillar_curve_quote_ift_and_upfront_hedge_bnb";
    let desc =
        "Q=10 multi-pillar curve/CDS IFT with scenario-weighted upfront hedge and certified BnB";
    let timing = config(scale);
    if timing.samples == 0 {
        return harness::zero_sample_row(id, desc, 0.0);
    }
    let (pullback, hedges, legal, nodes, weights) = fixture();
    let netting_config = ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "desk",
            counterparty_id: "cp",
            own_entity_id: "desk",
            currency: &legal.currency,
            vm_enabled: true,
            threshold_receive: 0.0,
            threshold_post: 0.0,
            mta_receive: 0.0,
            mta_post: 0.0,
            coverage_receive: 1.0,
            coverage_post: 1.0,
            margin_period_of_risk_steps: 0,
            opening_vm_received: 0.0,
            initial_margin_received: 0.0,
            initial_margin_posted: 0.0,
            received_vm_reusable: true,
        },
        factors: &legal.factors,
        horizon_times: &legal.horizon,
        exposure_horizon_count: 2,
        training_paths: 1,
        evaluation_paths: 1,
        seed: 1,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: ccb::LsmcConfig::default(),
        domain_policy: HybridAscotDomainPolicy::Reject,
        funding_borrow_spread: 0.0,
        funding_lend_spread: 0.0,
        im_funding_spread: 0.0,
    };
    let margin = ConvertibleMarginCapitalConfig {
        im_model: &legal.im_model,
        factor_mapping: &legal.im_mapping,
        posted: ConvertibleImAccountTerms {
            opening_balance: 0.0,
            multiplier: 1.0,
            threshold: 0.0,
            addon: 0.0,
            minimum_transfer: 0.0,
            call_times: &legal.horizon,
            release_time: 2.0,
        },
        received: ConvertibleImAccountTerms {
            opening_balance: 0.0,
            multiplier: 1.0,
            threshold: 0.0,
            addon: 0.0,
            minimum_transfer: 0.0,
            call_times: &legal.horizon,
            release_time: 2.0,
        },
        funding_convention: ConvertibleImFundingConvention::LeftFrozenNominal,
        im_funding_spread: 0.0,
        capital: ConvertibleCapitalRule::ExposureProxy {
            exposure_multiplier: 0.0,
            posted_im_multiplier: 0.0,
            floor: 0.0,
        },
        capital_cost_rate: 0.0,
        ascot_risk_patches: &[],
    };
    let legal_set = ConvertibleCurveQuoteLegalSetV14 {
        config: netting_config,
        margin_capital: margin,
        original_bindings: Vec::new(),
        face_per_lot: Vec::new(),
        original_signed_lots: Vec::new(),
    };
    let legal_sets = vec![legal_set];
    let request = ConvertibleCurveQuoteUpfrontRequestV14 {
        market: &pullback,
        legal_sets: &legal_sets,
        decision_nodes: &nodes,
        compression: &[],
        novations: &[],
        hedges: &hedges,
        limits: &legal.limits,
        scenario_weights: &weights,
        bucketed_margin: &legal.bucketed,
        max_evaluations: 6_561,
    };
    // The fixture pays 1.75 on exercise at year one, versus 1 at year two.
    // The exercised mark retains the discount pillar's quote risk.
    let tapes =
        price_upfront_hedge_unit_tapes_with_recalls_v14(&pullback, &hedges, |id, dates, alt| {
            let exercise = &pullback.spec.curves[0].pillar_dates[..2];
            assert_eq!((id, dates, alt), ("ascot", exercise, 0));
            Ok(pullback.pillar_jets[0] * 1.75)
        })
        .unwrap()
        .into_iter()
        .map(|mut tape| {
            let base = tape.nodes[0].clone();
            let mut stress = base.clone();
            stress.scenario = 1;
            let scale = Dual2::from_value(1.05);
            stress.mark *= scale;
            stress.paid_cash *= scale;
            for delta in &mut stress.delta_channels {
                *delta *= scale;
            }
            for vega in &mut stress.vega_channels {
                vega.cash_vega_per_unit_vol *= scale;
            }
            for c in &mut stress.curvature_repricing {
                c.base_value *= scale;
                c.up_value *= scale;
                c.down_value *= scale;
            }
            tape.nodes = vec![base, stress];
            tape
        })
        .collect::<Vec<_>>();
    let grid = prepare_convertible_curve_quote_upfront_grid_v14(&request, |_| Ok(tapes)).unwrap();
    let exhaustive =
        solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&grid).unwrap();
    let bnb = solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&grid).unwrap();
    assert!(exhaustive.financial_bits_equal(&bnb));
    assert!(exhaustive.validate_against(&grid).is_ok());
    assert!(bnb.validate_against(&grid).is_ok());
    assert!(verify_convertible_curve_quote_upfront_enclosures_v14(&grid).unwrap() > 0);
    let baseline = || {
        black_box(
            solve_convertible_curve_quote_upfront_hedge_and_novation_exhaustive(&grid)
                .unwrap()
                .winner
                .map(|w| w.objective)
                .unwrap_or(f64::INFINITY),
        )
    };
    let optimized = || {
        black_box(
            solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&grid)
                .unwrap()
                .winner
                .map(|w| w.objective)
                .unwrap_or(f64::INFINITY),
        )
    };
    harness::run_comparison_ordered(id, desc, timing, 0.0, reversed, baseline, optimized)
}
