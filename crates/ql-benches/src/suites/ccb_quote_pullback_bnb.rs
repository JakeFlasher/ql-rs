//! Production CB/ASCOT quote pullback, coupled legal novation and certified search.
use crate::{
    ccb_afv_benchmark_inputs,
    harness::{self, ComparisonRow},
};
use ql_ad::Real;
use ql_portfolio::*;
use std::{hint::black_box, time::Instant};

fn fixture<R>(
    large: bool,
    run: impl FnOnce(
        &[ConvertibleCompressionHedgeScenario<'_, 5>],
        &ConvertibleQuoteNovationRequest<'_>,
    ) -> R,
) -> R {
    let (base, market) = ccb_afv_benchmark_inputs();
    let fit = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 52,
        basis_degree: 2,
        seed: 162,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        rate_mean_reversion: 0.1,
        hazard_mean_reversion: 0.2,
        ..Default::default()
    };
    let times = [0.0, 7.0 / 365.0, 14.0 / 365.0, 21.0 / 365.0, 28.0 / 365.0];
    let mut prepared = Vec::new();
    for i in 0..3 {
        let mut spec = base.spec.spec.clone();
        spec.id = ccb::InstrumentId::new(format!("quote162-{i}")).unwrap();
        spec.maturity_date = base.valuation_date.add_days(if i == 0 { 14 } else { 28 });
        spec.coupons.clear();
        spec.conversion.initial_price = 100.0;
        spec.conversion.initial_ratio = 1.0;
        spec.conversion.window_start = spec.maturity_date;
        spec.conversion.window_end = spec.maturity_date;
        let contract = ccb::resolve_contract(
            spec.validate().unwrap(),
            &base.calendar,
            base.valuation_date,
            None,
        )
        .unwrap();
        let mut m = market.clone();
        m.spot = if i == 2 { 120.0 } else { 100.0 };
        m.equity_surface.as_mut().unwrap().spot = m.spot;
        m.equity_surface.as_mut().unwrap().flat_volatility = if i == 2 { 0.22 } else { 0.18 };
        for (t, d) in m
            .discount_curve
            .times
            .iter()
            .zip(&mut m.discount_curve.discounts)
        {
            *d = (-0.02 * t).exp();
        }
        m.credit_curve
            .as_mut()
            .unwrap()
            .hazard_rates
            .fill(if i == 2 { 0.035 } else { 0.02 });
        m.dividends = vec![ccb::DiscreteDividend {
            date: base.valuation_date.add_days(7),
            amount: if i == 2 { 0.7 } else { 0.4 },
        }];
        prepared.push(ccb::prepare_hybrid_cb_model(&contract, &m, &model, &fit).unwrap());
    }
    // Actual conditioned AMC marks, including a separately identified root patch.
    let surfaces = prepared
        .iter()
        .map(|p| {
            let bounds = [
                (p.market().spot.ln() - 0.6, p.market().spot.ln() + 0.6),
                (-0.08, 0.08),
                (-0.8, 0.8),
            ];
            let mut surface = ccb::fit_hybrid_cb_chebyshev_surface(
                p,
                &ccb::HybridCbSurfaceRequest {
                    config: fit,
                    horizons: times
                        .iter()
                        .copied()
                        .filter(|t| *t <= *p.times().last().unwrap())
                        .map(|t| ccb::HybridCbHorizonRequest {
                            horizon_time: t,
                            bounds: [
                                (p.market().spot.ln(), p.market().spot.ln()),
                                (0.0, 0.0),
                                (0.0, 0.0),
                            ],
                            degrees: [0; 3],
                        })
                        .collect(),
                },
            )
            .unwrap();
            for &t in &times {
                if t < *p.times().last().unwrap() {
                    surface = surface
                        .with_conditioned_risk_patch(p, t, bounds, [3; 3], &fit)
                        .unwrap();
                }
            }
            surface
        })
        .collect::<Vec<_>>();
    let names = ["A", "B", "C"];
    let counterparties = ["bank-A", "bank-B", "bank-C"];
    let quantities = [
        [200.0, 1200.0, 100.0, 400.0],
        [200.0, 800.0, 50.0, 300.0],
        [100.0, 300.0, 100.0, 500.0],
    ];
    let books = (0..3)
        .map(|s| {
            (0..4)
                .map(|i| {
                    let p = if i == 3 {
                        2
                    } else if i == 0 {
                        0
                    } else {
                        1
                    };
                    ConvertibleNettingSetTradeSpec {
                        trade_id: ["cb-short", "cb-long", "ascot", "cb-other"][i],
                        equity_id: if i == 3 { "a" } else { "e" },
                        issuer_id: if i == 3 { "j" } else { "i" },
                        signed_face_notional: quantities[s][i],
                        prepared: &prepared[p],
                        surface: &surfaces[p],
                        payoff: if i == 2 {
                            ConvertibleExposurePayoff::Ascot {
                                strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(
                                    vec![50.0, 200.0, 200.0, 200.0, 200.0],
                                ),
                                recall_penalty_bps: 0.0,
                            }
                        } else {
                            ConvertibleExposurePayoff::CbLinkedClaim
                        },
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let factors = (0..3)
        .map(|i| ConvertibleNettingFactorConfig {
            rate_loadings: vec![0.0; 3],
            equity_loadings: [
                ("e".into(), vec![1.0, 0.0, 0.0]),
                ("a".into(), vec![0.0, 1.0, 0.0]),
            ]
            .into(),
            issuer_loadings: [("i".into(), vec![0.0; 3]), ("j".into(), vec![0.0; 3])].into(),
            counterparty_loadings: vec![0.1, 0.0, 0.2],
            counterparty_base_hazard: [0.15, 0.04, 0.09][i],
            counterparty_mean_reversion: 0.2,
            counterparty_log_volatility: 0.1,
            counterparty_recovery: 0.4,
            own_hazard_rate: 0.025,
            own_recovery: 0.4,
        })
        .collect::<Vec<_>>();
    let configs = (0..3)
        .map(|i| ConvertibleNettingSetXvaConfig {
            csa: ConvertibleNettingSetCsaConfig {
                netting_set_id: names[i],
                counterparty_id: counterparties[i],
                own_entity_id: "desk",
                currency: &ccb::Currency::Cny,
                vm_enabled: true,
                threshold_receive: 20.0 + 10.0 * i as f64,
                threshold_post: 10.0,
                mta_receive: 5.0,
                mta_post: 3.0,
                coverage_receive: 0.85,
                coverage_post: 0.7,
                margin_period_of_risk_steps: i,
                opening_vm_received: 0.0,
                initial_margin_received: 0.0,
                initial_margin_posted: 0.0,
                received_vm_reusable: true,
            },
            factors: &factors[i],
            horizon_times: &times,
            exposure_horizon_count: times.len() - i,
            training_paths: 32,
            evaluation_paths: 4,
            seed: 162,
            mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
            conditional_lsmc: fit,
            domain_policy: HybridAscotDomainPolicy::Reject,
            funding_borrow_spread: 0.03,
            funding_lend_spread: 0.01,
            im_funding_spread: 0.02,
        })
        .collect::<Vec<_>>();
    let im = ccb::CheckedSensitivityImModel::new(
        [
            ("rate", 0.01),
            ("credit-i", 0.2),
            ("credit-j", 0.2),
            ("equity-e", 0.1),
            ("equity-a", 0.1),
        ]
        .into_iter()
        .map(|(id, risk_weight)| ccb::SensitivityImFactor {
            id: id.into(),
            risk_weight,
            concentration_threshold: Some(200.0),
        })
        .collect(),
        &(0..5)
            .map(|i| (0..5).map(|j| if i == j { 1.0 } else { 0.1 }).collect())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mapping = [
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
        ConvertibleImFactor::IssuerLogHazard("j".into()),
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::EquityLogSpot("a".into()),
    ];
    let im_mapping = [
        ConvertibleImFactorMapping::DomesticRateState,
        ConvertibleImFactorMapping::IssuerLogHazard("i".into()),
        ConvertibleImFactorMapping::IssuerLogHazard("j".into()),
        ConvertibleImFactorMapping::EquityLogSpot("e".into()),
        ConvertibleImFactorMapping::EquityLogSpot("a".into()),
    ];
    let owners = books
        .iter()
        .zip(&configs)
        .map(|(b, c)| prepare_convertible_netting_set_xva(b, c).unwrap())
        .collect::<Vec<_>>();
    let caches = owners
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let terms = ConvertibleImAccountTerms {
                opening_balance: 0.0,
                multiplier: 1.0,
                threshold: 0.0,
                addon: 0.0,
                minimum_transfer: 0.0,
                call_times: &times[..times.len() - i - 1],
                release_time: times[times.len() - i - 1],
            };
            prepare_convertible_cross_factor_curvature(
                o,
                &ConvertibleCrossFactorPreparation {
                    factors: [
                        ConvertibleCrossFactor::EquitySpot {
                            equity_id: "e".into(),
                        },
                        ConvertibleCrossFactor::EquitySpot {
                            equity_id: "a".into(),
                        },
                        ConvertibleCrossFactor::DomesticShortRate,
                        ConvertibleCrossFactor::IssuerLogHazard {
                            issuer_id: "i".into(),
                        },
                        ConvertibleCrossFactor::IssuerLogHazard {
                            issuer_id: "j".into(),
                        },
                    ],
                    scope: ConvertibleCrossFactorScope::FrozenSurrogatePathLaw,
                    margin: ConvertibleMarginCapitalConfig {
                        im_model: &im,
                        factor_mapping: &mapping,
                        posted: terms.clone(),
                        received: ConvertibleImAccountTerms {
                            multiplier: 0.5,
                            ..terms
                        },
                        funding_convention: ConvertibleImFundingConvention::AccruingOisAccount,
                        im_funding_spread: 0.02,
                        capital: ConvertibleCapitalRule::ExposureProxy {
                            exposure_multiplier: 0.08,
                            posted_im_multiplier: 0.1,
                            floor: 0.0,
                        },
                        capital_cost_rate: 0.12,
                        ascot_risk_patches: &[],
                    },
                    im_mapping: &im_mapping,
                    settlement_cash: &[],
                },
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let scenes = [ConvertibleCompressionHedgeScenario {
        scenario_id: "base",
        sets: &caches,
    }];
    let calibration = ConvertibleMarketQuoteCalibration {
        as_of: base.valuation_date,
        currency: ccb::Currency::Cny,
        equity_ids: vec!["e".into(), "a".into()],
        discount_times: vec![1.0, 2.0],
        credit_curves: vec![
            ConvertibleQuoteCreditCurve {
                issuer_id: "i".into(),
                times: vec![1.0],
                recovery: 0.4,
            },
            ConvertibleQuoteCreditCurve {
                issuer_id: "j".into(),
                times: vec![1.0],
                recovery: 0.4,
            },
        ],
        quote_ids: ["spot-e", "spot-a", "deposit", "irs", "cds-i", "cds-j"]
            .map(String::from)
            .to_vec(),
        instruments: vec![
            ConvertibleMarketQuoteInstrument::EquitySpot { equity: 0 },
            ConvertibleMarketQuoteInstrument::EquitySpot { equity: 1 },
            ConvertibleMarketQuoteInstrument::Deposit {
                maturity: 1.0,
                accrual: 1.0,
            },
            ConvertibleMarketQuoteInstrument::ParIrs {
                payments: vec![(1.0, 1.0), (2.0, 1.0)],
            },
            ConvertibleMarketQuoteInstrument::ParCds {
                credit_curve: 0,
                payments: (1..=4).map(|i| (i as f64 * 0.25, 0.25)).collect(),
            },
            ConvertibleMarketQuoteInstrument::ParCds {
                credit_curve: 1,
                payments: (1..=4).map(|i| (i as f64 * 0.25, 0.25)).collect(),
            },
        ],
    };
    let k = [
        100.0,
        120.0,
        (-0.02_f64).exp(),
        (-0.04_f64).exp(),
        0.02,
        0.035,
    ];
    let q = calibration.quotes(&k).unwrap();
    let pullback = calibration
        .pullback::<4>(&k, &q, |k, _| {
            Ok(vec![
                k[0],
                k[1],
                -k[2].ln() * 0.5 - k[3].ln() * 0.25 - 0.02,
                (k[4] / 0.02).ln(),
                (k[5] / 0.035).ln(),
            ])
        })
        .unwrap();
    assert!(pullback.calibration[4].hessian[2][4].abs() > 1e-5);
    let pullbacks = vec![pullback; 3];
    let fee = ConvertibleHedgeExecutionCost {
        fixed: 0.0,
        net_clean_cash_per_face: 0.0,
        half_spread: 0.02,
        impact: 0.001,
    };
    // Compression settles at the same production clean quote, not an arbitrary par price.
    let slice = &surfaces[1].slices()[0].value;
    let cash_price = slice
        .eval_value(
            ccb::HybridCbConditionalState {
                horizon_time: 0.0,
                log_spot: prepared[1].market().spot.ln(),
                rate_z: 0.0,
                hazard_y: 0.0,
            },
            slice.event_state_key(),
        )
        .unwrap()
        / 100.0;
    let legs = [0, 1].map(|i| ConvertibleCompressionLeg {
        netting_set_id: names[i].into(),
        trade_id: "cb-long".into(),
        face_per_lot: 100.0,
        max_removed_lots: if large { 3 } else { 2 },
        cash_price_per_face: cash_price,
        execution: ConvertibleHedgeExecutionCost {
            half_spread: 0.0001,
            impact: 0.0,
            ..fee
        },
    });
    let novations = [ConvertibleNovationLeg {
        source_set: "A".into(),
        source_trade: "cb-long".into(),
        destination_set: "B".into(),
        destination_trade: "cb-long".into(),
        face_quantities: (0..if large { 7 } else { 5 })
            .map(|i| i as f64 * 100.0)
            .collect(),
        execution: ConvertibleHedgeExecutionCost {
            half_spread: 0.00001,
            impact: 0.0,
            ..fee
        },
    }];
    let hedges = (0..3)
        .map(|i| ConvertibleAtParQuoteHedgeAxis {
            hedge: calibrate_convertible_at_par_quote_hedge(
                &caches[i],
                &format!("par-forward-{i}"),
                "a",
                times[2],
                fee,
            )
            .unwrap(),
            quantities: (0..if i == 2 { 11 } else { 5 })
                .map(|i| i as f64 * 2.0)
                .collect(),
        })
        .collect::<Vec<_>>();
    let weights = [("base".into(), 1.0)];
    let mut limits = vec![ConvertibleStressLimit {
        id: "portfolio-gross".into(),
        scenario_id: "base".into(),
        netting_set_id: None,
        metric: ConvertibleStressLimitMetric::GrossFace,
        lower: None,
        upper: Some(5000.0),
    }];
    for (i, cache) in caches.iter().enumerate() {
        let base = evaluate_convertible_cross_factor_curvature(cache).unwrap();
        limits.push(ConvertibleStressLimit {
            id: format!("{}-cost", names[i]),
            scenario_id: "base".into(),
            netting_set_id: Some(names[i].into()),
            metric: ConvertibleStressLimitMetric::TotalXvaCost,
            lower: None,
            upper: Some(base.channels[8].val.abs() * 1.5 + 1.0),
        });
        limits.push(ConvertibleStressLimit {
            id: format!("{}-gross", names[i]),
            scenario_id: "base".into(),
            netting_set_id: Some(names[i].into()),
            metric: ConvertibleStressLimitMetric::GrossFace,
            lower: None,
            upper: Some(quantities[i].iter().sum::<f64>() * 1.5),
        });
        for (k, &time) in base.times.iter().enumerate() {
            limits.push(ConvertibleStressLimit {
                id: format!("{}-posted-im-{k}", names[i]),
                scenario_id: "base".into(),
                netting_set_id: Some(names[i].into()),
                metric: ConvertibleStressLimitMetric::PostedIm { time },
                lower: None,
                upper: Some(base.expected_posted_im[k] * 1.5 + 1.0),
            });
        }
    }
    let request = ConvertibleQuoteNovationRequest {
        compression: ConvertibleCompressionRequest {
            legs: &legs,
            groups: &[],
            limits: &limits,
            scenario_weights: &weights,
            max_evaluations: 1_000_000,
        },
        novations: &novations,
        hedges: &hedges,
        pullbacks: &pullbacks,
    };
    run(&scenes, &request)
}

pub fn benchmark_ccb_quote_pullback_curvature_and_certified_bnb_compression_novation_hedge(
    scale: usize,
) -> ComparisonRow {
    benchmark_ccb_quote_pullback_curvature_and_certified_bnb_compression_novation_hedge_ordered(
        scale, false,
    )
}
pub fn benchmark_ccb_quote_pullback_curvature_and_certified_bnb_compression_novation_hedge_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    fixture(scale > 1, |scenes, request| {
        let baseline = || {
            let grid = prepare_convertible_quote_novation_grid(scenes, request).unwrap();
            solve_convertible_quote_novation_exhaustive(&grid).unwrap()
        };
        let optimized = || {
            let grid = prepare_convertible_quote_novation_grid(scenes, request).unwrap();
            solve_convertible_quote_novation_bnb(&grid).unwrap()
        };
        let a = baseline();
        let b = optimized();
        assert!(a.financial_bits_equal(&b));
        assert_eq!(a.local_cells, b.local_cells);
        let winner = a.winner.as_ref().unwrap();
        assert!(winner.novated_gross > 0.0);
        assert!(
            winner
                .sets
                .iter()
                .any(|s| s.quotes[8].hessian[2][4].abs() > 1e-10)
        );
        assert!(
            winner.sets.iter().any(
                |s| s.primitive.hessians.iter().enumerate().any(|(i, row)| row
                    .iter()
                    .enumerate()
                    .any(|(j, channels)| i != j && channels.iter().any(|x| x.abs() > 1e-10)))
            )
        );

        let grid = prepare_convertible_quote_novation_grid(scenes, request).unwrap();
        let checked = verify_convertible_quote_novation_enclosures(&grid).unwrap();
        assert!(a.financial_bits_equal(&checked));
        let (warmups, samples) = harness::configured_counts(2, 7);
        let (mut base, mut opt) = (Vec::new(), Vec::new());
        for i in 0..warmups + samples {
            let mut measure = |is_base: bool| {
                let start = Instant::now();
                if is_base {
                    black_box(baseline());
                } else {
                    black_box(optimized());
                }
                let ns = start.elapsed().as_nanos() as f64;
                if i >= warmups {
                    if is_base {
                        base.push(ns);
                    } else {
                        opt.push(ns);
                    }
                }
            };
            if reversed {
                measure(false);
                measure(true);
            } else {
                measure(true);
                measure(false);
            }
        }
        let stats = |mut x: Vec<f64>| {
            x.sort_by(f64::total_cmp);
            let n = x.len();
            (x[n / 2], x[(3 * n) / 4] - x[n / 4])
        };
        let (bm, bi) = stats(base);
        let (om, oi) = stats(opt);
        let speedup = bm / om;
        eprintln!(
            "162 candidates={} cells={} leaves={} pruned={} bounds={} enclosures={} winner={} reversed={reversed}: baseline {bm:.0} ns IQR {bi:.0}; optimized {om:.0} ns IQR {oi:.0}; {speedup:.9}x all_financial_bits=true",
            a.canonical_points,
            b.local_cells,
            b.priced_leaves,
            b.pruned_points,
            b.bounds,
            checked.enclosure_checks,
            b.winner.as_ref().unwrap().rank
        );
        ComparisonRow {
            id: "162_ccb_quote_pullback_curvature_and_certified_bnb_compression_novation_hedge",
            description: "Fresh-cache memoized exhaustive versus certified interval BnB; coupled novation, at-par equity quote hedges and real scheduled CDS/IRS second-order IFT",
            baseline_median_ns: bm,
            baseline_iqr_ns: bi,
            sota_median_ns: om,
            sota_iqr_ns: oi,
            speedup,
            max_abs_diff: 0.0,
            parity_diff: 0.0,
            parity_ok: true,
            parity_tol: 0.0,
            category: "8".into(),
        }
    })
}
