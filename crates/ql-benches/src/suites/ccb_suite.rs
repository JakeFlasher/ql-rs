use crate::ccb_afv_benchmark_inputs;
use crate::harness::{self, BenchConfig, ComparisonRow, def_ordered_forwarders};
use ql_portfolio::*;
use std::hint::black_box;

pub(crate) const WCI_NAMES: [&str; 3] = ["A", "B", "C"];
pub(crate) const WCI_COUNTERPARTIES: [&str; 3] = ["cp-A", "cp-B", "cp-C"];

pub(crate) fn resolve_zero_coupon_cb(
    base: &ccb::ResolvedConvertibleBond,
    id: String,
    maturity_days: i32,
    face_per_unit: f64,
    initial_price: Option<f64>,
    window_from_valuation: bool,
) -> ccb::ResolvedConvertibleBond {
    let mut spec = base.spec.spec.clone();
    spec.id = ccb::InstrumentId::new(id).unwrap();
    spec.maturity_date = base.valuation_date.add_days(maturity_days);
    spec.coupons.clear();
    spec.face_per_unit = face_per_unit;
    if let Some(price) = initial_price {
        spec.conversion.initial_price = price;
    }
    spec.conversion.initial_ratio = spec.face_per_unit / spec.conversion.initial_price;
    spec.conversion.window_start = if window_from_valuation {
        base.valuation_date
    } else {
        spec.maturity_date
    };
    spec.conversion.window_end = spec.maturity_date;
    ccb::resolve_contract(
        spec.validate().unwrap(),
        &base.calendar,
        base.valuation_date,
        None,
    )
    .unwrap()
}

pub(crate) fn wci_flat_market(
    market: &ccb::ConvertibleMarketSnapshot,
    valuation_date: ql_time::Date,
    spot: f64,
    dividend: Option<f64>,
) -> ccb::ConvertibleMarketSnapshot {
    let mut m = market.clone();
    m.spot = spot;
    m.equity_surface.as_mut().unwrap().spot = spot;
    if let Some(amount) = dividend {
        m.dividends = vec![ccb::DiscreteDividend {
            date: valuation_date.add_days(7),
            amount,
        }];
    }
    m.equity_surface.as_mut().unwrap().flat_volatility = 0.12;
    m.discount_curve.discounts.fill(1.0);
    m.credit_curve.as_mut().unwrap().hazard_rates.fill(0.01);
    m.credit_recovery = Some(0.0);
    m.borrow_curve = Some(ccb::CurveSnapshot {
        times: vec![0.0, 1.0],
        values: vec![1.0; 2],
        extrapolation: ccb::CurveExtrapolation::FlatForward,
    });
    m
}

fn dividend_log_center(p: &ccb::PreparedHybridCbModel, t: f64) -> f64 {
    (p.market().spot * (-0.99 * t).exp()
        - if t >= 7.0 / 365.0 {
            p.market().dividends[0].amount
        } else {
            0.0
        })
    .ln()
}

pub(crate) fn fit_patched_surface_const90(
    p: &ccb::PreparedHybridCbModel,
    fit: ccb::LsmcConfig,
    times: &[f64],
    center_fn: impl Fn(f64) -> f64,
    degrees: [usize; 3],
    value_fn: impl Fn(f64, f64, f64) -> f64,
) -> ccb::HybridCbChebyshevSurface {
    let x = p.market().spot.ln();
    let mut s = ccb::fit_hybrid_cb_chebyshev_surface(
        p,
        &ccb::HybridCbSurfaceRequest {
            config: fit,
            horizons: times
                .iter()
                .map(|&t| {
                    let center = center_fn(t);
                    ccb::HybridCbHorizonRequest {
                        horizon_time: t,
                        bounds: [(center, center), (0.0, 0.0), (0.0, 0.0)],
                        degrees: [0; 3],
                    }
                })
                .collect(),
        },
    )
    .unwrap();
    for &t in &times[..times.len() - 1] {
        let key = s
            .slices()
            .iter()
            .find(|s| s.value.horizon_time() == t)
            .unwrap()
            .value
            .event_state_key()
            .clone();
        let bounds = [(x - 1.0, x + 1.0), (-0.1, 0.1), (-0.6, 0.6)];
        let value =
            ccb::fit_hybrid_cb_chebyshev_slice_3d(t, key.clone(), bounds, degrees, &value_fn)
                .unwrap();
        let floor =
            ccb::fit_hybrid_cb_chebyshev_slice_3d(t, key, bounds, [1; 3], |_, _, _| 90.0).unwrap();
        s = s.with_local_risk_patch(p, value, floor).unwrap();
    }
    s
}

pub(crate) fn default_exposure_margin_config<'a>(
    im_model: &'a ccb::CheckedSensitivityImModel,
    factor_mapping: &'a [ConvertibleImFactor],
    call_times: &'a [f64],
    release_time: f64,
    minimum_transfer: f64,
) -> ConvertibleMarginCapitalConfig<'a> {
    let terms = ConvertibleImAccountTerms {
        opening_balance: 0.0,
        multiplier: 1.0,
        threshold: 0.0,
        addon: 0.0,
        minimum_transfer,
        call_times,
        release_time,
    };
    ConvertibleMarginCapitalConfig {
        im_model,
        factor_mapping,
        posted: terms.clone(),
        received: ConvertibleImAccountTerms {
            multiplier: 0.6,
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
    }
}

pub(crate) fn wci_factors(multi_equity_per_set: bool) -> Vec<Vec<ConvertibleNettingFactorConfig>> {
    (0..2)
        .map(|w| {
            (0..3)
                .map(|k| {
                    let (equity_loadings, issuer_loadings) = if multi_equity_per_set {
                        (
                            [
                                ("e".into(), vec![1.0, 0.0, 0.0, 0.0]),
                                ("a".into(), vec![0.0, 1.0, 0.0, 0.0]),
                            ]
                            .into(),
                            [("i".into(), vec![0.0; 4]), ("j".into(), vec![0.0; 4])].into(),
                        )
                    } else {
                        (
                            [(
                                (if k == 2 { "a" } else { "e" }).into(),
                                if k == 2 {
                                    vec![0.0, 1.0, 0.0, 0.0]
                                } else {
                                    vec![1.0, 0.0, 0.0, 0.0]
                                },
                            )]
                            .into(),
                            [((if k == 2 { "j" } else { "i" }).into(), vec![0.0; 4])].into(),
                        )
                    };
                    ConvertibleNettingFactorConfig {
                        rate_loadings: vec![0.0; 4],
                        equity_loadings,
                        issuer_loadings,
                        counterparty_loadings: if w == 0 {
                            vec![0.0, 0.0, 0.0, 0.8]
                        } else {
                            vec![0.6, -0.3, 0.0, 0.3]
                        },
                        counterparty_base_hazard: 0.12 + 0.04 * k as f64,
                        counterparty_mean_reversion: 0.3,
                        counterparty_log_volatility: 0.3,
                        counterparty_recovery: 0.4,
                        own_hazard_rate: 0.06,
                        own_recovery: 0.4,
                    }
                })
                .collect()
        })
        .collect()
}

pub(crate) fn wci_xva_configs<'a>(
    factors: &'a [Vec<ConvertibleNettingFactorConfig>],
    sparse: &'a [f64],
    times: &'a [f64],
    paths: usize,
    seed: u64,
    fit: ccb::LsmcConfig,
) -> Vec<Vec<ConvertibleNettingSetXvaConfig<'a>>> {
    (0..8)
        .map(|m| {
            (0..3)
                .map(|k| ConvertibleNettingSetXvaConfig {
                    csa: ConvertibleNettingSetCsaConfig {
                        netting_set_id: WCI_NAMES[k],
                        counterparty_id: WCI_COUNTERPARTIES[k],
                        own_entity_id: "own",
                        currency: &ccb::Currency::Cny,
                        vm_enabled: true,
                        threshold_receive: 50.0,
                        threshold_post: 50.0,
                        mta_receive: 15.0,
                        mta_post: 15.0,
                        coverage_receive: 0.8,
                        coverage_post: 0.7,
                        margin_period_of_risk_steps: 0,
                        opening_vm_received: 0.0,
                        initial_margin_received: 0.0,
                        initial_margin_posted: 0.0,
                        received_vm_reusable: k != 2,
                    },
                    factors: &factors[m & 1][k],
                    horizon_times: if k == 0 { sparse } else { times },
                    exposure_horizon_count: if k == 0 { 3 } else { times.len() },
                    training_paths: 32,
                    evaluation_paths: paths,
                    seed,
                    mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
                    conditional_lsmc: fit,
                    domain_policy: HybridAscotDomainPolicy::Reject,
                    funding_borrow_spread: 0.03,
                    funding_lend_spread: 0.01,
                    im_funding_spread: 0.02,
                })
                .collect()
        })
        .collect()
}

pub(crate) fn wci_times(
    prepared: &[ccb::PreparedHybridCbModel],
) -> (f64, Vec<f64>, [f64; 3], [f64; 3]) {
    let end = *prepared[0].times().last().unwrap();
    let mut times = prepared[0].times().to_vec();
    times.extend([end * 0.25, end * 0.5]);
    times.sort_by(f64::total_cmp);
    times.dedup();
    (
        end,
        times,
        [0.0, end * 0.5, end],
        [0.0, end * 0.25, end * 0.75],
    )
}

pub(crate) fn wci_im_models(factor_count: usize) -> Vec<ccb::CheckedSensitivityImModel> {
    (0..2)
        .map(|stress| {
            ccb::CheckedSensitivityImModel::new(
                (0..factor_count)
                    .map(|i| ccb::SensitivityImFactor {
                        id: format!("f{i}"),
                        risk_weight: (if i == 2 { 0.01 } else { 0.1 }) * (1.0 + stress as f64),
                        concentration_threshold: Some(50.0),
                    })
                    .collect(),
                &(0..factor_count)
                    .map(|i| {
                        (0..factor_count)
                            .map(|j| if i == j { 1.0 } else { 0.0 })
                            .collect()
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        })
        .collect()
}

pub(crate) fn wci_margin_configs<'a>(
    models: &'a [ccb::CheckedSensitivityImModel],
    mappings: [&'a [ConvertibleImFactor]; 3],
    sparse: &'a [f64],
    times: &'a [f64],
    end: f64,
) -> Vec<Vec<ConvertibleMarginCapitalConfig<'a>>> {
    (0..8)
        .map(|m| {
            (0..3)
                .map(|k| {
                    let call = if k == 0 {
                        &sparse[..2]
                    } else {
                        &times[..times.len() - 1]
                    };
                    default_exposure_margin_config(
                        &models[(m >> 2) & 1],
                        mappings[k],
                        call,
                        end,
                        0.0,
                    )
                })
                .collect()
        })
        .collect()
}

pub(crate) fn wci_credit_drivers(traces: &[Vec<u8>]) -> Vec<ConvertibleCreditDriver<'_>> {
    WCI_COUNTERPARTIES
        .iter()
        .map(|id| ConvertibleCreditDriver {
            party: ConvertibleCreditParty::Counterparty((*id).into()),
            grade_law: ConvertibleCreditGradeLaw::External {
                grades_by_path: traces,
            },
        })
        .chain(std::iter::once(ConvertibleCreditDriver {
            party: ConvertibleCreditParty::Own,
            grade_law: ConvertibleCreditGradeLaw::Constant(2),
        }))
        .collect()
}

pub(crate) fn wci_step_downs(end: f64) -> Vec<ConvertibleCsaStepDown> {
    (0..3)
        .map(|k| ConvertibleCsaStepDown {
            netting_set_id: WCI_NAMES[k].into(),
            receive: Some(ConvertibleCsaThresholdSchedule {
                party: ConvertibleCreditParty::Counterparty(WCI_COUNTERPARTIES[k].into()),
                notice_lag_years: end * 0.1,
                stages: vec![ConvertibleCsaThresholdStage {
                    trigger: ConvertibleCsaCreditTrigger::RatingAtOrWorse(2),
                    threshold: 10.0,
                }],
            }),
            post: Some(ConvertibleCsaThresholdSchedule {
                party: ConvertibleCreditParty::Own,
                notice_lag_years: end * 0.3,
                stages: vec![ConvertibleCsaThresholdStage {
                    trigger: ConvertibleCsaCreditTrigger::RatingAtOrWorse(2),
                    threshold: 10.0,
                }],
            }),
        })
        .collect()
}

pub(crate) fn wci_scenarios<'a>(
    scene_ids: &'a [String],
    observations: &'a [f64],
    configs: &'a [Vec<ConvertibleNettingSetXvaConfig<'a>>],
    margins: &'a [Vec<ConvertibleMarginCapitalConfig<'a>>],
    drivers: &'a [ConvertibleCreditDriver<'a>],
    step: &'a [ConvertibleCsaStepDown],
) -> Vec<ConvertibleCreditStressScenario<'a>> {
    (0..8)
        .map(|m| ConvertibleCreditStressScenario {
            scenario_id: &scene_ids[m],
            toggle_mask: m as u8,
            observation_times: observations,
            netting_configs: &configs[m],
            margin_terms: &margins[m],
            credit_drivers: drivers,
            step_downs: if m & 2 != 0 { step } else { &[] },
        })
        .collect()
}

pub(crate) fn wci_early_ascot_settlement(
    early: &ConvertibleNettingSetTradeSpec<'_>,
    paths: usize,
    parameter_tangents: Vec<ConvertibleCashParameterTangent>,
) -> (
    ConvertibleNettingTradeBinding,
    Vec<Vec<ConvertibleSettlementCashJet>>,
) {
    let binding = ConvertibleNettingTradeBinding {
        trade_id: early.trade_id.into(),
        issuer_id: early.issuer_id.into(),
        equity_id: early.equity_id.into(),
        signed_face_notional: early.signed_face_notional,
        contract: early.prepared.contract().clone(),
        market: early.prepared.market().clone(),
        model: *early.prepared.model(),
        payoff: early.payoff.clone(),
    };
    let cash = vec![
        vec![ConvertibleSettlementCashJet {
            simulation_node: 0,
            payment_ordinal: 0,
            event_state_key: early.surface.slices()[0].value.event_state_key().clone(),
            kind: ConvertibleSettlementCashKind::ForcedAscotSettlement,
            undiscounted_cash: 150.0,
            spatial_gradient: [200.0, 0.0, 0.0],
            spatial_hessian_upper: [200.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            parameter_tangents,
            status: RiskChannelStatus::Smooth,
        }];
        paths
    ];
    (binding, cash)
}

pub(crate) fn wci_greek_requests<'a>(
    cash_tapes: &'a [ConvertibleSettlementCashTape<'a>],
    first_order: impl Fn(usize) -> ConvertibleGreekPreparation<'a>,
) -> Vec<Vec<ConvertibleGreekPreparationOrder3<'a>>> {
    (0..8)
        .map(|_| {
            (0..3)
                .map(|k| ConvertibleGreekPreparationOrder3 {
                    first_order: first_order(k),
                    settlement_cash: if k == 2 { cash_tapes } else { &[] },
                })
                .collect()
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
struct CcbFrontier160Result {
    compression: ConvertibleCompressionReport,
    spot_block_toggle_mask: u8,
    spot_blocks: Vec<ConvertibleSpotBlockReport<2>>,
}

def_ordered_forwarders! {
    benchmark_ccb_multiequity_curvature_and_exact_compression
        => benchmark_ccb_multiequity_curvature_and_exact_compression_ordered,
    benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt
        => benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt_ordered,
}
/// Same complete workload, with actual measurement order reversed when requested.
pub fn benchmark_ccb_multiequity_curvature_and_exact_compression_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let (warmup_iters, samples) = harness::configured_counts(2, 7);
    let timing = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: scale.max(1),
    };
    let smoke = (warmup_iters, samples) == (0, 1);
    let paths = if smoke { 16 } else { 512 };
    let count = if smoke { 4 } else { 16 };
    let choices: usize = if smoke { 3 } else { 5 };
    let start = std::time::Instant::now();
    let (base, market) = ccb_afv_benchmark_inputs();
    let fit = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 26,
        basis_degree: 2,
        seed: 160,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let prepared: Vec<_> = (0..3)
        .map(|i| {
            let c = resolve_zero_coupon_cb(
                &base,
                format!("bench160-{i}"),
                28,
                100.0,
                Some(if i == 2 { 60.0 } else { 200.0 }),
                i == 2,
            );
            let m = wci_flat_market(
                &market,
                base.valuation_date,
                if i == 0 { 80.0 } else { 120.0 },
                Some(if i == 0 { 1.0 } else { 2.0 }),
            );
            ccb::prepare_hybrid_cb_model(&c, &m, &model, &fit).unwrap()
        })
        .collect();
    let (end, times, sparse, observations) = wci_times(&prepared);
    let surfaces: Vec<_> = prepared
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let x = p.market().spot.ln();
            fit_patched_surface_const90(
                p,
                fit,
                &times,
                |t| dividend_log_center(p, t),
                [3, 2, 2],
                |xx, z, y| {
                    let q = xx - x;
                    if i == 2 {
                        190.0
                    } else {
                        100.0
                            + 3.0 * q
                            + 2.0 * q * q
                            + (1.0 + i as f64) * q * q * q
                            + 4.0 * z
                            + 2.0 * y
                            + q * z * y
                    }
                },
            )
        })
        .collect();
    let ids: Vec<_> = (0..count).map(|i| format!("inc{i}")).collect();
    let books: Vec<Vec<_>> = (0..3)
        .map(|k| {
            (0..count)
                .map(|i| {
                    let ix = if k == 2 && i == count - 1 { 2 } else { i % 2 };
                    ConvertibleNettingSetTradeSpec {
                        trade_id: &ids[i],
                        issuer_id: if ix == 0 { "i" } else { "j" },
                        equity_id: if ix == 0 { "e" } else { "a" },
                        signed_face_notional: if i % 4 == 1 { -50.0 } else { 100.0 },
                        prepared: &prepared[ix],
                        surface: &surfaces[ix],
                        payoff: if ix == 2 {
                            ConvertibleExposurePayoff::Ascot {
                                strike_convention: AscotStrikeConvention::DirtyStrikeSchedule(
                                    vec![50.0; times.len()],
                                ),
                                recall_penalty_bps: 0.0,
                            }
                        } else {
                            ConvertibleExposurePayoff::CbLinkedClaim
                        },
                    }
                })
                .collect()
        })
        .collect();
    let names = WCI_NAMES;
    let factors = wci_factors(true);
    let configs = wci_xva_configs(&factors, &sparse, &times, paths, 160, fit);
    let mapping = [
        ConvertibleImFactor::EquityLogSpot("e".into()),
        ConvertibleImFactor::EquityLogSpot("a".into()),
        ConvertibleImFactor::DomesticRateState,
        ConvertibleImFactor::IssuerLogHazard("i".into()),
        ConvertibleImFactor::IssuerLogHazard("j".into()),
    ];
    let models = wci_im_models(5);
    let margins = wci_margin_configs(&models, [&mapping; 3], &sparse, &times, end);
    let traces = vec![vec![0, 2, 0]; paths];
    let drivers = wci_credit_drivers(&traces);
    let step = wci_step_downs(end);
    let scene_ids: Vec<_> = (0..8).map(|m| format!("WCI-{m}")).collect();
    let scenes = wci_scenarios(
        &scene_ids,
        &observations,
        &configs,
        &margins,
        &drivers,
        &step,
    );
    let universe = prepare_convertible_credit_stress_universe(&books, &scenes).unwrap();
    let (binding, cash) = wci_early_ascot_settlement(&books[2][count - 1], paths, vec![]);
    let cash_tapes = [ConvertibleSettlementCashTape {
        binding: &binding,
        paths: &cash,
    }];
    let requests = wci_greek_requests(&cash_tapes, |_| ConvertibleGreekPreparation {
        equity_id: "e",
        issuer_id: "i",
        scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
        responses: &[],
    });
    let cache = prepare_convertible_credit_stress_cache(&universe, &requests).unwrap();
    let block_risk = NettingXvaRiskConfig {
        factors: vec![
            NettingXvaRiskFactor::LogSpot {
                equity_id: "e".into(),
            },
            NettingXvaRiskFactor::LogSpot {
                equity_id: "a".into(),
            },
        ],
        scope: NettingXvaRiskScope::FrozenSurfacePathLaw,
        include_trade_marginals: false,
        include_removals: false,
    };
    assert!(universe.netting_set(8, "A").is_none());
    assert!(universe.netting_set(7, "missing").is_none());
    let bases: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(k, id)| {
            universe
                .netting_set(7, id)
                .unwrap()
                .prepare_margin_cache(&margins[7][k], &block_risk)
                .unwrap()
        })
        .collect();
    let blocks: Vec<_> = bases
        .iter()
        .enumerate()
        .map(|(k, b)| {
            prepare_convertible_spot_block_cache(
                b,
                &ConvertibleSpotBlockPreparation {
                    equity_ids: ["e", "a"],
                    settlement_cash: if k == 2 { &cash_tapes } else { &[] },
                },
            )
            .unwrap()
        })
        .collect();
    let legs: Vec<_> = [
        (0, 0, 100.0, 1.04),
        (0, 1, 50.0, 0.97),
        (1, 0, 100.0, 1.03),
        (2, 0, 100.0, 1.02),
    ]
    .into_iter()
    .map(|(k, i, capacity, price)| ConvertibleCompressionLeg {
        netting_set_id: names[k].into(),
        trade_id: ids[i].clone(),
        face_per_lot: capacity / (choices - 1) as f64,
        max_removed_lots: (choices - 1) as u64,
        cash_price_per_face: price,
        execution: ConvertibleHedgeExecutionCost {
            half_spread: 0.0001,
            ..Default::default()
        },
    })
    .collect();
    let gross = books
        .iter()
        .flatten()
        .map(|t| t.signed_face_notional.abs())
        .sum::<f64>();
    let limits = [
        ConvertibleStressLimit {
            id: "retained-face".into(),
            scenario_id: scene_ids[7].clone(),
            netting_set_id: None,
            metric: ConvertibleStressLimitMetric::GrossFace,
            lower: Some(gross - 175.0),
            upper: None,
        },
        ConvertibleStressLimit {
            id: "shared-im-observation".into(),
            scenario_id: scene_ids[7].clone(),
            netting_set_id: None,
            metric: ConvertibleStressLimitMetric::PostedIm { time: 0.0 },
            lower: Some(0.01),
            upper: None,
        },
    ];
    let weights: Vec<_> = scene_ids.iter().map(|id| (id.clone(), 0.125)).collect();
    let request = ConvertibleCompressionRequest {
        legs: &legs,
        groups: &[],
        limits: &limits,
        scenario_weights: &weights,
        max_evaluations: choices.pow(4),
    };
    let prep = start.elapsed();
    let finish = |compression: ConvertibleCompressionReport| {
        let spot_blocks = blocks
            .iter()
            .zip(names)
            .map(|(b, id)| {
                let unwinds: Vec<_> = compression
                    .selected_unwinds
                    .iter()
                    .filter(|u| u.netting_set_id == id)
                    .cloned()
                    .collect();
                evaluate_convertible_spot_block(b, &unwinds).unwrap()
            })
            .collect();
        CcbFrontier160Result {
            compression,
            spot_block_toggle_mask: 7,
            spot_blocks,
        }
    };
    let baseline =
        || finish(solve_convertible_portfolio_compression_and_unwind(&cache, &request).unwrap());
    let optimized = || {
        finish(
            solve_convertible_compression_grid_exact(
                &prepare_convertible_compression_grid(&cache, &request).unwrap(),
            )
            .unwrap(),
        )
    };
    let a = baseline();
    let b = optimized();
    check_complete(&a, &b);
    assert_eq!(a.compression.total_points, choices.pow(4));
    assert_eq!(a.compression.evaluated_points, choices.pow(4));
    assert!(a.compression.feasible_points > 1 && a.compression.feasible_points < choices.pow(4));
    assert_eq!(a.compression.status, HedgeSearchStatus::GlobalGridOptimum);
    assert!(
        a.compression
            .selected_removed_lots
            .as_ref()
            .unwrap()
            .iter()
            .any(|n| *n > 0)
    );
    for block in &a.spot_blocks {
        assert!(
            block.proposed.gammas[0][1]
                .derivative
                .unwrap()
                .xva
                .im_funding_cost
                .abs()
                > 1e-15
        );
        assert_eq!(block.proposed.gammas[0][1], block.proposed.gammas[1][0]);
    }
    eprintln!(
        "160 preparation {prep:?}; paths={paths}, incumbents/set={count}, three legal sets, two equities/set, 8 masks, {} candidates; selected {:?}",
        choices.pow(4),
        a.compression.selected_removed_lots
    );
    // Diagnostic complete search and common finishing costs; official ratio below
    // includes grid preparation, invocation-local memo and all three block replays.
    if !smoke {
        let phase = std::time::Instant::now();
        let r = solve_convertible_portfolio_compression_and_unwind(&cache, &request).unwrap();
        let search_b = phase.elapsed();
        let phase = std::time::Instant::now();
        let r = black_box(finish(r));
        let common = phase.elapsed();
        black_box(r);
        let phase = std::time::Instant::now();
        black_box(
            solve_convertible_compression_grid_exact(
                &prepare_convertible_compression_grid(&cache, &request).unwrap(),
            )
            .unwrap(),
        );
        eprintln!(
            "160 phase diagnostic full-report search {search_b:?}, score/search/validation/winner {:?}, three blocks {common:?}",
            phase.elapsed()
        );
    }
    let measure_base = || {
        harness::measure_ns(timing, || {
            black_box(baseline());
            0.0
        })
    };
    let measure_opt = || {
        harness::measure_ns(timing, || {
            black_box(optimized());
            0.0
        })
    };
    let (base, opt) = if reversed {
        let opt = measure_opt();
        (measure_base(), opt)
    } else {
        let base = measure_base();
        (base, measure_opt())
    };
    let row = ComparisonRow {
        id: "160_ccb_multiequity_curvature_and_exact_compression",
        description: "Matched warm W/C/I compression and selected two-equity Hessian: full-report versus score-first exact search",
        baseline_median_ns: base.0,
        baseline_iqr_ns: base.1,
        sota_median_ns: opt.0,
        sota_iqr_ns: opt.1,
        speedup: base.0 / opt.0,
        max_abs_diff: 0.0,
        parity_diff: 0.0,
        parity_ok: true,
        parity_tol: 0.0,
        category: "8".into(),
    };
    eprintln!(
        "160 reversed={reversed}: baseline {:.3} ms (IQR {:.3}), optimized {:.3} ms (IQR {:.3}), {:.4}x",
        base.0 / 1e6,
        base.1 / 1e6,
        opt.0 / 1e6,
        opt.1 / 1e6,
        row.speedup
    );
    row
}

fn check_complete(a: &CcbFrontier160Result, b: &CcbFrontier160Result) {
    let normalize = |mut r: CcbFrontier160Result| {
        r.compression.validate().unwrap();
        assert_eq!(r.spot_block_toggle_mask, 7);
        assert_eq!(r.spot_blocks.len(), 3);
        for w in std::iter::once(&mut r.compression.work)
            .chain(
                r.compression
                    .selected_stress
                    .iter_mut()
                    .map(|r| &mut r.work),
            )
            .chain(r.spot_blocks.iter_mut().map(|r| &mut r.work))
        {
            assert_eq!(w.new_outer_paths, 0);
            assert_eq!(w.incumbent_queries, 0);
            assert_eq!(w.bumped_full_evaluations, 0);
            *w = Default::default();
        }
        r
    };
    let (a, b) = (normalize(a.clone()), normalize(b.clone()));
    // These derived reports have lossless Debug, including all bindings and nested
    // channels. Token traversal also distinguishes signed zeros, unlike PartialEq.
    let (a, b) = (format!("{a:?}"), format!("{b:?}"));
    assert!(
        a == b,
        "complete report metadata/numeric representation differs"
    );
    let split = |c: char| c.is_whitespace() || "[](),:{}".contains(c);
    let (a, b): (Vec<_>, Vec<_>) = (a.split(split).collect(), b.split(split).collect());
    assert_eq!(a.len(), b.len());
    for (a, b) in a.into_iter().zip(b) {
        match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(a), Ok(b)) => {
                assert!(a.is_finite() && b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
            _ => assert_eq!(a, b),
        }
    }
}

/// Identical strong unit-tape leaf evaluator; only invocation-local memoization differs.
pub fn benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let (warmup_iters, samples) = harness::configured_counts(2, 7);
    let timing = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: scale.max(1),
    };
    let paths = 16;
    let start = std::time::Instant::now();
    let (base, market) = ccb_afv_benchmark_inputs();
    let fit = ccb::LsmcConfig {
        num_paths: 128,
        steps_per_year: 26,
        basis_degree: 2,
        seed: 161,
        antithetic_control_variate: true,
        ..Default::default()
    };
    let model = ccb::HwHazardCbModel {
        rate_volatility: 0.0,
        hazard_log_volatility: 0.0,
        ..Default::default()
    };
    let prepared: Vec<_> = (0..2)
        .map(|i| {
            let c = resolve_zero_coupon_cb(
                &base,
                format!("bench161-{i}"),
                28,
                100.0,
                Some(200.0),
                false,
            );
            let m = wci_flat_market(
                &market,
                base.valuation_date,
                if i == 0 { 80.0 } else { 120.0 },
                Some(if i == 0 { 1.0 } else { 2.0 }),
            );
            ccb::prepare_hybrid_cb_model(&c, &m, &model, &fit).unwrap()
        })
        .collect();
    let end = *prepared[0].times().last().unwrap();
    let times = vec![
        0.0,
        7.0 / 365.0,
        9.0 / 365.0,
        14.0 / 365.0,
        21.0 / 365.0,
        23.0 / 365.0,
        end,
    ];
    let surfaces: Vec<_> = prepared
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let x = p.market().spot.ln();
            fit_patched_surface_const90(
                p,
                fit,
                &times,
                |t| dividend_log_center(p, t),
                [3; 3],
                |xx, z, y| {
                    let q = xx - x;
                    100.0
                        + 3.0 * q
                        + 2.0 * q * q
                        + (1.0 + i as f64) * q * q * q
                        + 4.0 * z
                        + 2.0 * y
                        + q * z * y
                        + 0.3 * z * z * z
                        + 0.2 * y * y * y
                        + 0.4 * q * q * z
                        + 0.2 * q * q * y
                        + 0.3 * q * z * z
                        + 0.4 * q * y * y
                        + 0.2 * z * z * y
                        + 0.1 * z * y * y
                        + 0.3 * z * z
                        + 0.2 * y * y
                        + 0.4 * z * y
                },
            )
        })
        .collect();

    let books: Vec<Vec<_>> = (0..3)
        .map(|_| {
            (0..2)
                .map(|i| ConvertibleNettingSetTradeSpec {
                    trade_id: if i == 0 { "long" } else { "short" },
                    issuer_id: if i == 0 { "i" } else { "j" },
                    equity_id: if i == 0 { "e" } else { "a" },
                    signed_face_notional: if i == 0 { 800.0 } else { -300.0 },
                    prepared: &prepared[i],
                    surface: &surfaces[i],
                    payoff: ConvertibleExposurePayoff::CbLinkedClaim,
                })
                .collect()
        })
        .collect();
    let factors = ConvertibleNettingFactorConfig {
        rate_loadings: vec![0.0; 3],
        equity_loadings: [
            ("e".into(), vec![1.0, 0.0, 0.0]),
            ("a".into(), vec![0.0, 1.0, 0.0]),
        ]
        .into(),
        issuer_loadings: [("i".into(), vec![0.0; 3]), ("j".into(), vec![0.0; 3])].into(),
        counterparty_loadings: vec![0.2, -0.2, 0.4],
        counterparty_base_hazard: 0.12,
        counterparty_mean_reversion: 0.3,
        counterparty_log_volatility: 0.2,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.06,
        own_recovery: 0.4,
    };
    let names = ["A", "B", "C"];
    let configs: Vec<_> = names
        .iter()
        .map(|id| ConvertibleNettingSetXvaConfig {
            csa: ConvertibleNettingSetCsaConfig {
                netting_set_id: id,
                counterparty_id: "cp",
                own_entity_id: "own",
                currency: &ccb::Currency::Cny,
                vm_enabled: true,
                threshold_receive: 50.0,
                threshold_post: 50.0,
                mta_receive: 15.0,
                mta_post: 15.0,
                coverage_receive: 0.8,
                coverage_post: 0.7,
                margin_period_of_risk_steps: 0,
                opening_vm_received: 0.0,
                initial_margin_received: 0.0,
                initial_margin_posted: 0.0,
                received_vm_reusable: true,
            },
            factors: &factors,
            horizon_times: &times,
            exposure_horizon_count: times.len(),
            training_paths: 32,
            evaluation_paths: paths,
            seed: 161,
            mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
            conditional_lsmc: fit,
            domain_policy: HybridAscotDomainPolicy::Reject,
            funding_borrow_spread: 0.03,
            funding_lend_spread: 0.01,
            im_funding_spread: 0.02,
        })
        .collect();
    let model = ccb::CheckedSensitivityImModel::cross_class_with_isda_v2_6([
        bench161_class(&["rate"], 0.01),
        bench161_class(&["credit-i", "credit-j"], 0.2),
        bench161_class(&["equity-e", "equity-a"], 0.1),
    ])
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
    let margin =
        default_exposure_margin_config(&model, &mapping, &times[..times.len() - 1], end, 0.1);
    let owners = books
        .iter()
        .zip(&configs)
        .map(|(b, c)| prepare_convertible_netting_set_xva(b, c).unwrap())
        .collect::<Vec<_>>();
    let caches = owners
        .iter()
        .map(|o| {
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
                    margin: margin.clone(),
                    im_mapping: &im_mapping,
                    settlement_cash: &[],
                },
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let im_limit = caches
        .iter()
        .map(|c| {
            evaluate_convertible_cross_factor_curvature(c)
                .unwrap()
                .expected_posted_im[0]
        })
        .sum::<f64>()
        * 0.98;
    let scenes = [ConvertibleCompressionHedgeScenario {
        scenario_id: "base",
        sets: &caches,
    }];
    let legs = names.map(|id| ConvertibleCompressionLeg {
        netting_set_id: id.into(),
        trade_id: "long".into(),
        face_per_lot: 50.0,
        max_removed_lots: 4,
        cash_price_per_face: 1.001,
        execution: ConvertibleHedgeExecutionCost {
            half_spread: 0.0001,
            ..Default::default()
        },
    });
    let instruments = [
        ConvertibleCrossFactorHedgeInstrument::EquitySpotUnit {
            equity_id: "e".into(),
        },
        ConvertibleCrossFactorHedgeInstrument::DomesticRateSwapProxy {
            fixed_rate: 0.015,
            dv01_scale: 300.0,
        },
        ConvertibleCrossFactorHedgeInstrument::IssuerHazardCdsProxy {
            issuer_id: "i".into(),
            strike_intensity: 0.01,
            loss_given_default: 0.6,
        },
    ];
    let hedges = instruments
        .into_iter()
        .enumerate()
        .map(|(i, instrument)| ConvertibleHedgeAxisSpec {
            hedge: ConvertibleHedgeInstrumentSpec {
                id: format!("hedge-{i}"),
                netting_set_id: names[i].into(),
                instrument,
                purchase_cash_per_unit: [80.0, -4.5, 0.0][i],
                execution: ConvertibleHedgeExecutionCost {
                    half_spread: 0.001,
                    impact: 0.0001,
                    ..Default::default()
                },
                maturity: end,
                payments: vec![(end, 1.0)],
            },
            quantities: vec![-1.0, 0.0, 1.0],
        })
        .collect::<Vec<_>>();
    let limits = [ConvertibleStressLimit {
        id: "IM-cap".into(),
        scenario_id: "base".into(),
        netting_set_id: None,
        metric: ConvertibleStressLimitMetric::PostedIm { time: 0.0 },
        lower: None,
        upper: Some(im_limit),
    }];
    let weights = [("base".into(), 1.0)];
    let request = ConvertibleCompressionHedgeRequest {
        compression: ConvertibleCompressionRequest {
            legs: &legs,
            groups: &[],
            limits: &limits,
            scenario_weights: &weights,
            max_evaluations: 3375,
        },
        hedges: &hedges,
    };
    let prep = start.elapsed();
    let baseline = || {
        let grid = prepare_convertible_compression_and_hedge_grid(&scenes, &request).unwrap();
        solve_convertible_compression_and_hedge_exhaustive_reference(&grid).unwrap()
    };
    let optimized = || {
        let grid = prepare_convertible_compression_and_hedge_grid(&scenes, &request).unwrap();
        solve_convertible_compression_and_hedge_exact(&grid).unwrap()
    };
    let a = baseline();
    let b = optimized();
    let parity = a.financial_bits_equal(&b);
    assert_eq!(a.evaluated_points, 3375);
    assert_eq!(a.local_set_evaluations, 10125);
    assert_eq!(b.local_set_evaluations, 45);
    assert!(a.feasible_points > 0 && a.feasible_points < 3375);
    let measure_base = || {
        harness::measure_ns(timing, || {
            let r = baseline();
            black_box(r);
            if parity { 0.0 } else { f64::NAN }
        })
    };
    let measure_opt = || {
        harness::measure_ns(timing, || {
            let r = optimized();
            black_box(r);
            0.0
        })
    };
    let (base, opt) = if reversed {
        let o = measure_opt();
        (measure_base(), o)
    } else {
        let b = measure_base();
        (b, measure_opt())
    };
    let diff = (base.2 - opt.2).abs();
    let row = ComparisonRow {
        id: "161_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt",
        description: "Strong shared unit-tape exhaustive versus invocation-local exact memoized compression/hedge grid; joint winner Hessian in both",
        baseline_median_ns: base.0,
        baseline_iqr_ns: base.1,
        sota_median_ns: opt.0,
        sota_iqr_ns: opt.1,
        speedup: base.0 / opt.0,
        max_abs_diff: diff,
        parity_diff: diff,
        parity_ok: parity && diff == 0.0,
        parity_tol: 0.0,
        category: "8".into(),
    };
    eprintln!(
        "161 prep={prep:?} paths={paths} steps={} F=5 candidates=3375 cells={}/{} feasible={} reversed={reversed}: baseline {:.6} ms (IQR {:.6}), optimized {:.6} ms (IQR {:.6}), {:.6}x parity_diff={diff} all_bits={parity}",
        times.len() - 1,
        a.local_set_evaluations,
        b.local_set_evaluations,
        a.feasible_points,
        base.0 / 1e6,
        base.1 / 1e6,
        opt.0 / 1e6,
        opt.1 / 1e6,
        row.speedup
    );
    row
}
fn bench161_class(ids: &[&str], weight: f64) -> ccb::CheckedSensitivityImModel {
    ccb::CheckedSensitivityImModel::new(
        ids.iter()
            .map(|id| ccb::SensitivityImFactor {
                id: (*id).into(),
                risk_weight: weight,
                concentration_threshold: Some(100.0),
            })
            .collect(),
        &(0..ids.len())
            .map(|i| {
                (0..ids.len())
                    .map(|j| if i == j { 1.0 } else { 0.1 })
                    .collect()
            })
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
