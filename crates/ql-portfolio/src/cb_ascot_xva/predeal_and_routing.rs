use super::*;

// Warm pre-deal work retains unit tapes; neither sizing nor routing invokes a pricer.
pub type RiskChannelStatus = NettingXvaDerivativeStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleGreekScope {
    FrozenSurrogatePathLaw,
    ParameterResponsiveFrozenActions,
}
#[derive(Clone, Debug)]
pub struct ConvertibleParameterResponsePatch<'a> {
    pub trade_id: &'a str,
    pub factor: NettingXvaRiskFactor,
    pub patch: &'a ccb::HybridCbCoefficientResponsePatch,
}
#[derive(Clone, Debug)]
pub(super) struct OwnedParameterResponse {
    pub(super) trade_id: String,
    pub(super) factor: NettingXvaRiskFactor,
    pub(super) lane: usize,
    pub(super) patch: ccb::HybridCbCoefficientResponsePatch,
}
pub struct ConvertibleGreekPreparation<'a> {
    pub equity_id: &'a str,
    pub issuer_id: &'a str,
    pub scope: ConvertibleGreekScope,
    pub responses: &'a [ConvertibleParameterResponsePatch<'a>],
}
pub struct IncrementalConvertibleCandidateSpec<'a> {
    pub trade: ConvertibleNettingSetTradeSpec<'a>,
    pub ascot_risk_patches: &'a [ConvertibleAscotRiskPatch<'a>],
    pub parameter_responses: &'a [ConvertibleParameterResponsePatch<'a>],
}
pub struct PreparedConvertibleXvaGreekCache<'c, 'p, 'a> {
    pub(super) base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    pub(super) data: MarginCache<MARGIN_LANES>,
    pub(super) scope: ConvertibleGreekScope,
    pub preparation_work: ConvertibleMarginWork,
    pub(super) equity_id: String,
    pub(super) issuer_id: String,
    pub(super) spot: f64,
}
pub struct PreparedIncrementalConvertibleTrade<'g> {
    pub(super) owner: &'g PreparedConvertibleNettingSetXva<'g>,
    pub(super) cache_identity: *const (),
    pub(super) trade_id: String,
    pub(super) unit_face: f64,
    pub(super) tape: std::sync::Arc<Vec<Vec<MarginNode<MARGIN_LANES>>>>,
    pub(super) binding: Option<ConvertibleNettingTradeBinding>,
    pub preparation_work: ConvertibleMarginWork,
    pub(super) response_sources: Vec<ParameterResponseSource>,
    pub(super) spot_second_supported: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleRiskChannel {
    pub derivative: Option<ConvertibleMarginRiskValues>,
    pub status: RiskChannelStatus,
}
impl ConvertibleRiskChannel {
    pub(super) fn unavailable() -> Self {
        Self {
            derivative: None,
            status: RiskChannelStatus::Unavailable,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct IncrementalConvertibleTradeXvaGreekReport {
    pub quote: IncrementalConvertibleTradeXvaReport,
    pub parameter_response_sources: Vec<ParameterResponseSource>,
    pub scope: ConvertibleGreekScope,
    pub equity_id: String,
    pub issuer_id: String,
    /// Cash per one initial spot unit / one absolute volatility unit.
    pub delta_s0: ConvertibleRiskChannel,
    pub vega_sigma0: ConvertibleRiskChannel,
    /// Cash per basis point of domestic rate / issuer hazard (not CDS spread).
    pub dv01_r0: ConvertibleRiskChannel,
    pub cs01_h0: ConvertibleRiskChannel,
    pub gamma_s0: ConvertibleRiskChannel,
    pub d_incremental_xva_dq: ConvertibleRiskChannel,
    pub d2_incremental_xva_dq2: ConvertibleRiskChannel,
    pub d2_incremental_xva_dq_ds0: ConvertibleRiskChannel,
    pub limits: Vec<ConvertiblePreDealLimitResult>,
}
pub(super) fn copy_margin_cache<const N: usize>(c: &MarginCache<N>) -> MarginCache<MARGIN_LANES> {
    let copy = |x: MarginDual<N>| {
        MarginDual::<MARGIN_LANES>::jet(x.val, |i| x.d.get(i).copied().unwrap_or(0.0), |_, _| 0.0)
    };
    MarginCache {
        config: c.config.clone(),
        risk: c.risk.clone(),
        laws: c.laws.clone(),
        slots: c.slots.clone(),
        supported: c.supported.clone(),
        tape: c
            .tape
            .iter()
            .map(|p| {
                p.iter()
                    .map(|n| MarginNode {
                        value: copy(n.value),
                        paid: copy(n.paid),
                        factors: n.factors.iter().map(|x| copy(*x)).collect(),
                        cash_second: n.cash_second.clone(),
                        factor_second: n.factor_second.clone(),
                        kink: n.kink,
                    })
                    .collect()
            })
            .collect(),
        path_results: c.path_results.iter().map(|p| p.map(copy)).collect(),
        report: c.report.clone(),
    }
}
pub(super) fn install_responses(
    cfg: &mut OwnedMarginConfig,
    risk: &NettingXvaRiskConfig,
    responses: &[ConvertibleParameterResponsePatch<'_>],
    allowed: &[&str],
) -> Result<(), AscotXvaError> {
    for r in responses {
        if r.patch.source == ParameterResponseSource::FrozenSurfaceMap {
            return Err(netting_input(
                "frozen maps cannot supply parameter responses",
            ));
        }
        let lane = risk
            .factors
            .iter()
            .position(|f| f == &r.factor)
            .ok_or(netting_input("response factor is not requested"))?;
        if !allowed.contains(&r.trade_id)
            || cfg.responses.iter().any(|p| {
                p.trade_id == r.trade_id
                    && p.lane == lane
                    && p.patch.horizon_time() == r.patch.horizon_time()
            })
        {
            return Err(netting_input("duplicate or unbound parameter response"));
        }
        cfg.responses.push(OwnedParameterResponse {
            trade_id: r.trade_id.into(),
            factor: r.factor.clone(),
            lane,
            patch: r.patch.clone(),
        });
    }
    Ok(())
}
pub(super) fn validate_response_coverage(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    trade: &ConvertibleNettingSetTradeSpec<'_>,
    cfg: &OwnedMarginConfig,
    risk: &NettingXvaRiskConfig,
) -> Result<(), AscotXvaError> {
    for response in cfg
        .responses
        .iter()
        .filter(|r| r.trade_id == trade.trade_id)
    {
        let time = response.patch.horizon_time();
        if time >= *trade.prepared.times().last().unwrap()
            || !owner.mark_indices.iter().any(|&i| owner.times[i] == time)
        {
            return Err(netting_input("response is outside the live mark grid"));
        }
        let rolled = resolve_rolled_contract(trade.prepared.contract(), time)?;
        if response.patch.event_state_key() != &rolled.event_state_key(&rolled.calendar) {
            return Err(netting_input("response legal-state identity mismatch"));
        }
    }
    for (lane, factor) in risk.factors.iter().enumerate() {
        let required = match factor {
            NettingXvaRiskFactor::EquityFlatVolatility { equity_id } => {
                equity_id == trade.equity_id
            }
            NettingXvaRiskFactor::IssuerParallelHazard { issuer_id } => {
                issuer_id == trade.issuer_id
            }
            NettingXvaRiskFactor::DomesticParallelZeroRate => true,
            _ => false,
        };
        if required {
            for &sim in &owner.mark_indices {
                let t = owner.times[sim];
                if t < *trade.prepared.times().last().unwrap()
                    && !cfg.responses.iter().any(|r| {
                        r.trade_id == trade.trade_id
                            && r.lane == lane
                            && r.patch.horizon_time() == t
                    })
                {
                    return Err(netting_input(
                        "parameter-responsive risk requires every live fixed-state response, including explicit zeros",
                    ));
                }
            }
        }
    }
    Ok(())
}
pub fn prepare_convertible_xva_greek_cache<'c, 'p, 'a>(
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    request: &ConvertibleGreekPreparation<'_>,
) -> Result<PreparedConvertibleXvaGreekCache<'c, 'p, 'a>, AscotXvaError> {
    prepare_greek_cache_impl(base, request, None)
}
pub(super) fn prepare_greek_cache_impl<'c, 'p, 'a>(
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    request: &ConvertibleGreekPreparation<'_>,
    cash: Option<&[ConvertibleSettlementCashTape<'_>]>,
) -> Result<PreparedConvertibleXvaGreekCache<'c, 'p, 'a>, AscotXvaError> {
    let owner = base.owner;
    let mut preparation_work = ConvertibleMarginWork::default();
    let equity = owner
        .trades
        .iter()
        .find(|t| t.equity_id == request.equity_id && t.issuer_id == request.issuer_id)
        .ok_or(netting_input(
            "unknown or inconsistent pre-deal equity/issuer",
        ))?;
    let mut data = match &base.data {
        MarginCacheData::Risk(c) => copy_margin_cache(c),
        MarginCacheData::ValueOnly(c) => copy_margin_cache(c),
    };
    if data.risk.scope != NettingXvaRiskScope::FrozenSurfacePathLaw
        || data.risk.include_removals
        || data.risk.include_trade_marginals
    {
        return Err(netting_input(
            "Greek cache requires frozen path-law risk without incumbent allocation lanes",
        ));
    }
    if request.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw
        && !request.responses.is_empty()
    {
        return Err(netting_input(
            "frozen-map scope cannot consume pricing responses",
        ));
    }
    install_responses(
        &mut data.config,
        &data.risk,
        request.responses,
        &owner.trades.iter().map(|t| t.trade_id).collect::<Vec<_>>(),
    )?;
    if cash.is_some() && data.config.state_fd_steps.is_some() {
        return Err(netting_input(
            "order-three preparation requires consistent analytic spatial jets",
        ));
    }
    data.config.order3 = cash.is_some();
    if let Some(cash) = cash {
        install_cash_tapes(owner, &owner.trades, &mut data.config, cash)?;
    }
    if request.scope == ConvertibleGreekScope::ParameterResponsiveFrozenActions {
        for t in &owner.trades {
            validate_response_coverage(owner, t, &data.config, &data.risk)?;
        }
    }
    if request.scope == ConvertibleGreekScope::ParameterResponsiveFrozenActions || cash.is_some() {
        data.tape = vec![
            vec![MarginNode::zero(data.config.mapping.len()); owner.mark_indices.len()];
            owner.paths.len()
        ];

        for (i, t) in owner.trades.iter().enumerate() {
            for (p, aggregate) in data.tape.iter_mut().enumerate() {
                let unit = owner.margin_unit_path(
                    &owner.trade_view(i),
                    p,
                    &owner.policy[i],
                    Some(&owner.actions[p][i]),
                    &data.config,
                    MarginPathRisk {
                        law: &data.laws[p],
                        slots: &data.slots,
                        work: &mut preparation_work,
                    },
                )?;
                for (a, u) in aggregate.iter_mut().zip(unit) {
                    a.add_scaled(
                        &u,
                        MarginDual::from_value(
                            t.signed_face_notional / t.prepared.contract().spec.spec.face_per_unit,
                        ),
                    );
                }
            }
        }
        let run = owner.run_margin(
            &data.tape,
            &data.config,
            &data.risk,
            &data.laws,
            &data.slots,
            false,
        )?;
        let mut report = (*data.report).clone();
        for (d, sensitivity) in report.sensitivities.iter_mut().enumerate() {
            if data.supported[d] {
                if run.kink {
                    sensitivity.status = RiskChannelStatus::AtKink;
                    report.xva_risk.sensitivities[d].status = RiskChannelStatus::AtKink;
                }
                sensitivity.derivative = Some(run.derivative(d));
                sensitivity.standard_error = run.se(Some(d));
                report.xva_risk.sensitivities[d].derivative = Some(run.derivative(d).xva);
                report.xva_risk.sensitivities[d].standard_error = run.se(Some(d)).map(|e| {
                    NettingXvaComponents::from_components([e[0], e[1], e[2], e[3], e[4], e[5]])
                });
            }
        }
        report.validate()?;
        data.report = std::sync::Arc::new(report);
        data.path_results = run.paths;
    }
    preparation_work.incumbent_queries =
        preparation_work.scalar_queries + preparation_work.value_gradient_hessian_queries;
    preparation_work.ledger_sweeps = usize::from(
        request.scope == ConvertibleGreekScope::ParameterResponsiveFrozenActions || cash.is_some(),
    );
    Ok(PreparedConvertibleXvaGreekCache {
        base,
        data,
        preparation_work,
        scope: request.scope,
        equity_id: request.equity_id.into(),
        issuer_id: request.issuer_id.into(),
        spot: equity.prepared.market().spot,
    })
}
impl PreparedConvertibleXvaGreekCache<'_, '_, '_> {
    pub fn scope(&self) -> ConvertibleGreekScope {
        self.scope
    }
    pub fn report(&self) -> &std::sync::Arc<ConvertibleNettingSetMarginRiskReport> {
        &self.data.report
    }
}
impl PreparedIncrementalConvertibleTrade<'_> {
    pub fn parameter_response_sources(&self) -> &[ParameterResponseSource] {
        &self.response_sources
    }
}
pub fn prepare_incremental_convertible_trade<'g>(
    cache: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    spec: &IncrementalConvertibleCandidateSpec<'_>,
) -> Result<PreparedIncrementalConvertibleTrade<'g>, AscotXvaError> {
    prepare_candidate_impl(cache, spec, None)
}
pub(super) fn prepare_candidate_impl<'g>(
    cache: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    spec: &IncrementalConvertibleCandidateSpec<'_>,
    cash: Option<&[ConvertibleSettlementCashTape<'_>]>,
) -> Result<PreparedIncrementalConvertibleTrade<'g>, AscotXvaError> {
    let mut local = cache.data.config.clone();
    if cache.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw
        && !spec.parameter_responses.is_empty()
    {
        return Err(netting_input(
            "frozen-map candidate cannot consume pricing responses",
        ));
    }
    // An identical incumbent candidate may reuse the incumbent responses, but never overwrite them.
    install_responses(
        &mut local,
        &cache.data.risk,
        spec.parameter_responses,
        &[spec.trade.trade_id],
    )?;
    if cache.scope == ConvertibleGreekScope::ParameterResponsiveFrozenActions {
        validate_response_coverage(cache.base.owner, &spec.trade, &local, &cache.data.risk)?;
    }
    if let Some(cash) = cash {
        if !local.order3 {
            return Err(netting_input(
                "order-three candidate requires order-three cache",
            ));
        }
        install_cash_tapes(
            cache.base.owner,
            std::slice::from_ref(&spec.trade),
            &mut local,
            cash,
        )?;
    }
    let (tape, work) = cache.base.owner.prepare_incremental_tape(
        &cache.data,
        &spec.trade,
        spec.ascot_risk_patches,
        &local,
    )?;
    let t = &spec.trade;
    Ok(PreparedIncrementalConvertibleTrade {
        owner: cache.base.owner,
        cache_identity: cache as *const _ as *const (),
        trade_id: t.trade_id.into(),
        unit_face: t.prepared.contract().spec.spec.face_per_unit,
        tape: std::sync::Arc::new(tape),
        binding: Some(t.binding(0.0)),
        preparation_work: work,
        spot_second_supported: !local
            .responses
            .iter()
            .any(|r| matches!(r.factor, NettingXvaRiskFactor::LogSpot { .. })),
        response_sources: local
            .responses
            .iter()
            .filter(|r| r.trade_id == t.trade_id)
            .map(|r| r.patch.source)
            .chain(
                local
                    .settlement_cash
                    .iter()
                    .filter(|c| c.binding.trade_id == t.trade_id)
                    .flat_map(|c| c.paths.iter().flatten())
                    .flat_map(|r| &r.parameter_tangents)
                    .map(|t| t.source),
            )
            .collect(),
    })
}
pub(super) fn check_prepared_candidate(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    face: f64,
) -> Result<(), AscotXvaError> {
    if !std::ptr::eq(cache.base.owner, candidate.owner)
        || candidate.cache_identity != cache as *const _ as *const ()
        || !face.is_finite()
        || !(face / candidate.unit_face).is_finite()
    {
        return Err(netting_input("candidate cache owner or face mismatch"));
    }
    Ok(())
}
pub(super) fn run_combined_predeal(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    legs: &[(&PreparedIncrementalConvertibleTrade<'_>, f64)],
) -> Result<MarginRun<MARGIN_LANES>, AscotXvaError> {
    let mut tape = cache.data.tape.clone();
    for &(candidate, face) in legs {
        check_prepared_candidate(cache, candidate, face)?;
        for (p, unit) in tape.iter_mut().zip(candidate.tape.iter()) {
            for (a, u) in p.iter_mut().zip(unit) {
                a.add_scaled(u, MarginDual::from_value(face / candidate.unit_face));
            }
        }
    }
    cache.base.owner.run_margin(
        &tape,
        &cache.data.config,
        &cache.data.risk,
        &cache.data.laws,
        &cache.data.slots,
        false,
    )
}
pub(super) fn canonical_channel(
    quote: &IncrementalConvertibleTradeXvaReport,
    factor: NettingXvaRiskFactor,
    scale: f64,
) -> ConvertibleRiskChannel {
    quote
        .sensitivities
        .iter()
        .find(|s| s.factor == factor)
        .map_or_else(ConvertibleRiskChannel::unavailable, |s| {
            ConvertibleRiskChannel {
                derivative: s.derivative.map(|v| v.scaled(scale)),
                status: s.status,
            }
        })
}
pub fn evaluate_incremental_convertible_trade_xva_with_greeks(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    signed_face: f64,
    limits: &[ConvertiblePreDealLimit],
) -> Result<IncrementalConvertibleTradeXvaGreekReport, AscotXvaError> {
    Ok(evaluate_greeks_impl(cache, candidate, signed_face, limits)?.0)
}
pub(super) fn evaluate_greeks_impl(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    signed_face: f64,
    limits: &[ConvertiblePreDealLimit],
) -> Result<(IncrementalConvertibleTradeXvaGreekReport, Option<[f64; 10]>), AscotXvaError> {
    let run = run_combined_predeal(cache, &[(candidate, signed_face)])?;
    let quote = cache.base.owner.incremental_margin_report(
        &cache.data,
        &run,
        &candidate.trade_id,
        signed_face,
        ConvertibleMarginWork {
            ledger_sweeps: 1,
            ..Default::default()
        },
    )?;
    let spot_factor = NettingXvaRiskFactor::LogSpot {
        equity_id: cache.equity_id.clone(),
    };
    let spot_lane = cache
        .data
        .risk
        .factors
        .iter()
        .position(|f| f == &spot_factor);
    // Lane 0 is market and lane 1 is face. Full IM gamma needs the order-three tape.
    let lift = |x: MarginDual<MARGIN_LANES>| {
        ql_ad::Dual2::<2>::jet(
            x.val,
            |i| {
                if i == 0 {
                    spot_lane.map_or(0.0, |d| x.d[d])
                } else {
                    0.0
                }
            },
            |_, _| 0.0,
        )
    };
    let mut second: Vec<Vec<LedgerNode<ql_ad::Dual2<2>>>> = cache
        .data
        .tape
        .iter()
        .map(|p| {
            p.iter()
                .map(|n| LedgerNode {
                    value: {
                        let mut v = lift(n.value);
                        v.d2[0][0] = spot_lane
                            .and_then(|d| n.cash_second.get(d))
                            .map_or(0.0, |x| x[0]);
                        v
                    },
                    paid: {
                        let mut v = lift(n.paid);
                        v.d2[0][0] = spot_lane
                            .and_then(|d| n.cash_second.get(d))
                            .map_or(0.0, |x| x[1]);
                        v
                    },
                    factors: n
                        .factors
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            let mut v = lift(*x);
                            v.d2[0][0] = spot_lane
                                .and_then(|d| n.factor_second.get(d))
                                .map_or(0.0, |f| f[i]);
                            v
                        })
                        .collect(),
                    cash_second: Vec::new(),
                    factor_second: Vec::new(),
                    kink: n.kink,
                })
                .collect()
        })
        .collect();
    let second_risk = NettingXvaRiskConfig {
        factors: vec![spot_factor.clone()],
        scope: cache.data.risk.scope,
        include_trade_marginals: false,
        include_removals: false,
    };
    let second_slots = vec![spot_lane.and_then(|d| cache.data.slots[d]), None];
    let gamma_available = (cache.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw
        || (cache.data.config.order3
            && !cache
                .data
                .config
                .responses
                .iter()
                .any(|r| Some(r.lane) == spot_lane)))
        && spot_lane.is_some_and(|d| cache.data.supported[d])
        && (cache.data.config.order3
            || cache
                .data
                .config
                .model
                .factors()
                .iter()
                .all(|f| f.risk_weight == 0.0)
            || (cache.data.config.posted.multiplier == 0.0
                && cache.data.config.received.multiplier == 0.0))
        && candidate.binding.is_some()
        && candidate.spot_second_supported;
    let gamma_base = if gamma_available {
        Some(cache.base.owner.run_margin(
            &second,
            &cache.data.config,
            &second_risk,
            &cache.data.laws,
            &second_slots,
            false,
        )?)
    } else {
        None
    };
    let weight = ql_ad::Dual2::<2>::variable(signed_face, 1) / candidate.unit_face;
    for (p, unit) in second.iter_mut().zip(candidate.tape.iter()) {
        for (a, u) in p.iter_mut().zip(unit) {
            a.add_scaled(
                &LedgerNode {
                    value: {
                        let mut v = lift(u.value);
                        v.d2[0][0] = spot_lane
                            .and_then(|d| u.cash_second.get(d))
                            .map_or(0.0, |x| x[0]);
                        v
                    },
                    paid: {
                        let mut v = lift(u.paid);
                        v.d2[0][0] = spot_lane
                            .and_then(|d| u.cash_second.get(d))
                            .map_or(0.0, |x| x[1]);
                        v
                    },
                    factors: u
                        .factors
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            let mut v = lift(*x);
                            v.d2[0][0] = spot_lane
                                .and_then(|d| u.factor_second.get(d))
                                .map_or(0.0, |f| f[i]);
                            v
                        })
                        .collect(),
                    cash_second: Vec::new(),
                    factor_second: Vec::new(),
                    kink: u.kink,
                },
                weight,
            );
        }
    }
    let second_run = cache.base.owner.run_margin(
        &second,
        &cache.data.config,
        &second_risk,
        &cache.data.laws,
        &second_slots,
        false,
    )?;
    let status = if second_run.kink {
        RiskChannelStatus::AtKink
    } else if cache.base.owner.config.csa.mta_receive > 0.0
        || cache.base.owner.config.csa.mta_post > 0.0
        || cache.data.config.posted.mta > 0.0
        || cache.data.config.received.mta > 0.0
    {
        RiskChannelStatus::BranchLocalMta
    } else {
        RiskChannelStatus::Smooth
    };
    let curvature = |i: usize, j: usize, denominator: f64| ConvertibleRiskChannel {
        derivative: Some(ConvertibleMarginRiskValues::from_array(
            std::array::from_fn(|k| {
                second_run
                    .paths
                    .iter()
                    .map(|p| p[k].d2[i][j] / denominator / second_run.paths.len() as f64)
                    .sum()
            }),
        )),
        status,
    };
    let mut result = IncrementalConvertibleTradeXvaGreekReport {
        delta_s0: canonical_channel(&quote, spot_factor, 1.0),
        vega_sigma0: canonical_channel(
            &quote,
            NettingXvaRiskFactor::EquityFlatVolatility {
                equity_id: cache.equity_id.clone(),
            },
            1.0,
        ),
        dv01_r0: canonical_channel(&quote, NettingXvaRiskFactor::DomesticParallelZeroRate, 1e-4),
        cs01_h0: canonical_channel(
            &quote,
            NettingXvaRiskFactor::IssuerParallelHazard {
                issuer_id: cache.issuer_id.clone(),
            },
            1e-4,
        ),
        gamma_s0: if let Some(base) = &gamma_base {
            ConvertibleRiskChannel {
                derivative: Some(ConvertibleMarginRiskValues::from_array(
                    std::array::from_fn(|i| {
                        second_run
                            .paths
                            .iter()
                            .zip(&base.paths)
                            .map(|(a, b)| {
                                (a[i].d2[0][0] - b[i].d2[0][0] - a[i].d1[0] + b[i].d1[0])
                                    / cache.spot
                                    / cache.spot
                                    / second_run.paths.len() as f64
                            })
                            .sum()
                    }),
                )),
                status: if base.kink {
                    RiskChannelStatus::AtKink
                } else {
                    status
                },
            }
        } else {
            ConvertibleRiskChannel::unavailable()
        },
        d_incremental_xva_dq: ConvertibleRiskChannel {
            derivative: Some(second_run.derivative(1)),
            status,
        },
        d2_incremental_xva_dq2: curvature(1, 1, 1.0),
        d2_incremental_xva_dq_ds0: if spot_lane.is_some_and(|d| cache.data.supported[d]) {
            curvature(0, 1, cache.spot)
        } else {
            ConvertibleRiskChannel::unavailable()
        },
        parameter_response_sources: if cache.scope == ConvertibleGreekScope::FrozenSurrogatePathLaw
        {
            vec![ParameterResponseSource::FrozenSurfaceMap]
        } else {
            cache
                .data
                .config
                .responses
                .iter()
                .map(|r| r.patch.source)
                .chain(
                    cache
                        .data
                        .config
                        .settlement_cash
                        .iter()
                        .flat_map(|c| c.paths.iter().flatten())
                        .flat_map(|r| &r.parameter_tangents)
                        .map(|t| t.source),
                )
                .chain(candidate.response_sources.iter().copied())
                .fold(Vec::new(), |mut v, s| {
                    if !v.contains(&s) {
                        v.push(s);
                    }
                    v
                })
        },
        scope: cache.scope,
        equity_id: cache.equity_id.clone(),
        issuer_id: cache.issuer_id.clone(),
        quote,
        limits: Vec::new(),
    };
    result.delta_s0.derivative = result.delta_s0.derivative.map(|d| d.divided(cache.spot));
    if [
        &result.delta_s0,
        &result.vega_sigma0,
        &result.dv01_r0,
        &result.cs01_h0,
        &result.gamma_s0,
        &result.d_incremental_xva_dq,
        &result.d2_incremental_xva_dq2,
        &result.d2_incremental_xva_dq_ds0,
    ]
    .iter()
    .any(|c| c.derivative.is_some_and(|d| !d.valid()))
    {
        return Err(AscotXvaError::Numerical(
            "pre-deal Greek unit conversion overflow",
        ));
    }
    result.quote.work.ledger_sweeps += 1 + usize::from(gamma_available);
    result.limits = evaluate_predeal_limits(cache, &result.quote, limits)?;
    let gamma_se = gamma_base.as_ref().and_then(|base| {
        paired_margin_se(
            &second_run
                .paths
                .iter()
                .zip(&base.paths)
                .map(|(a, b)| {
                    std::array::from_fn(|i| {
                        (a[i].d2[0][0] - b[i].d2[0][0] - a[i].d1[0] + b[i].d1[0])
                            / cache.spot
                            / cache.spot
                    })
                })
                .collect::<Vec<_>>(),
        )
    });
    Ok((result, gamma_se))
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertiblePreDealMetric {
    TotalXvaCost,
    MarketRisk {
        factor: NettingXvaRiskFactor,
        scale: f64,
    },
    PostedIm {
        native_node: usize,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertiblePreDealView {
    Augmented,
    Incremental,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealLimit {
    pub id: String,
    pub metric: ConvertiblePreDealMetric,
    pub view: ConvertiblePreDealView,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertiblePreDealLimitStatus {
    Satisfied,
    Breached,
    Unavailable,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealLimitResult {
    pub id: String,
    pub baseline: Option<f64>,
    pub augmented: Option<f64>,
    pub incremental: Option<f64>,
    pub lower_slack: Option<f64>,
    pub upper_slack: Option<f64>,
    pub status: ConvertiblePreDealLimitStatus,
}
impl ConvertiblePreDealLimitResult {
    pub(super) fn valid(&self) -> bool {
        if self.id.trim().is_empty()
            || [
                self.baseline,
                self.augmented,
                self.incremental,
                self.lower_slack,
                self.upper_slack,
            ]
            .into_iter()
            .flatten()
            .any(|x| !x.is_finite())
            || self
                .baseline
                .zip(self.incremental)
                .zip(self.augmented)
                .is_some_and(|((b, d), a)| !netting_identity(a, &[b, d]))
        {
            return false;
        }
        let has_value = self.augmented.is_some() && self.incremental.is_some();
        let has_bound = self.lower_slack.is_some() || self.upper_slack.is_some();
        let breach = self
            .lower_slack
            .into_iter()
            .chain(self.upper_slack)
            .any(|s| s < 0.0);
        match self.status {
            ConvertiblePreDealLimitStatus::Unavailable => !has_value && !has_bound,
            ConvertiblePreDealLimitStatus::Satisfied => has_value && has_bound && !breach,
            ConvertiblePreDealLimitStatus::Breached => has_value && has_bound && breach,
        }
    }
}
pub(super) fn validate_predeal_limit_inputs(
    limits: &[ConvertiblePreDealLimit],
) -> Result<(), AscotXvaError> {
    let mut ids = std::collections::BTreeSet::new();
    for l in limits {
        if l.id.trim().is_empty()
            || !ids.insert(&l.id)
            || l.lower.into_iter().chain(l.upper).any(|x| !x.is_finite())
            || (l.lower.is_none() && l.upper.is_none())
            || l.lower.zip(l.upper).is_some_and(|(a, b)| a > b)
            || matches!(l.metric, ConvertiblePreDealMetric::MarketRisk {scale,..} if !scale.is_finite())
        {
            return Err(netting_input("invalid pre-deal limit"));
        }
    }
    Ok(())
}
pub(super) fn evaluate_predeal_limits(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    quote: &IncrementalConvertibleTradeXvaReport,
    limits: &[ConvertiblePreDealLimit],
) -> Result<Vec<ConvertiblePreDealLimitResult>, AscotXvaError> {
    validate_predeal_limit_inputs(limits)?;
    limits
        .iter()
        .map(|l| {
            let (base, increment) = match &l.metric {
                ConvertiblePreDealMetric::TotalXvaCost => (
                    Some(quote.base.total_cost),
                    Some(quote.incremental.total_cost()),
                ),
                ConvertiblePreDealMetric::PostedIm { native_node: i } => (
                    quote.base.expected_posted_im.get(*i).copied(),
                    quote.expected_posted_im_change.get(*i).copied(),
                ),
                ConvertiblePreDealMetric::MarketRisk { factor, scale } => {
                    let d = cache.data.risk.factors.iter().position(|f| f == factor);
                    let ordinary = |s: &ConvertibleMarginSensitivity| {
                        (s.status != RiskChannelStatus::AtKink)
                            .then_some(s.derivative)
                            .flatten()
                    };
                    (
                        d.and_then(|d| ordinary(&quote.base.sensitivities[d]))
                            .map(|v| v.total_cost() * scale),
                        d.and_then(|d| ordinary(&quote.sensitivities[d]))
                            .map(|v| v.total_cost() * scale),
                    )
                }
            };
            let augmented = base.zip(increment).map(|(a, b)| a + b);
            let value = if l.view == ConvertiblePreDealView::Augmented {
                augmented
            } else {
                increment
            };
            if value.is_some_and(|x| !x.is_finite()) {
                return Err(netting_input("limit value overflow"));
            }
            let lower_slack = value.zip(l.lower).map(|(v, b)| v - b);
            let upper_slack = value.zip(l.upper).map(|(v, b)| b - v);
            if lower_slack
                .into_iter()
                .chain(upper_slack)
                .any(|s| !s.is_finite())
            {
                return Err(netting_input("limit slack overflow"));
            }
            Ok(ConvertiblePreDealLimitResult {
                id: l.id.clone(),
                baseline: base,
                augmented,
                incremental: increment,
                lower_slack,
                upper_slack,
                status: if value.is_none() {
                    ConvertiblePreDealLimitStatus::Unavailable
                } else if lower_slack.into_iter().chain(upper_slack).any(|s| s < 0.0) {
                    ConvertiblePreDealLimitStatus::Breached
                } else {
                    ConvertiblePreDealLimitStatus::Satisfied
                },
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleXvaHedgeInstrument {
    UnderlyingEquityForward,
    InterestRateSwap,
    CreditDefaultSwap,
}
/// Actual unit claims on the cache's path/mark grid, not a vector of constant Greeks.
#[derive(Clone, Debug)]
pub struct ConvertibleHedgeExposureNode {
    pub value: f64,
    pub discounted_paid_cash: f64,
    pub factor_sensitivities: Vec<f64>,
    pub value_derivatives: Vec<f64>,
    pub paid_cash_derivatives: Vec<f64>,
    /// Factor-major, then the cache's requested market direction order.
    pub sensitivity_derivatives: Vec<Vec<f64>>,
}
impl PreparedConvertibleXvaGreekCache<'_, '_, '_> {
    pub fn simulation_times(&self) -> &[f64] {
        &self.base.owner.times
    }
    pub fn mark_indices(&self) -> &[usize] {
        &self.base.owner.mark_indices
    }
    pub fn scenario_paths(&self) -> &[Vec<ccb::HybridCbJointPoint>] {
        &self.base.owner.paths
    }
    pub fn risk_factors(&self) -> &[NettingXvaRiskFactor] {
        &self.data.risk.factors
    }
}
pub fn prepare_incremental_convertible_xva_hedge<'g>(
    cache: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    id: &str,
    instrument: ConvertibleXvaHedgeInstrument,
    unit_face: f64,
    nodes: &[Vec<ConvertibleHedgeExposureNode>],
) -> Result<PreparedIncrementalConvertibleTrade<'g>, AscotXvaError> {
    if id.trim().is_empty()
        || !unit_face.is_finite()
        || unit_face <= 0.0
        || nodes.len() != cache.data.tape.len()
    {
        return Err(netting_input("invalid hedge unit claim"));
    }
    let nf = cache.data.config.mapping.len();
    let nd = cache.data.risk.factors.len();
    let dual = |v: f64, d: &[f64]| {
        MarginDual::<MARGIN_LANES>::jet(v, |i| d.get(i).copied().unwrap_or(0.0), |_, _| 0.0)
    };
    let tape = nodes
        .iter()
        .map(|p| {
            if p.len() != cache.base.owner.mark_indices.len() {
                return Err(netting_input("hedge mark grid mismatch"));
            }
            p.iter()
                .map(|n| {
                    if n.factor_sensitivities.len() != nf
                        || n.sensitivity_derivatives.len() != nf
                        || n.value_derivatives.len() != nd
                        || n.paid_cash_derivatives.len() != nd
                        || n.sensitivity_derivatives.iter().any(|v| v.len() != nd)
                        || [n.value, n.discounted_paid_cash]
                            .iter()
                            .chain(&n.factor_sensitivities)
                            .chain(&n.value_derivatives)
                            .chain(&n.paid_cash_derivatives)
                            .chain(n.sensitivity_derivatives.iter().flatten())
                            .any(|x| !x.is_finite())
                    {
                        return Err(netting_input("invalid hedge exposure/risk tape"));
                    }
                    Ok(MarginNode {
                        value: dual(n.value, &n.value_derivatives),
                        paid: dual(n.discounted_paid_cash, &n.paid_cash_derivatives),
                        factors: n
                            .factor_sensitivities
                            .iter()
                            .zip(&n.sensitivity_derivatives)
                            .map(|(&v, d)| dual(v, d))
                            .collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: false,
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PreparedIncrementalConvertibleTrade {
        owner: cache.base.owner,
        cache_identity: cache as *const _ as *const (),
        trade_id: format!("{instrument:?}:{id}"),
        unit_face,
        tape: std::sync::Arc::new(tape),
        binding: None,
        preparation_work: Default::default(),
        response_sources: Vec::new(),
        spot_second_supported: false,
    })
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IncrementalXvaHedgeGridConfig {
    pub min_lots: i64,
    pub max_lots: i64,
    pub face_per_lot: f64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvertibleHedgeExecutionCost {
    pub fixed: f64,
    /// Signed cash per face, net of the theoretical clean PV.
    pub net_clean_cash_per_face: f64,
    pub half_spread: f64,
    pub impact: f64,
}
impl ConvertibleHedgeExecutionCost {
    pub(super) fn validate(self) -> bool {
        [self.fixed, self.half_spread, self.impact]
            .into_iter()
            .all(nonnegative)
            && self.net_clean_cash_per_face.is_finite()
    }
    pub(super) fn at(self, face: f64) -> f64 {
        if face == 0.0 {
            0.0
        } else {
            self.fixed
                + self.net_clean_cash_per_face * face
                + self.half_spread * face.abs()
                + 0.5 * self.impact * face * face
        }
    }
}
pub struct ConvertibleHedgeGridLeg<'a, 'g> {
    pub hedge: &'a PreparedIncrementalConvertibleTrade<'g>,
    pub grid: IncrementalXvaHedgeGridConfig,
    pub execution: ConvertibleHedgeExecutionCost,
}
pub struct ConvertibleHedgeSizingRequest<'a, 'g> {
    pub fixed_trades: &'a [(&'a PreparedIncrementalConvertibleTrade<'g>, f64)],
    pub hedges: &'a [ConvertibleHedgeGridLeg<'a, 'g>],
    pub limits: &'a [ConvertiblePreDealLimit],
    pub max_evaluations: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HedgeSearchStatus {
    GlobalGridOptimum,
    BudgetLimitedBestFound,
    InfeasibleGrid,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCombinedPreDealReport {
    pub base: std::sync::Arc<ConvertibleNettingSetMarginRiskReport>,
    pub signed_movements: Vec<(String, f64)>,
    pub augmented: ConvertibleMarginRiskValues,
    pub incremental: ConvertibleMarginRiskValues,
    pub sensitivities: Vec<ConvertibleMarginSensitivity>,
    pub expected_posted_im_change: Vec<f64>,
    pub expected_received_im_change: Vec<f64>,
    pub expected_capital_change: Vec<f64>,
    pub expected_exposure_change: Vec<f64>,
    pub expected_negative_exposure_change: Vec<f64>,
    pub standard_error: Option<[f64; 10]>,
    pub limits: Vec<ConvertiblePreDealLimitResult>,
}
pub(super) fn combined_report(
    q: IncrementalConvertibleTradeXvaReport,
    legs: &[(&PreparedIncrementalConvertibleTrade<'_>, f64)],
    limits: Vec<ConvertiblePreDealLimitResult>,
) -> ConvertibleCombinedPreDealReport {
    ConvertibleCombinedPreDealReport {
        base: q.base,
        signed_movements: legs.iter().map(|(c, f)| (c.trade_id.clone(), *f)).collect(),
        augmented: q.augmented,
        incremental: q.incremental,
        sensitivities: q.sensitivities,
        expected_posted_im_change: q.expected_posted_im_change,
        expected_received_im_change: q.expected_received_im_change,
        expected_capital_change: q.expected_capital_change,
        expected_exposure_change: q.expected_exposure_change,
        expected_negative_exposure_change: q.expected_negative_exposure_change,
        standard_error: q.standard_error,
        limits,
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleHedgeSizingReport {
    pub status: HedgeSearchStatus,
    pub selected_lots: Option<Vec<i64>>,
    pub combined: Option<ConvertibleCombinedPreDealReport>,
    pub execution_cost: Option<f64>,
    pub objective: Option<f64>,
    pub evaluated_points: usize,
    pub feasible_points: usize,
    pub work: ConvertibleMarginWork,
}
pub fn solve_incremental_convertible_xva_hedge_sizing(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    request: &ConvertibleHedgeSizingRequest<'_, '_>,
) -> Result<ConvertibleHedgeSizingReport, AscotXvaError> {
    if request.hedges.is_empty() || request.hedges.len() > 8 || request.max_evaluations == 0 {
        return Err(netting_input("invalid bounded hedge search"));
    }
    validate_predeal_limit_inputs(request.limits)?;
    let mut counts = Vec::new();
    let mut total = 1usize;
    let mut ids = std::collections::BTreeSet::new();
    for h in request.hedges {
        let count = h
            .grid
            .max_lots
            .checked_sub(h.grid.min_lots)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or(netting_input("invalid/overflowed lot range"))?;
        if !h.grid.face_per_lot.is_finite()
            || h.grid.face_per_lot <= 0.0
            || !h.execution.validate()
            || !ids.insert(&h.hedge.trade_id)
            || h.grid
                .min_lots
                .unsigned_abs()
                .max(h.grid.max_lots.unsigned_abs())
                > (1u64 << 53)
        {
            return Err(netting_input(
                "invalid hedge grid, identity or execution costs",
            ));
        }
        for lot in [h.grid.min_lots, h.grid.max_lots] {
            let face = lot as f64 * h.grid.face_per_lot;
            check_prepared_candidate(cache, h.hedge, face)?;
            if !h.execution.at(face).is_finite() {
                return Err(netting_input("hedge execution cost overflow"));
            }
        }
        counts.push(count);
        total = total
            .checked_mul(count)
            .ok_or(netting_input("hedge grid size overflow"))?;
    }
    let mut result = ConvertibleHedgeSizingReport {
        status: HedgeSearchStatus::BudgetLimitedBestFound,
        selected_lots: None,
        combined: None,
        execution_cost: None,
        objective: None,
        evaluated_points: 0,
        feasible_points: 0,
        work: Default::default(),
    };
    let mut best_size = f64::INFINITY;
    for index in 0..total.min(request.max_evaluations) {
        let mut index = index;
        let lots: Vec<_> = request
            .hedges
            .iter()
            .zip(&counts)
            .map(|(h, &n)| {
                let lot = h.grid.min_lots + (index % n) as i64;
                index /= n;
                lot
            })
            .collect();
        let mut legs = request.fixed_trades.to_vec();
        let mut fee = 0.0;
        let mut size = 0.0;
        for (h, &lot) in request.hedges.iter().zip(&lots) {
            let face = lot as f64 * h.grid.face_per_lot;
            legs.push((h.hedge, face));
            fee += h.execution.at(face);
            size += face.abs();
        }
        let run = run_combined_predeal(cache, &legs)?;
        let quote = cache.base.owner.incremental_margin_report(
            &cache.data,
            &run,
            "combined",
            0.0,
            Default::default(),
        )?;
        let limits = evaluate_predeal_limits(cache, &quote, request.limits)?;
        result.evaluated_points += 1;
        if limits
            .iter()
            .any(|l| l.status != ConvertiblePreDealLimitStatus::Satisfied)
        {
            continue;
        }
        result.feasible_points += 1;
        let objective = quote.incremental.total_cost() + fee;
        if !objective.is_finite() || !size.is_finite() {
            return Err(netting_input("hedge objective overflow"));
        }
        let better = result.objective.is_none_or(|b| {
            objective
                .total_cmp(&b)
                .then(size.total_cmp(&best_size))
                .then(lots.cmp(result.selected_lots.as_ref().unwrap()))
                .is_lt()
        });
        if better {
            best_size = size;
            result.objective = Some(objective);
            result.execution_cost = Some(fee);
            result.selected_lots = Some(lots);
            result.combined = Some(combined_report(quote, &legs, limits));
        }
    }
    result.work.ledger_sweeps = result.evaluated_points;
    if result.evaluated_points == total {
        result.status = if result.combined.is_some() {
            HedgeSearchStatus::GlobalGridOptimum
        } else {
            HedgeSearchStatus::InfeasibleGrid
        };
    }
    Ok(result)
}

// Exact sorting first, then anchored (not transitively chained) ulp clusters.
// Native call representatives win; aliases retain every original observation.
pub(super) fn cluster_times(
    mut times: Vec<f64>,
    native: &[f64],
) -> (Vec<f64>, std::collections::BTreeMap<u64, usize>) {
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| a.to_bits() == b.to_bits());
    let mut canonical = Vec::new();
    let mut aliases = std::collections::BTreeMap::new();
    let mut start = 0;
    while start < times.len() {
        let anchor = times[start];
        let mut end = start + 1;
        while end < times.len() && same_timestamp(anchor, times[end]) {
            end += 1;
        }
        let representative = times[start..end]
            .iter()
            .copied()
            .find(|t| native.iter().any(|n| n.to_bits() == t.to_bits()))
            .unwrap_or(anchor);
        for t in &times[start..end] {
            aliases.insert(t.to_bits(), canonical.len());
        }
        canonical.push(representative);
        start = end;
    }
    (canonical, aliases)
}
pub(super) fn same_timestamp(a: f64, b: f64) -> bool {
    (a - b).abs() <= 4.0 * f64::EPSILON * (1.0 + a.abs().max(b.abs()))
}

/// Owns prepared legal books on one market/issuer realization. Reporting indices
/// remain native: another set's dates never cause a VM or IM call.
pub struct PreparedConvertibleXvaRoutingUniverse<'a> {
    pub(super) sets: Vec<PreparedConvertibleNettingSetXva<'a>>,
    pub generated_paths: usize,
    pub(super) time_aliases: std::collections::BTreeMap<u64, usize>,
}
impl<'a> PreparedConvertibleXvaRoutingUniverse<'a> {
    pub fn new(sets: Vec<PreparedConvertibleNettingSetXva<'a>>) -> Result<Self, AscotXvaError> {
        Self::with_observations(sets, &[])
    }
    pub(super) fn with_observations(
        mut sets: Vec<PreparedConvertibleNettingSetXva<'a>>,
        observations: &[f64],
    ) -> Result<Self, AscotXvaError> {
        use std::collections::{BTreeMap, BTreeSet};
        let first = sets
            .first()
            .ok_or(netting_input("empty routing universe"))?;
        let seed = first.config.seed;
        let training_paths = first.config.training_paths;
        let evaluation_paths = first.config.evaluation_paths;
        let own = first.config.csa.own_entity_id;
        let own_hazard = first.config.factors.own_hazard_rate;
        let currency = first.config.csa.currency;
        let rate_loadings = first.config.factors.rate_loadings.clone();
        let mut ids = BTreeSet::new();
        let mut issuers: BTreeMap<&str, (&PreparedHybridCbModel, Vec<f64>)> = BTreeMap::new();
        let mut equities: BTreeMap<&str, (&PreparedHybridCbModel, &str, Vec<f64>)> =
            BTreeMap::new();
        let mut cps = BTreeMap::new();
        let mut times = Vec::new();
        let mut marks = Vec::new();
        for set in &sets {
            let f = set.config.factors;
            if !ids.insert(set.config.csa.netting_set_id)
                || set.config.seed != seed
                || set.config.training_paths != training_paths
                || set.config.evaluation_paths != evaluation_paths
                || set.config.csa.currency != currency
                || set.config.csa.own_entity_id != own
                || f.own_hazard_rate != own_hazard
                || f.rate_loadings != rate_loadings
            {
                return Err(netting_input(
                    "incompatible routing identities, scenario budget or domestic factors",
                ));
            }
            let cp = ccb::HybridCbJointCounterparty {
                base_hazard: f.counterparty_base_hazard,
                mean_reversion: f.counterparty_mean_reversion,
                log_volatility: f.counterparty_log_volatility,
                loadings: f.counterparty_loadings.clone(),
            };
            if let Some(old) = cps.insert(set.config.csa.counterparty_id, cp.clone())
                && (old.base_hazard != cp.base_hazard
                    || old.mean_reversion != cp.mean_reversion
                    || old.log_volatility != cp.log_volatility
                    || old.loadings != cp.loadings)
            {
                return Err(netting_input("contradictory named counterparty laws"));
            }
            times.extend_from_slice(&set.times);
            marks.extend(set.mark_indices.iter().map(|&i| set.times[i]));
            for t in &set.trades {
                let p = t.prepared;
                let il = f.issuer_loadings[t.issuer_id].clone();
                if let Some((old, loading)) = issuers.get(t.issuer_id) {
                    p.validate_issuer_compatibility(old)?;
                    if *loading != il {
                        return Err(netting_input("contradictory shared issuer loadings"));
                    }
                }
                if issuers.get(t.issuer_id).is_none_or(
                    |(old, _): &(&PreparedHybridCbModel, Vec<f64>)| {
                        old.times().last() < p.times().last()
                    },
                ) {
                    issuers.insert(t.issuer_id, (p, il));
                }
                let el = f.equity_loadings[t.equity_id].clone();
                if let Some((old, issuer, loading)) = equities.get(t.equity_id) {
                    let old: &&PreparedHybridCbModel = old;
                    if *issuer != t.issuer_id
                        || *loading != el
                        || old.market() != p.market()
                        || old.model() != p.model()
                        || old.steps_per_year() != p.steps_per_year()
                    {
                        return Err(netting_input("contradictory shared equity/issuer law"));
                    }
                }
                if equities.get(t.equity_id).is_none_or(
                    |(old, _, _): &(&PreparedHybridCbModel, &str, Vec<f64>)| {
                        old.times().last() < p.times().last()
                    },
                ) {
                    equities.insert(t.equity_id, (p, t.issuer_id, el));
                }
            }
        }
        if issuers.keys().any(|id| cps.contains_key(id) || *id == own) {
            return Err(netting_input("issuer/CP/own overlap is not admitted"));
        }
        times.extend_from_slice(observations);
        let native: Vec<_> = sets
            .iter()
            .flat_map(|s| s.config.horizon_times.iter().copied())
            .collect();
        let (times, time_aliases) = cluster_times(times, &native);
        marks.sort_by(f64::total_cmp);
        marks.dedup();
        if (training_paths + evaluation_paths)
            .checked_mul(times.len())
            .and_then(|n| n.checked_mul(sets.len()))
            .is_none_or(|n| n > 4_000_000)
        {
            return Err(netting_input("routing scenario workspace bound exceeded"));
        }
        let issuer_ids: Vec<_> = issuers.keys().copied().collect();
        let equity_ids: Vec<_> = equities.keys().copied().collect();
        let cp_ids: Vec<_> = cps.keys().copied().collect();
        let sampler = ccb::HybridCbJointSampler::new_routing(
            &times,
            &rate_loadings,
            issuers
                .values()
                .map(|(p, l)| ccb::HybridCbJointIssuer {
                    prepared: p,
                    loadings: l.clone(),
                })
                .collect(),
            equities
                .values()
                .map(|(p, i, l)| ccb::HybridCbJointEquity {
                    prepared: p,
                    issuer_index: issuer_ids.binary_search(i).unwrap(),
                    loadings: l.clone(),
                })
                .collect(),
            cps.values().cloned().collect(),
            seed,
        )?;
        let training = (0..training_paths)
            .map(|p| sampler.sample_path(seed ^ 0x5452_4149_4e49_4e47, p))
            .collect::<Result<Vec<_>, _>>()?;
        let evaluation = (0..evaluation_paths)
            .map(|p| {
                sampler.sample_path_with_tangents(
                    seed ^ 0x4556_414c_5541_5445,
                    p,
                    &[ccb::HybridCbRiskDirection::CounterpartyBaseHazard],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        for set in &mut sets {
            // Scheduled ASCOT exercise geometry cannot be silently enlarged by routing.
            if set
                .trades
                .iter()
                .any(|t| matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. }))
                && marks
                    .iter()
                    .any(|t| !set.mark_indices.iter().any(|&i| set.times[i] == *t))
            {
                return Err(netting_input(
                    "routing live ASCOT requires a common explicit exercise/strike grid",
                ));
            }
            let cp = cp_ids
                .binary_search(&set.config.csa.counterparty_id)
                .unwrap();
            set.sampler = sampler.for_counterparty(cp)?;
            set.times = times.clone();
            set.mark_indices = marks.iter().map(|t| time_aliases[&t.to_bits()]).collect();
            set.report_indices = set
                .config
                .horizon_times
                .iter()
                .map(|t| marks.binary_search_by(|x| x.total_cmp(t)).unwrap())
                .collect();
            set.equity_indices = set
                .trades
                .iter()
                .map(|t| equity_ids.binary_search(&t.equity_id).unwrap())
                .collect();
            set.issuer_indices = set
                .trades
                .iter()
                .map(|t| issuer_ids.binary_search(&t.issuer_id).unwrap())
                .collect();
            set.contexts = set
                .trades
                .iter()
                .map(|t| {
                    resolve_trade_mark_contexts(
                        t,
                        &marks,
                        Some("routing union lacks a live pricing slice"),
                        false,
                        "routing legal-state mismatch",
                        None,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let select = |path: &[ccb::HybridCbJointPoint]| {
                path.iter()
                    .map(|p| {
                        let mut p = p.clone();
                        p.counterparty_hazard_integral = p.counterparty_hazard_integrals[cp];
                        p
                    })
                    .collect()
            };
            set.training_outer = training.iter().map(|p| select(p)).collect();
            set.paths = evaluation.iter().map(|p| select(&p.points)).collect();
            set.cp_path_tangents = evaluation
                .iter()
                .map(|p| {
                    p.tangents
                        .iter()
                        .map(|n| n[0].counterparty_hazard_integrals[cp])
                        .collect()
                })
                .collect();
            set.policy = vec![vec![AscotBasis::zeros(); marks.len()]; set.trades.len()];
            set.policy_identified = vec![vec![[false; 3]; marks.len()]; set.trades.len()];
            for i in 0..set.trades.len() {
                if matches!(
                    set.trades[i].payoff,
                    ConvertibleExposurePayoff::Ascot { .. }
                ) {
                    let rows = set
                        .training_outer
                        .iter()
                        .enumerate()
                        .map(|(p, outer)| {
                            set.trade_path(
                                outer,
                                i,
                                p,
                                set.config.mark_mode,
                                NettingPolicySelection {
                                    policy: None,
                                    frozen: None,
                                },
                                &mut NettingQueries::default(),
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    (set.policy[i], set.policy_identified[i]) = fit_netting_policy(&rows)?;
                }
            }
            set.actions = set
                .paths
                .iter()
                .enumerate()
                .map(|(p, outer)| {
                    (0..set.trades.len())
                        .map(|i| {
                            Ok(set
                                .trade_path(
                                    outer,
                                    i,
                                    p,
                                    set.config.mark_mode,
                                    NettingPolicySelection {
                                        policy: Some(&set.policy[i]),
                                        frozen: None,
                                    },
                                    &mut NettingQueries::default(),
                                )?
                                .iter()
                                .map(|n| n.action)
                                .collect())
                        })
                        .collect::<Result<Vec<_>, AscotXvaError>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
        }
        Ok(Self {
            sets,
            generated_paths: training_paths + evaluation_paths,
            time_aliases,
        })
    }
    pub fn sets(&self) -> &[PreparedConvertibleNettingSetXva<'a>] {
        &self.sets
    }
}

pub struct PreparedConvertibleXvaRoutingCache<'u, 'c, 'p, 'a> {
    pub(super) universe: &'u PreparedConvertibleXvaRoutingUniverse<'a>,
    pub(super) nodes: &'u [PreparedConvertibleXvaGreekCache<'c, 'p, 'a>],
}
impl<'u, 'c, 'p, 'a> PreparedConvertibleXvaRoutingCache<'u, 'c, 'p, 'a> {
    pub fn new(
        universe: &'u PreparedConvertibleXvaRoutingUniverse<'a>,
        nodes: &'u [PreparedConvertibleXvaGreekCache<'c, 'p, 'a>],
    ) -> Result<Self, AscotXvaError> {
        if nodes.len() != universe.sets.len() || nodes.is_empty() {
            return Err(netting_input("routing cache count mismatch"));
        }
        for (node, owner) in nodes.iter().zip(&universe.sets) {
            if !std::ptr::eq(node.base.owner, owner)
                || node.scope != nodes[0].scope
                || node.data.risk.factors != nodes[0].data.risk.factors
                || node.data.config.mapping != nodes[0].data.config.mapping
            {
                return Err(netting_input(
                    "routing caches require shared ordered factor/Greek scope and universe ownership",
                ));
            }
        }
        Ok(Self { universe, nodes })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealRoute {
    pub route_id: String,
    pub destination: usize,
    /// Source set and incumbent trade ID. None is a new deal.
    pub source: Option<(usize, String)>,
    pub signed_face: f64,
    pub execution_fee: f64,
}
pub struct ConvertibleAuctionCandidate<'a> {
    pub candidate_id: &'a str,
    pub rfq_group: &'a str,
    pub spec: IncrementalConvertibleCandidateSpec<'a>,
    pub routes: &'a [ConvertiblePreDealRoute],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleAuctionMode {
    IndependentQuotes,
    BestSingle,
    BestBundle,
}
pub struct ConvertibleAuctionRequest<'a> {
    pub mode: ConvertibleAuctionMode,
    pub required_groups: &'a [String],
    pub max_selected: usize,
    pub max_evaluations: usize,
    /// One native-node limit list per set; global profile index-zipping is not admitted.
    pub limits: &'a [Vec<ConvertiblePreDealLimit>],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleRoutingSearchStatus {
    IndependentQuotes,
    GlobalGridOptimum,
    BudgetLimitedBestFound,
    InfeasibleGrid,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealRouteQuote {
    pub trade_binding: ConvertibleNettingTradeBinding,
    pub candidate_id: String,
    pub rfq_group: String,
    pub route: ConvertiblePreDealRoute,
    pub report: Option<ConvertibleRoutingBundleReport>,
    pub rejection: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConvertibleRoutingRiskFactor {
    SharedMarket(NettingXvaRiskFactor),
    CounterpartyHazard(String),
    OwnHazard(String),
    NettingSet {
        netting_set_id: String,
        factor: NettingXvaRiskFactor,
    },
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleRoutingSensitivity {
    pub factor: ConvertibleRoutingRiskFactor,
    pub derivative: Option<ConvertibleMarginRiskValues>,
    pub standard_error: Option<[f64; 10]>,
    pub status: RiskChannelStatus,
}
pub(super) fn routing_risk_factor(
    f: &NettingXvaRiskFactor,
    base: &ConvertibleNettingSetMarginRiskReport,
) -> ConvertibleRoutingRiskFactor {
    use NettingXvaRiskFactor as F;
    match f {
        F::CounterpartyBaseHazard => ConvertibleRoutingRiskFactor::CounterpartyHazard(
            base.xva_risk.base.counterparty_id.clone(),
        ),
        F::OwnHazardRate => {
            ConvertibleRoutingRiskFactor::OwnHazard(base.xva_risk.base.own_entity_id.clone())
        }
        F::BorrowFundingSpread | F::LendFundingSpread | F::ImFundingSpread | F::CapitalCostRate => {
            ConvertibleRoutingRiskFactor::NettingSet {
                netting_set_id: base.xva_risk.base.netting_set_id.clone(),
                factor: f.clone(),
            }
        }
        _ => ConvertibleRoutingRiskFactor::SharedMarket(f.clone()),
    }
}
pub(super) fn merge_risk_status(a: RiskChannelStatus, b: RiskChannelStatus) -> RiskChannelStatus {
    let rank = |s| match s {
        RiskChannelStatus::Smooth => 0,
        RiskChannelStatus::OneSided => 1,
        RiskChannelStatus::BranchLocalMta => 2,
        RiskChannelStatus::AtKink => 3,
        RiskChannelStatus::Unavailable => 4,
    };
    if rank(a) >= rank(b) { a } else { b }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleRoutingBundleReport {
    pub selected_route_ids: Vec<String>,
    pub sets: Vec<ConvertibleCombinedPreDealReport>,
    pub sensitivities: Vec<ConvertibleRoutingSensitivity>,
    pub incremental: ConvertibleMarginRiskValues,
    pub execution_fee: f64,
    pub objective: f64,
    pub all_in_value: f64,
    pub standard_error: Option<[f64; 10]>,
    pub ledger_sweeps: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleBatchPreDealXvaReport {
    pub bases: Vec<std::sync::Arc<ConvertibleNettingSetMarginRiskReport>>,
    pub scope: ConvertibleGreekScope,
    pub rows: Vec<ConvertiblePreDealRouteQuote>,
    pub selected: Option<ConvertibleRoutingBundleReport>,
    pub status: ConvertibleRoutingSearchStatus,
    pub evaluated_bundles: usize,
    pub total_bundles: Option<usize>,
    pub work: ConvertibleMarginWork,
}
pub(super) fn valid_risk_channel_status(
    derivative: Option<ConvertibleMarginRiskValues>,
    status: RiskChannelStatus,
) -> bool {
    derivative.is_none_or(|d| d.valid())
        && (derivative.is_none() == (status == RiskChannelStatus::Unavailable))
}

pub(super) fn same_routing_base_bindings(
    sets: &[ConvertibleCombinedPreDealReport],
    bases: &[std::sync::Arc<ConvertibleNettingSetMarginRiskReport>],
) -> bool {
    sets.len() == bases.len() && sets.iter().zip(bases).all(|(s, b)| s.base == *b)
}

impl ConvertibleRoutingBundleReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        let mut ids = std::collections::BTreeSet::new();
        if self.sets.is_empty()
            || !self.incremental.valid()
            || !nonnegative(self.execution_fee)
            || !netting_identity(
                self.objective,
                &[self.incremental.total_cost(), self.execution_fee],
            )
            || !netting_identity(
                self.all_in_value,
                &[self.incremental.clean_value, -self.objective],
            )
            || !valid_se(self.standard_error)
            || self
                .selected_route_ids
                .iter()
                .any(|id| id.trim().is_empty() || !ids.insert(id))
        {
            return Err(netting_input("invalid routing bundle accounting"));
        }
        ids.clear();
        for set in &self.sets {
            set.base.validate()?;
            let mut limit_ids = std::collections::BTreeSet::new();
            if set
                .limits
                .iter()
                .any(|l| !l.valid() || !limit_ids.insert(&l.id))
            {
                return Err(netting_input("invalid pre-deal limit results"));
            }
            if !valid_profile_changes(&[
                (&set.expected_posted_im_change, &set.base.expected_posted_im),
                (
                    &set.expected_received_im_change,
                    &set.base.expected_received_im,
                ),
                (&set.expected_capital_change, &set.base.expected_capital),
                (
                    &set.expected_exposure_change,
                    &set.base.xva_risk.base.expected_exposure,
                ),
                (
                    &set.expected_negative_exposure_change,
                    &set.base.xva_risk.base.expected_negative_exposure,
                ),
            ]) || !valid_se(set.standard_error)
                || set.sensitivities.len() != set.base.sensitivities.len()
                || set
                    .sensitivities
                    .iter()
                    .zip(&set.base.sensitivities)
                    .any(|(a, b)| {
                        a.factor != b.factor
                            || !valid_se(a.standard_error)
                            || (a.derivative.is_none() && a.standard_error.is_some())
                    })
            {
                return Err(netting_input("invalid routing profile or risk vector"));
            }
            if !ids.insert(&set.base.xva_risk.base.netting_set_id)
                || !set.augmented.valid()
                || !set.incremental.valid()
                || set
                    .signed_movements
                    .iter()
                    .any(|(id, f)| id.trim().is_empty() || !f.is_finite())
                || set
                    .augmented
                    .components()
                    .into_iter()
                    .zip(set.base.values().components())
                    .zip(set.incremental.components())
                    .any(|((a, b), d)| !netting_identity(a, &[b, d]))
                || set
                    .sensitivities
                    .iter()
                    .any(|s| !valid_risk_channel_status(s.derivative, s.status))
            {
                return Err(netting_input("invalid set routing reconciliation"));
            }
        }
        let mut expected: Vec<(
            ConvertibleRoutingRiskFactor,
            Option<ConvertibleMarginRiskValues>,
            RiskChannelStatus,
        )> = Vec::new();
        for set in &self.sets {
            for channel in &set.sensitivities {
                let factor = routing_risk_factor(&channel.factor, &set.base);
                if let Some((_, value, status)) = expected.iter_mut().find(|(f, _, _)| *f == factor)
                {
                    *value = value.zip(channel.derivative).map(|(a, b)| {
                        ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
                            a.components()[i] + b.components()[i]
                        }))
                    });
                    *status = merge_risk_status(*status, channel.status);
                } else {
                    expected.push((factor, channel.derivative, channel.status));
                }
            }
        }
        if expected.len() != self.sensitivities.len()
            || self
                .sensitivities
                .iter()
                .zip(expected)
                .any(|(s, (f, d, status))| {
                    s.factor != f
                        || s.status != status
                        || s.derivative != d
                        || s.derivative.is_some_and(|x| !x.valid())
                        || !valid_se(s.standard_error)
                        || (s.derivative.is_none() && s.standard_error.is_some())
                })
        {
            return Err(netting_input("portfolio/set risk reconciliation failed"));
        }
        for i in 0..10 {
            if !netting_identity(
                self.incremental.components()[i],
                &self
                    .sets
                    .iter()
                    .map(|s| s.incremental.components()[i])
                    .collect::<Vec<_>>(),
            ) {
                return Err(netting_input("portfolio/set routing reconciliation failed"));
            }
        }
        Ok(())
    }
}
impl ConvertibleBatchPreDealXvaReport {
    pub fn validate(&self) -> Result<(), AscotXvaError> {
        if self.bases.is_empty() {
            return Err(netting_input("missing routing base bindings"));
        }
        for base in &self.bases {
            base.validate()?;
        }
        let first = &self.bases[0].xva_risk;
        let mut base_ids = std::collections::BTreeSet::new();
        for base in &self.bases {
            let report = &base.xva_risk;
            if !base_ids.insert(&report.base.netting_set_id)
                || report.base.as_of != first.base.as_of
                || report.base.currency != first.base.currency
                || report.base.own_entity_id != first.base.own_entity_id
                || report.trade_bindings.iter().any(|t| {
                    t.market.discount_curve != first.trade_bindings[0].market.discount_curve
                        || t.model.rate_mean_reversion
                            != first.trade_bindings[0].model.rate_mean_reversion
                        || t.model.rate_volatility != first.trade_bindings[0].model.rate_volatility
                })
            {
                return Err(netting_input("incompatible pre-deal base financial scope"));
            }
        }
        match (self.status, self.total_bundles) {
            (ConvertibleRoutingSearchStatus::IndependentQuotes, None)
                if self.evaluated_bundles == 0 => {}
            (
                ConvertibleRoutingSearchStatus::GlobalGridOptimum
                | ConvertibleRoutingSearchStatus::InfeasibleGrid,
                Some(total),
            ) if self.evaluated_bundles == total => {}
            (ConvertibleRoutingSearchStatus::BudgetLimitedBestFound, Some(total))
                if self.evaluated_bundles < total => {}
            _ => return Err(netting_input("routing search completion count mismatch")),
        }
        let mut ids = std::collections::BTreeSet::new();
        for row in &self.rows {
            if row.candidate_id.trim().is_empty()
                || row.rfq_group.trim().is_empty()
                || !ids.insert(&row.route.route_id)
                || row.report.is_some() == row.rejection.is_some()
                || !row.route.signed_face.is_finite()
                || !nonnegative(row.route.execution_fee)
            {
                return Err(netting_input("invalid pre-deal route row"));
            }
            if row.route.destination >= self.bases.len()
                || row
                    .route
                    .source
                    .as_ref()
                    .is_some_and(|(i, _)| *i >= self.bases.len())
            {
                return Err(netting_input("route set index mismatch"));
            }
            if let Some(report) = &row.report {
                report.validate()?;
                validate_routing_movements(report, &[row])?;
                if !same_routing_base_bindings(&report.sets, &self.bases) {
                    return Err(netting_input("route base financial binding mismatch"));
                }
                if report.selected_route_ids != [row.route.route_id.clone()]
                    || report.execution_fee != row.route.execution_fee
                {
                    return Err(netting_input("route quote identity mismatch"));
                }
            }
        }
        if let Some(selected) = &self.selected {
            selected.validate()?;
            if !same_routing_base_bindings(&selected.sets, &self.bases) {
                return Err(netting_input("selected base financial binding mismatch"));
            }
            let rows: Vec<_> = selected
                .selected_route_ids
                .iter()
                .map(|id| {
                    self.rows
                        .iter()
                        .find(|r| r.route.route_id == *id)
                        .ok_or(netting_input("unknown/rejected selected route"))
                })
                .collect::<Result<_, _>>()?;
            validate_routing_movements(selected, &rows)?;
            let mut groups = std::collections::BTreeSet::new();
            if rows.iter().any(|r| !groups.insert(&r.rfq_group))
                || !netting_identity(
                    selected.execution_fee,
                    &rows
                        .iter()
                        .map(|r| r.route.execution_fee)
                        .collect::<Vec<_>>(),
                )
            {
                return Err(netting_input("selected RFQ or fee inconsistency"));
            }
        }
        if (self.status == ConvertibleRoutingSearchStatus::GlobalGridOptimum
            && self.selected.is_none())
            || (matches!(
                self.status,
                ConvertibleRoutingSearchStatus::IndependentQuotes
                    | ConvertibleRoutingSearchStatus::InfeasibleGrid
            ) && self.selected.is_some())
        {
            return Err(netting_input("inconsistent routing completion status"));
        }
        Ok(())
    }
}
struct CachedRoutingReplay {
    quote: IncrementalConvertibleTradeXvaReport,
    path_values: Vec<[f64; 10]>,
    path_derivatives: Vec<Vec<[f64; 10]>>,
}
type RoutingReplayRows =
    std::collections::BTreeMap<Vec<(usize, u64)>, std::sync::Arc<CachedRoutingReplay>>;
struct RoutingReplayCache {
    sets: Vec<RoutingReplayRows>,
    remaining_values: usize,
}
struct RoutingCandidate<'g> {
    additions: Vec<PreparedIncrementalConvertibleTrade<'g>>,
    // Alternative unit tapes, indexed by source set and original trade.
    removals: std::collections::BTreeMap<(usize, usize), PreparedIncrementalConvertibleTrade<'g>>,
}

fn shared_routing_valuation(
    source: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    target: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    spec: &IncrementalConvertibleCandidateSpec<'_>,
    removal: Option<usize>,
) -> bool {
    // The universe shares paths and ordered risk factors. Check the actual
    // unit's live responses, including the candidate's appended patches.
    fn responses<'a>(
        cfg: &'a OwnedMarginConfig,
        id: &'a str,
        extra: &'a [ConvertibleParameterResponsePatch<'a>],
    ) -> impl Iterator<
        Item = (
            &'a NettingXvaRiskFactor,
            &'a ccb::HybridCbCoefficientResponsePatch,
        ),
    > {
        cfg.responses
            .iter()
            .filter(move |r| r.trade_id == id)
            .map(|r| (&r.factor, &r.patch))
            .chain(extra.iter().map(|r| (&r.factor, r.patch)))
    }

    let left = &source.data.config;
    let right = &target.data.config;
    let a = source.base.owner;
    let b = target.base.owner;
    let trade = &spec.trade;
    let (id, extra) = if let Some(i) = removal {
        if !std::ptr::eq(b.trades[i].surface, trade.surface) {
            return false;
        }
        (b.trades[i].trade_id, &[][..])
    } else {
        // A shared tape must not bypass destination lifetime or patch checks.
        if !b.trades.iter().any(|t| {
            t.equity_id == trade.equity_id
                && t.issuer_id == trade.issuer_id
                && t.prepared.times().last() >= trade.prepared.times().last()
        }) || (!spec.ascot_risk_patches.is_empty()
            && b.trades.iter().any(|t| t.trade_id == trade.trade_id))
        {
            return false;
        }
        (trade.trade_id, spec.parameter_responses)
    };
    if source.data.slots != target.data.slots
        || left.state_fd_steps != right.state_fd_steps
        || left.state_fd_hessian != right.state_fd_hessian
        || left.order3 != right.order3
        || left
            .settlement_cash
            .iter()
            .any(|c| c.binding.trade_id == trade.trade_id)
        || right
            .settlement_cash
            .iter()
            .any(|c| c.binding.trade_id == id)
        || !responses(left, trade.trade_id, spec.parameter_responses)
            .eq(responses(right, id, extra))
    {
        return false;
    }
    if matches!(trade.payoff, ConvertibleExposurePayoff::CbLinkedClaim) {
        return true;
    }
    // A fresh ASCOT uses the same training paths and explicit candidate
    // patches. Inherited continuation patches or settlement must stay local.
    if removal.is_some()
        || a.config.horizon_times != b.config.horizon_times
        || spec.ascot_risk_patches.is_empty()
    {
        return false;
    }
    match (a.matching_incumbent(trade), b.matching_incumbent(trade)) {
        (None, None) => true,
        (Some(i), Some(j)) => {
            a.policy[i] == b.policy[j]
                && a.policy_identified[i] == b.policy_identified[j]
                && a.actions.iter().zip(&b.actions).all(|(x, y)| x[i] == y[j])
        }
        _ => false,
    }
}

type RoutingUnit = std::sync::Arc<Vec<Vec<MarginNode<MARGIN_LANES>>>>;

fn incumbent_routing_unit(
    node: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    index: usize,
    work: &mut ConvertibleMarginWork,
) -> Result<RoutingUnit, AscotXvaError> {
    let owner = node.base.owner;
    let before = work.scalar_queries + work.value_gradient_hessian_queries;
    let tape = (0..owner.paths.len())
        .map(|path| {
            owner.margin_unit_path(
                &owner.trade_view(index),
                path,
                &owner.policy[index],
                Some(&owner.actions[path][index]),
                &node.data.config,
                MarginPathRisk {
                    law: &node.data.laws[path],
                    slots: &node.data.slots,
                    work,
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    work.incumbent_queries += work.scalar_queries + work.value_gradient_hessian_queries - before;
    Ok(std::sync::Arc::new(tape))
}

fn routing_tape<'g>(
    node: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    tape: RoutingUnit,
) -> PreparedIncrementalConvertibleTrade<'g> {
    PreparedIncrementalConvertibleTrade {
        owner: node.base.owner,
        cache_identity: node as *const _ as *const (),
        trade_id: candidate.trade_id.clone(),
        unit_face: candidate.unit_face,
        tape,
        binding: candidate.binding.clone(),
        preparation_work: Default::default(),
        response_sources: candidate.response_sources.clone(),
        spot_second_supported: candidate.spot_second_supported,
    }
}

fn evaluate_routing_bundle(
    cache: &PreparedConvertibleXvaRoutingCache<'_, '_, '_, '_>,
    prepared: &[Option<RoutingCandidate<'_>>],
    choices: &[(usize, &ConvertiblePreDealRoute)],
    limits: &[Vec<ConvertiblePreDealLimit>],
    memo: &mut Option<RoutingReplayCache>,
    total_sweeps: &mut usize,
) -> Result<ConvertibleRoutingBundleReport, AscotXvaError> {
    let mut legs: Vec<Vec<(&PreparedIncrementalConvertibleTrade<'_>, f64)>> =
        vec![Vec::new(); cache.nodes.len()];
    let mut consumption = std::collections::BTreeMap::<(usize, &str), f64>::new();
    let mut fee = 0.0;
    for &(candidate, route) in choices {
        let candidate = prepared[candidate].as_ref().ok_or(netting_input(
            "candidate pricing/risk preparation unavailable",
        ))?;
        let tapes = &candidate.additions;
        fee += route.execution_fee;
        if let Some((source, id)) = &route.source {
            let (index, incumbent) = cache.universe.sets[*source]
                .trades
                .iter()
                .enumerate()
                .find(|(_, t)| t.trade_id == id)
                .ok_or(netting_input("novation source does not own trade"))?;
            let binding = tapes[*source]
                .binding
                .as_ref()
                .ok_or(netting_input("novation requires a typed claim binding"))?;
            if incumbent.prepared.contract() != &binding.contract
                || incumbent.prepared.market() != &binding.market
                || incumbent.prepared.model() != &binding.model
                || incumbent.payoff != binding.payoff
                || incumbent.issuer_id != binding.issuer_id
                || incumbent.equity_id != binding.equity_id
            {
                return Err(netting_input(
                    "novation source claim/unit-face identity differs",
                ));
            }
            if route.signed_face != 0.0
                && route.signed_face.signum() != incumbent.signed_face_notional.signum()
            {
                return Err(netting_input("novation quantity has the wrong source sign"));
            }
            if *source != route.destination {
                let used = consumption.entry((*source, id.as_str())).or_default();
                *used += route.signed_face;
                if !used.is_finite() || used.abs() > incumbent.signed_face_notional.abs() {
                    return Err(netting_input("novation exceeds original source capacity"));
                }
                let removal = candidate
                    .removals
                    .get(&(*source, index))
                    .unwrap_or(&tapes[*source]);
                legs[*source].push((removal, -route.signed_face));
                legs[route.destination].push((&tapes[route.destination], route.signed_face));
            } else if route.signed_face.abs() > incumbent.signed_face_notional.abs() {
                return Err(netting_input("same-set novation exceeds source capacity"));
            }
        } else {
            legs[route.destination].push((&tapes[route.destination], route.signed_face));
        }
    }
    if !fee.is_finite() {
        return Err(netting_input("routing fees overflow"));
    }
    let mut sets = Vec::new();
    let mut path_differences = vec![[0.0; 10]; cache.nodes[0].data.path_results.len()];
    let mut sensitivities: Vec<ConvertibleRoutingSensitivity> = Vec::new();
    let mut risk_paths: Vec<Vec<[f64; 10]>> = Vec::new();
    let mut sweeps = 0;
    for (k, node) in cache.nodes.iter().enumerate() {
        // Include the entire ordered signed unit-tape list. No standalone cost
        // additivity or nonnegative-cost pruning is assumed.
        let key: Vec<_> = legs[k]
            .iter()
            .map(|(c, f)| (std::sync::Arc::as_ptr(&c.tape) as usize, f.to_bits()))
            .collect();
        let hit = memo.as_ref().and_then(|m| m.sets[k].get(&key)).cloned();
        let replay = if let Some(hit) = hit {
            hit
        } else {
            let run = if legs[k].is_empty() {
                let r = &node.data.report;
                LedgerRun {
                    paths: node.data.path_results.clone(),
                    profiles: [
                        r.expected_posted_im.clone(),
                        r.expected_received_im.clone(),
                        r.expected_capital.clone(),
                        r.xva_risk.base.expected_exposure.clone(),
                        r.xva_risk.base.expected_negative_exposure.clone(),
                    ],
                    pfe: vec![],
                    vm: vec![],
                    vm_transfer: vec![],
                    kink: false,
                }
            } else {
                sweeps += 1;
                *total_sweeps += 1;
                run_combined_predeal(node, &legs[k])?
            };
            let quote = node.base.owner.incremental_margin_report(
                &node.data,
                &run,
                "combined",
                0.0,
                Default::default(),
            )?;
            let replay = std::sync::Arc::new(CachedRoutingReplay {
                quote,
                path_values: run.paths.iter().map(|p| p.map(|x| x.val)).collect(),
                path_derivatives: (0..node.data.risk.factors.len())
                    .map(|d| run.paths.iter().map(|p| p.map(|x| x.d[d])).collect())
                    .collect(),
            });
            if let Some(m) = memo.as_mut() {
                let values = replay.path_values.len() * 10 * (1 + replay.path_derivatives.len());
                if m.remaining_values >= values {
                    m.remaining_values -= values;
                    m.sets[k].insert(key, replay.clone());
                }
            }
            replay
        };
        for ((out, a), b) in path_differences
            .iter_mut()
            .zip(&replay.path_values)
            .zip(&node.data.path_results)
        {
            for i in 0..10 {
                out[i] += a[i] - b[i].val;
            }
        }
        for (d, channel) in replay.quote.sensitivities.iter().enumerate() {
            let factor = routing_risk_factor(&channel.factor, &replay.quote.base);
            let index = if let Some(i) = sensitivities.iter().position(|s| s.factor == factor) {
                i
            } else {
                sensitivities.push(ConvertibleRoutingSensitivity {
                    factor,
                    derivative: Some(ConvertibleMarginRiskValues::default()),
                    standard_error: None,
                    status: RiskChannelStatus::Smooth,
                });
                risk_paths.push(vec![[0.0; 10]; path_differences.len()]);
                sensitivities.len() - 1
            };
            let current = &mut sensitivities[index];
            current.status = merge_risk_status(current.status, channel.status);
            current.derivative = current.derivative.zip(channel.derivative).map(|(a, b)| {
                ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
                    a.components()[i] + b.components()[i]
                }))
            });
            for ((out, a), b) in risk_paths[index]
                .iter_mut()
                .zip(&replay.path_derivatives[d])
                .zip(&node.data.path_results)
            {
                for i in 0..10 {
                    out[i] += a[i] - b[i].d[d];
                }
            }
        }
        let checked = evaluate_predeal_limits(node, &replay.quote, &limits[k])?;
        if checked
            .iter()
            .any(|l| l.status != ConvertiblePreDealLimitStatus::Satisfied)
        {
            return Err(netting_input("routing limit breached or unavailable"));
        }
        sets.push(combined_report(replay.quote.clone(), &legs[k], checked));
    }
    for (channel, paths) in sensitivities.iter_mut().zip(&risk_paths) {
        channel.standard_error = channel.derivative.and_then(|_| paired_margin_se(paths));
    }
    let incremental = ConvertibleMarginRiskValues::from_array(std::array::from_fn(|i| {
        sets.iter().map(|s| s.incremental.components()[i]).sum()
    }));
    let mut selected_route_ids: Vec<_> = choices.iter().map(|(_, r)| r.route_id.clone()).collect();
    selected_route_ids.sort();
    let report = ConvertibleRoutingBundleReport {
        selected_route_ids,
        sets,
        sensitivities,
        incremental,
        execution_fee: fee,
        objective: incremental.total_cost() + fee,
        all_in_value: incremental.all_in_value() - fee,
        standard_error: paired_margin_se(&path_differences),
        ledger_sweeps: sweeps,
    };
    report.validate()?;
    Ok(report)
}
pub fn evaluate_batch_predeal_convertible_xva_and_novation(
    cache: &PreparedConvertibleXvaRoutingCache<'_, '_, '_, '_>,
    candidates: &[ConvertibleAuctionCandidate<'_>],
    request: &ConvertibleAuctionRequest<'_>,
) -> Result<ConvertibleBatchPreDealXvaReport, AscotXvaError> {
    evaluate_batch_predeal_impl(cache, candidates, request, true)
}

/// Matched warm reference: prepares each candidate separately for each legal set.
pub fn evaluate_batch_predeal_convertible_xva_and_novation_sequential(
    cache: &PreparedConvertibleXvaRoutingCache<'_, '_, '_, '_>,
    candidates: &[ConvertibleAuctionCandidate<'_>],
    request: &ConvertibleAuctionRequest<'_>,
) -> Result<ConvertibleBatchPreDealXvaReport, AscotXvaError> {
    evaluate_batch_predeal_impl(cache, candidates, request, false)
}
fn evaluate_batch_predeal_impl(
    cache: &PreparedConvertibleXvaRoutingCache<'_, '_, '_, '_>,
    candidates: &[ConvertibleAuctionCandidate<'_>],
    request: &ConvertibleAuctionRequest<'_>,
    reuse: bool,
) -> Result<ConvertibleBatchPreDealXvaReport, AscotXvaError> {
    if candidates.is_empty()
        || candidates.len() > 64
        || request.max_evaluations == 0
        || request.limits.len() != cache.nodes.len()
        || candidates
            .iter()
            .try_fold(0usize, |n, c| n.checked_add(c.routes.len()))
            .is_none_or(|n| n > 4096)
    {
        return Err(netting_input("invalid batch request dimensions/budget"));
    }
    for limits in request.limits {
        validate_predeal_limit_inputs(limits)?;
    }
    let mut candidate_ids = std::collections::BTreeSet::new();
    let mut route_ids = std::collections::BTreeSet::new();
    let mut groups: Vec<&str> = Vec::new();
    let mut choices: Vec<Vec<(usize, &ConvertiblePreDealRoute)>> = Vec::new();
    for (i, c) in candidates.iter().enumerate() {
        if c.candidate_id.trim().is_empty()
            || c.rfq_group.trim().is_empty()
            || !candidate_ids.insert(c.candidate_id)
            || c.routes.is_empty()
        {
            return Err(netting_input("invalid/duplicate candidate or RFQ"));
        }
        if !c.spec.trade.signed_face_notional.is_finite() {
            return Err(netting_input("nonfinite candidate notional"));
        }
        for set in &cache.universe.sets {
            for trade in &set.trades {
                if (trade.trade_id == c.spec.trade.trade_id
                    || trade.prepared.contract().spec.spec.id
                        == c.spec.trade.prepared.contract().spec.spec.id)
                    && (trade.prepared.contract() != c.spec.trade.prepared.contract()
                        || trade.prepared.market() != c.spec.trade.prepared.market()
                        || trade.payoff != c.spec.trade.payoff
                        || trade.issuer_id != c.spec.trade.issuer_id
                        || trade.equity_id != c.spec.trade.equity_id)
                {
                    return Err(netting_input(
                        "candidate contradicts a routing book identity",
                    ));
                }
            }
        }
        let group = if let Some(g) = groups.iter().position(|g| *g == c.rfq_group) {
            g
        } else {
            groups.push(c.rfq_group);
            choices.push(Vec::new());
            groups.len() - 1
        };
        for r in c.routes {
            if r.route_id.trim().is_empty()
                || !route_ids.insert(&r.route_id)
                || r.destination >= cache.nodes.len()
                || r.source
                    .as_ref()
                    .is_some_and(|(s, _)| *s >= cache.nodes.len())
                || !r.signed_face.is_finite()
                || !nonnegative(r.execution_fee)
            {
                return Err(netting_input("invalid/duplicate route or monetary input"));
            }
            choices[group].push((i, r));
        }
    }
    let mut required = std::collections::BTreeSet::new();
    if request
        .required_groups
        .iter()
        .any(|g| !groups.contains(&g.as_str()) || !required.insert(g.as_str()))
    {
        return Err(netting_input("invalid/duplicate required RFQ group"));
    }
    let mut work = ConvertibleMarginWork::default();
    let mut prepared = Vec::new();
    let mut preparation_errors = Vec::new();
    let mut incumbents = std::collections::BTreeMap::new();
    for c in candidates {
        let source = cache
            .nodes
            .iter()
            .position(|n| {
                n.base.owner.trades.iter().any(|t| {
                    t.equity_id == c.spec.trade.equity_id && t.issuer_id == c.spec.trade.issuer_id
                })
            })
            .ok_or(netting_input(
                "candidate entity requires routing-universe reprepare",
            ))?;
        match prepare_incremental_convertible_trade(&cache.nodes[source], &c.spec) {
            Ok(p) => {
                work.value_gradient_hessian_queries +=
                    p.preparation_work.value_gradient_hessian_queries;
                work.scalar_queries += p.preparation_work.scalar_queries;
                let shared = |node: &PreparedConvertibleXvaGreekCache<'_, '_, '_>, removal| {
                    shared_routing_valuation(&cache.nodes[source], node, &c.spec, removal)
                };
                let mut adding = vec![false; cache.nodes.len()];
                let mut removals = std::collections::BTreeMap::new();
                for route in c.routes {
                    if route
                        .source
                        .as_ref()
                        .is_some_and(|(s, _)| *s == route.destination)
                    {
                        continue;
                    }
                    adding[route.destination] = true;
                    let Some((set, id)) = &route.source else {
                        continue;
                    };
                    let node = &cache.nodes[*set];
                    let Some(index) = node.base.owner.trades.iter().position(|t| t.trade_id == id)
                    else {
                        // The route evaluator reports missing ownership on its own row.
                        continue;
                    };
                    let key = (*set, index);
                    if removals.contains_key(&key) {
                        continue;
                    }
                    if shared(node, Some(index)) {
                        removals.insert(key, routing_tape(node, &p, p.tape.clone()));
                        continue;
                    }
                    // Replay the incumbent's frozen policy once across all RFQs.
                    // Novation discharges the original position at its own marks.
                    use std::collections::btree_map::Entry;
                    let unit = match incumbents.entry(key) {
                        Entry::Occupied(e) => e.into_mut(),
                        Entry::Vacant(e) => {
                            e.insert(incumbent_routing_unit(node, index, &mut work)?)
                        }
                    };
                    removals.insert(key, routing_tape(node, &p, unit.clone()));
                }
                let mut additions = Vec::with_capacity(cache.nodes.len());
                for (index, node) in cache.nodes.iter().enumerate() {
                    if index == source || !adding[index] || (reuse && shared(node, None)) {
                        additions.push(routing_tape(node, &p, p.tape.clone()));
                    } else {
                        let separate = prepare_incremental_convertible_trade(node, &c.spec)?;
                        work.value_gradient_hessian_queries +=
                            separate.preparation_work.value_gradient_hessian_queries;
                        work.scalar_queries += separate.preparation_work.scalar_queries;
                        additions.push(separate);
                    }
                }
                prepared.push(Some(RoutingCandidate {
                    additions,
                    removals,
                }));
                preparation_errors.push(None);
            }
            Err(e) => {
                prepared.push(None);
                preparation_errors.push(Some(e.to_string()));
            }
        }
    }
    let mut total_sweeps = 0;
    let mut memo = reuse.then(|| RoutingReplayCache {
        sets: (0..cache.nodes.len())
            .map(|_| std::collections::BTreeMap::new())
            .collect(),
        remaining_values: 8_000_000,
    });
    let mut rows = Vec::new();
    for (i, c) in candidates.iter().enumerate() {
        for route in c.routes {
            let evaluated = if let Some(e) = &preparation_errors[i] {
                Err(e.clone())
            } else {
                evaluate_routing_bundle(
                    cache,
                    &prepared,
                    &[(i, route)],
                    request.limits,
                    &mut memo,
                    &mut total_sweeps,
                )
                .map_err(|e| e.to_string())
            };
            let (report, rejection) = match evaluated {
                Ok(r) => {
                    work.ledger_sweeps += r.ledger_sweeps;
                    (Some(r), None)
                }
                Err(e) => (None, Some(e)),
            };
            rows.push(ConvertiblePreDealRouteQuote {
                trade_binding: c.spec.trade.binding(0.0),
                candidate_id: c.candidate_id.into(),
                rfq_group: c.rfq_group.into(),
                route: route.clone(),
                report,
                rejection,
            });
        }
    }
    let mut report = ConvertibleBatchPreDealXvaReport {
        bases: cache.nodes.iter().map(|n| n.data.report.clone()).collect(),
        scope: cache.nodes[0].scope,
        rows,
        selected: None,
        status: ConvertibleRoutingSearchStatus::IndependentQuotes,
        evaluated_bundles: 0,
        total_bundles: None,
        work,
    };
    if request.mode == ConvertibleAuctionMode::IndependentQuotes {
        report.work.ledger_sweeps = total_sweeps;
        report.validate()?;
        return Ok(report);
    }
    let choices: Vec<Vec<Option<(usize, &ConvertiblePreDealRoute)>>> = groups
        .iter()
        .zip(choices)
        .map(|(g, rows)| {
            let mut choices: Vec<_> = rows.into_iter().map(Some).collect();
            if !required.contains(g) {
                choices.insert(0, None);
            }
            choices
        })
        .collect();
    let total = choices
        .iter()
        .try_fold(1usize, |n, c| n.checked_mul(c.len()))
        .ok_or(netting_input("routing finite search size overflow"))?;
    report.total_bundles = Some(total);
    for mut index in 0..total.min(request.max_evaluations) {
        let mut selected = Vec::new();
        for c in &choices {
            if let Some(row) = c[index % c.len()] {
                selected.push(row);
            }
            index /= c.len();
        }
        report.evaluated_bundles += 1;
        if selected.len() > request.max_selected
            || (request.mode == ConvertibleAuctionMode::BestSingle && selected.len() > 1)
        {
            continue;
        }
        if let Ok(bundle) = evaluate_routing_bundle(
            cache,
            &prepared,
            &selected,
            request.limits,
            &mut memo,
            &mut total_sweeps,
        ) {
            report.work.ledger_sweeps += bundle.ledger_sweeps;
            if report.selected.as_ref().is_none_or(|best| {
                bundle
                    .objective
                    .total_cmp(&best.objective)
                    .then(bundle.selected_route_ids.cmp(&best.selected_route_ids))
                    .is_lt()
            }) {
                report.selected = Some(bundle);
            }
        }
    }
    report.status = if report.evaluated_bundles < total {
        ConvertibleRoutingSearchStatus::BudgetLimitedBestFound
    } else if report.selected.is_some() {
        ConvertibleRoutingSearchStatus::GlobalGridOptimum
    } else {
        ConvertibleRoutingSearchStatus::InfeasibleGrid
    };
    report.work.ledger_sweeps = total_sweeps;
    report.validate()?;
    Ok(report)
}

pub fn evaluate_combined_incremental_convertible_xva(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    legs: &[(&PreparedIncrementalConvertibleTrade<'_>, f64)],
    limits: &[ConvertiblePreDealLimit],
) -> Result<ConvertibleCombinedPreDealReport, AscotXvaError> {
    let run = run_combined_predeal(cache, legs)?;
    let quote = cache.base.owner.incremental_margin_report(
        &cache.data,
        &run,
        "combined",
        0.0,
        Default::default(),
    )?;
    let limits = evaluate_predeal_limits(cache, &quote, limits)?;
    Ok(combined_report(quote, legs, limits))
}

fn validate_routing_movements(
    report: &ConvertibleRoutingBundleReport,
    rows: &[&ConvertiblePreDealRouteQuote],
) -> Result<(), AscotXvaError> {
    let mut expected = vec![std::collections::BTreeMap::<&str, f64>::new(); report.sets.len()];
    let mut consumed = std::collections::BTreeMap::<(usize, &str), f64>::new();
    for row in rows {
        let r = &row.route;
        let binding = &row.trade_binding;
        if let Some((source, id)) = &r.source {
            let source_book = report
                .sets
                .get(*source)
                .ok_or(netting_input("novation source set missing"))?;
            let old = source_book
                .base
                .xva_risk
                .trade_bindings
                .iter()
                .find(|t| t.trade_id == *id)
                .ok_or(netting_input("novation source identity missing"))?;
            if old.contract != binding.contract
                || old.market != binding.market
                || old.model != binding.model
                || old.payoff != binding.payoff
                || old.issuer_id != binding.issuer_id
                || old.equity_id != binding.equity_id
                || (r.signed_face != 0.0
                    && r.signed_face.signum() != old.signed_face_notional.signum())
                || r.signed_face.abs() > old.signed_face_notional.abs()
            {
                return Err(netting_input(
                    "novation source binding or capacity mismatch",
                ));
            }
            if *source == r.destination {
                continue;
            }
            let used = consumed.entry((*source, id)).or_default();
            *used += r.signed_face;
            if !used.is_finite() || used.abs() > old.signed_face_notional.abs() {
                return Err(netting_input("selected novations double-consume source"));
            }
            *expected[*source].entry(&binding.trade_id).or_default() -= r.signed_face;
        }
        let destination = expected
            .get_mut(r.destination)
            .ok_or(netting_input("routing destination missing"))?;
        *destination.entry(&binding.trade_id).or_default() += r.signed_face;
    }
    for (set, expected) in report.sets.iter().zip(&mut expected) {
        let mut actual = std::collections::BTreeMap::<&str, f64>::new();
        for (id, face) in &set.signed_movements {
            *actual.entry(id).or_default() += face;
        }
        actual.retain(|_, f| *f != 0.0);
        expected.retain(|_, f| *f != 0.0);
        if actual != *expected {
            return Err(netting_input(
                "route quantities differ from combined movements",
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertibleSettlementCashKind {
    EarlyAscotExercise,
    ForcedAscotSettlement,
    TerminalSettlement,
}
#[derive(Clone, Debug)]
pub struct ConvertibleCashParameterTangent {
    pub factor: NettingXvaRiskFactor,
    pub fixed_state_partial: f64,
    pub fixed_state_partial_gradient: [f64; 3],
    pub source: ParameterResponseSource,
}
#[derive(Clone, Debug)]
pub struct ConvertibleSettlementCashJet {
    pub simulation_node: usize,
    pub payment_ordinal: usize,
    pub event_state_key: ccb::EventStateKey,
    pub kind: ConvertibleSettlementCashKind,
    pub undiscounted_cash: f64,
    pub spatial_gradient: [f64; 3],
    pub spatial_hessian_upper: [f64; 6],
    pub parameter_tangents: Vec<ConvertibleCashParameterTangent>,
    pub status: RiskChannelStatus,
}
pub struct ConvertibleSettlementCashTape<'a> {
    pub binding: &'a ConvertibleNettingTradeBinding,
    pub paths: &'a [Vec<ConvertibleSettlementCashJet>],
}
#[derive(Clone, Debug)]
pub(super) struct OwnedSettlementCash {
    pub(super) binding: ConvertibleNettingTradeBinding,
    pub(super) paths: Vec<Vec<ConvertibleSettlementCashJet>>,
}
pub struct ConvertibleGreekPreparationOrder3<'a> {
    pub first_order: ConvertibleGreekPreparation<'a>,
    pub settlement_cash: &'a [ConvertibleSettlementCashTape<'a>],
}
#[derive(Clone, Debug, PartialEq)]
pub struct IncrementalConvertibleTradeXvaOrder3Report {
    pub greeks: IncrementalConvertibleTradeXvaGreekReport,
    pub gamma_standard_error: Option<[f64; 10]>,
}
impl IncrementalConvertibleTradeXvaOrder3Report {
    pub fn d2_mva_ds02(&self) -> Option<f64> {
        self.greeks
            .gamma_s0
            .derivative
            .map(|v| v.xva.im_funding_cost)
    }
    pub fn d2_total_xva_ds02(&self) -> Option<f64> {
        self.greeks.gamma_s0.derivative.map(|v| v.total_cost())
    }
    pub fn gamma_status(&self) -> RiskChannelStatus {
        self.greeks.gamma_s0.status
    }
}
pub fn prepare_convertible_xva_greek_cache_order3<'c, 'p, 'a>(
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    request: &ConvertibleGreekPreparationOrder3<'_>,
) -> Result<PreparedConvertibleXvaGreekCache<'c, 'p, 'a>, AscotXvaError> {
    prepare_greek_cache_impl(base, &request.first_order, Some(request.settlement_cash))
}
pub fn prepare_incremental_convertible_trade_order3<'g>(
    cache: &'g PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &IncrementalConvertibleCandidateSpec<'_>,
    settlement_cash: &[ConvertibleSettlementCashTape<'_>],
) -> Result<PreparedIncrementalConvertibleTrade<'g>, AscotXvaError> {
    prepare_candidate_impl(cache, candidate, Some(settlement_cash))
}
pub fn evaluate_incremental_convertible_trade_xva_order3(
    cache: &PreparedConvertibleXvaGreekCache<'_, '_, '_>,
    candidate: &PreparedIncrementalConvertibleTrade<'_>,
    signed_face: f64,
    limits: &[ConvertiblePreDealLimit],
) -> Result<IncrementalConvertibleTradeXvaOrder3Report, AscotXvaError> {
    if !cache.data.config.order3 {
        return Err(netting_input(
            "order-three evaluation requires order-three preparation",
        ));
    }
    let (greeks, gamma_standard_error) =
        evaluate_greeks_impl(cache, candidate, signed_face, limits)?;
    Ok(IncrementalConvertibleTradeXvaOrder3Report {
        greeks,
        gamma_standard_error,
    })
}
pub(super) fn third_entry(t: [f64; 10], a: usize, b: usize, c: usize) -> f64 {
    let mut indices = [a, b, c];
    indices.sort_unstable();
    t[match indices {
        [0, 0, 0] => 0,
        [0, 0, 1] => 1,
        [0, 0, 2] => 2,
        [0, 1, 1] => 3,
        [0, 1, 2] => 4,
        [0, 2, 2] => 5,
        [1, 1, 1] => 6,
        [1, 1, 2] => 7,
        [1, 2, 2] => 8,
        _ => 9,
    }]
}
pub(super) fn install_cash_tapes(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    trades: &[ConvertibleNettingSetTradeSpec<'_>],
    cfg: &mut OwnedMarginConfig,
    tapes: &[ConvertibleSettlementCashTape<'_>],
) -> Result<(), AscotXvaError> {
    for tape in tapes {
        let b = tape.binding;
        let t = trades
            .iter()
            .find(|t| t.trade_id == b.trade_id)
            .ok_or(netting_input("unbound settlement tape"))?;
        if b.issuer_id != t.issuer_id
            || b.equity_id != t.equity_id
            || &b.contract != t.prepared.contract()
            || &b.market != t.prepared.market()
            || b.model != *t.prepared.model()
            || b.payoff != t.payoff
            || !b.signed_face_notional.is_finite()
            || tape.paths.len() != owner.paths.len()
            || cfg
                .settlement_cash
                .iter()
                .any(|x| x.binding.trade_id == b.trade_id)
        {
            return Err(netting_input("settlement tape owner/binding/path mismatch"));
        }
        for path in tape.paths {
            if path.len() > owner.times.len().saturating_mul(2) {
                return Err(netting_input("settlement tape exceeds legal payment bound"));
            }
            if path.windows(2).any(|w| {
                w[0].payment_ordinal >= w[1].payment_ordinal
                    || w[0].simulation_node > w[1].simulation_node
            }) {
                return Err(netting_input("unordered/duplicate settlement rows"));
            }
            for row in path {
                if row.simulation_node >= owner.times.len()
                    || !row.undiscounted_cash.is_finite()
                    || row
                        .spatial_gradient
                        .iter()
                        .chain(&row.spatial_hessian_upper)
                        .any(|v| !v.is_finite())
                    || row.status == RiskChannelStatus::Unavailable
                {
                    return Err(netting_input("invalid settlement cash jet"));
                }
                for (i, t) in row.parameter_tangents.iter().enumerate() {
                    if !t.fixed_state_partial.is_finite()
                        || t.fixed_state_partial_gradient
                            .iter()
                            .any(|v| !v.is_finite())
                        || t.source == ParameterResponseSource::FrozenSurfaceMap
                        || row.parameter_tangents[..i]
                            .iter()
                            .any(|u| u.factor == t.factor)
                        || !cfg
                            .responses
                            .iter()
                            .any(|r| r.trade_id == b.trade_id && r.factor == t.factor)
                    {
                        return Err(netting_input(
                            "invalid/duplicate settlement parameter tangent",
                        ));
                    }
                }
                for r in cfg.responses.iter().filter(|r| r.trade_id == b.trade_id) {
                    if !row.parameter_tangents.iter().any(|t| t.factor == r.factor) {
                        return Err(netting_input(
                            "incomplete settlement parameter tangent coverage",
                        ));
                    }
                }
                let rolled = resolve_rolled_contract(
                    t.prepared.contract(),
                    owner.times[row.simulation_node],
                )?;
                if row.event_state_key != rolled.event_state_key(&rolled.calendar) {
                    return Err(netting_input("settlement event-state mismatch"));
                }
            }
        }
        cfg.settlement_cash.push(OwnedSettlementCash {
            binding: b.clone(),
            paths: tape.paths.to_vec(),
        });
    }
    Ok(())
}
pub(super) fn validate_cash_payment(
    view: &NettingTradeView<'_, '_>,
    payment: &NettingPayment,
    action: NettingAction,
    ordinal: usize,
    row: &ConvertibleSettlementCashJet,
) -> Result<(), AscotXvaError> {
    let kind = if payment.terminal {
        ConvertibleSettlementCashKind::TerminalSettlement
    } else if action == NettingAction::Recall {
        ConvertibleSettlementCashKind::EarlyAscotExercise
    } else {
        ConvertibleSettlementCashKind::ForcedAscotSettlement
    };
    if payment.sim != row.simulation_node
        || ordinal != row.payment_ordinal
        || kind != row.kind
        || !netting_near(payment.amount, row.undiscounted_cash)
        || (!payment.terminal
            && !matches!(view.trade.payoff, ConvertibleExposurePayoff::Ascot { .. }))
    {
        return Err(netting_input(
            "settlement row does not match actual legal payment",
        ));
    }
    Ok(())
}
