use super::*;

/// Frozen-map initial-spot directions within one legal collateral account.
pub struct ConvertibleSpotBlockPreparation<'a, const E: usize> {
    pub equity_ids: [&'a str; E],
    pub settlement_cash: &'a [ConvertibleSettlementCashTape<'a>],
}
type SpotBlockTape<const E: usize> = PositionTape<ql_ad::Dual2<E>>;
pub struct PreparedConvertibleSpotBlockCache<'c, 'p, 'a, const E: usize> {
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    equity_ids: [String; E],
    spots: [f64; E],
    config: OwnedMarginConfig,
    risk: NettingXvaRiskConfig,
    laws: Vec<MarginPathLaw>,
    slots: [Option<usize>; E],
    units: Vec<std::sync::Arc<SpotBlockTape<E>>>,
    baseline: SpotRuns<E>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleSpotBlockRisk<const E: usize> {
    pub values: ConvertibleMarginRiskValues,
    pub deltas: [ConvertibleRiskChannel; E],
    pub gammas: [[ConvertibleRiskChannel; E]; E],
}
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleSpotBlockReport<const E: usize> {
    pub netting_set_id: String,
    pub equity_ids: [String; E],
    pub initial_spots: [f64; E],
    pub baseline: ConvertibleSpotBlockRisk<E>,
    pub proposed: ConvertibleSpotBlockRisk<E>,
    pub incremental: ConvertibleSpotBlockRisk<E>,
    pub delta_standard_errors: [Option<[f64; 10]>; E],
    pub gamma_standard_errors: [[Option<[f64; 10]>; E]; E],
    pub unwinds: Vec<ConvertibleUnwindInstruction>,
    pub scope: ConvertibleGreekScope,
    pub work: ConvertibleMarginWork,
}

// First-order division and difference-of-means follow a distinct floating-point
// rounding order from Dual2 gamma replay. Preserve both in the E=1 reduction.
fn spot_first_tape<const E: usize>(tape: &SpotBlockTape<E>) -> Vec<Vec<MarginNode<1>>> {
    tape.iter()
        .map(|p| {
            p.iter()
                .map(|n| {
                    let lift =
                        |x: ql_ad::Dual2<E>| MarginDual::<1>::jet(x.val, |_| x.d1[0], |_, _| 0.0);
                    LedgerNode {
                        value: lift(n.value),
                        paid: lift(n.paid),
                        factors: n.factors.iter().map(|x| lift(*x)).collect(),
                        cash_second: Vec::new(),
                        factor_second: Vec::new(),
                        kink: n.kink,
                    }
                })
                .collect()
        })
        .collect()
}

type SpotRuns<const E: usize> = (LedgerRun<ql_ad::Dual2<E>>, Option<MarginRun<1>>);

fn run_spot_book<const E: usize>(
    owner: &PreparedConvertibleNettingSetXva<'_>,
    config: &OwnedMarginConfig,
    risk: &NettingXvaRiskConfig,
    laws: &[MarginPathLaw],
    slots: &[Option<usize>; E],
    units: &[std::sync::Arc<SpotBlockTape<E>>],
    remaining: impl Iterator<Item = f64>,
) -> Result<SpotRuns<E>, AscotXvaError> {
    let tape = position_tape(owner, config.mapping.len(), units, remaining);
    let run = owner.run_margin(&tape, config, risk, laws, slots, false)?;
    let first = if E == 1 {
        Some(owner.run_margin(&spot_first_tape(&tape), config, risk, laws, slots, false)?)
    } else {
        None
    };
    Ok((run, first))
}

fn spot_statistics<T: SensitivityImScalar>(
    run: &LedgerRun<T>,
    baseline: &LedgerRun<T>,
    incremental: bool,
    lane: Option<usize>,
    difference_of_means: bool,
) -> (ConvertibleMarginRiskValues, Option<[f64; 10]>) {
    let mean = |r: &LedgerRun<T>| match lane {
        None => r.mean(),
        Some(i) => r.derivative(i),
    };
    if !incremental {
        return (mean(run), None);
    }
    let value = |x: T| lane.map_or_else(|| x.val(), |i| x.first(i));
    let (difference, se) = row_statistics(run.paths.len(), |p| {
        std::array::from_fn(|k| value(run.paths[p][k]) - value(baseline.paths[p][k]))
    });
    let effect = if difference_of_means {
        mean(run).difference(mean(baseline))
    } else {
        difference
    };
    (effect, se)
}

pub fn prepare_convertible_spot_block_cache<'c, 'p, 'a, const E: usize>(
    base: &'c PreparedConvertibleNettingSetMarginCache<'p, 'a>,
    request: &ConvertibleSpotBlockPreparation<'_, E>,
) -> Result<PreparedConvertibleSpotBlockCache<'c, 'p, 'a, E>, AscotXvaError> {
    if !(1..=8).contains(&E) {
        return Err(netting_input("spot block requires one to eight equities"));
    }
    let MarginCacheData::Risk(data) = &base.data else {
        return Err(netting_input(
            "spot block requires prepared spot directions",
        ));
    };
    let owner = base.owner;
    if data.risk.scope != NettingXvaRiskScope::FrozenSurfacePathLaw
        || data.risk.include_removals
        || data.risk.include_trade_marginals
        || data.risk.factors.len() != E
        || data.config.state_fd_steps.is_some()
        || !data.config.responses.is_empty()
        || request.equity_ids.iter().enumerate().any(|(i, id)| {
            request.equity_ids[..i].contains(id)
                || data.risk.factors[i]
                    != (NettingXvaRiskFactor::LogSpot {
                        equity_id: (*id).into(),
                    })
                || !data.supported[i]
        })
        || request
            .settlement_cash
            .iter()
            .flat_map(|t| t.paths.iter().flatten())
            .any(|r| !r.parameter_tangents.is_empty())
    {
        return Err(netting_input(
            "spot block requires unique ordered frozen LogSpot directions and spatial-only cash",
        ));
    }
    let mut spots = [0.0; E];
    for (i, id) in request.equity_ids.iter().enumerate() {
        spots[i] = owner
            .trades
            .iter()
            .find(|t| t.equity_id == *id)
            .ok_or(netting_input("unknown spot-block equity"))?
            .prepared
            .market()
            .spot;
        if !spots[i].is_finite() || spots[i] <= 0.0 {
            return Err(netting_input("invalid spot-block initial spot"));
        }
    }
    // Bound retained units, overlays, contraction buffers, copied path laws/cash,
    // and output rows in f64-sized words before allocating any of them.
    let law_storage = data
        .laws
        .iter()
        .flat_map(|p| p.tangents.iter().flatten())
        .try_fold(0usize, |n, t| {
            n.checked_add(
                std::mem::size_of::<ccb::HybridCbPathTangents>().div_ceil(8)
                    + 3 * t.equity_coordinates.len()
                    + t.equity_log_spot_second.len()
                    + t.counterparty_hazard_integrals.len(),
            )
        });
    let cash_storage = request
        .settlement_cash
        .iter()
        .flat_map(|t| t.paths.iter().flatten())
        .try_fold(0usize, |n, r| {
            let k = &r.event_state_key;
            let bytes = std::mem::size_of_val(r)
                .checked_add(k.event_version.0.len())?
                .checked_add(k.calendar_version.len())?
                .checked_add(k.venue_code.len())?
                .checked_add(
                    k.trigger_counters
                        .len()
                        .checked_mul(std::mem::size_of::<ccb::TriggerCounterKey>())?,
                )?;
            n.checked_add(bytes.div_ceil(8))
        });
    let storage = owner
        .paths
        .len()
        .checked_mul(owner.mark_indices.len())
        .and_then(|n| n.checked_mul((data.config.mapping.len() + 2) * (1 + E + E * E) + 16))
        .and_then(|n| n.checked_mul(owner.trades.len() + 4))
        .and_then(|n| n.checked_add(law_storage?))
        .and_then(|n| n.checked_add(cash_storage?))
        .and_then(|n| {
            owner
                .paths
                .len()
                .checked_mul(40 * (1 + E + E * E))
                .and_then(|m| n.checked_add(m))
        });
    if storage.is_none_or(|n| n > 32_000_000) {
        return Err(netting_input("spot block workspace exceeds bound"));
    }
    let mut config = data.config.clone();
    config.order3 = true;
    install_cash_tapes(owner, &owner.trades, &mut config, request.settlement_cash)?;
    let slots = std::array::from_fn(|i| data.slots[i]);
    let mut units: Vec<std::sync::Arc<SpotBlockTape<E>>> = Vec::new();
    for (i, t) in owner.trades.iter().enumerate() {
        let reused = owner.trades[..i].iter().position(|u| {
            u.equity_id == t.equity_id
                && u.issuer_id == t.issuer_id
                && u.prepared.contract() == t.prepared.contract()
                && u.payoff == t.payoff
                && std::ptr::eq(u.surface, t.surface)
                && same_unit_responses(&config, t.trade_id, u.trade_id)
                && !matches!(t.payoff, ConvertibleExposurePayoff::Ascot { .. })
        });
        let unit = if let Some(j) = reused {
            units[j].clone()
        } else {
            let mut tape = Vec::with_capacity(owner.paths.len());
            for p in 0..owner.paths.len() {
                let path = owner.margin_unit_path::<E>(
                    &owner.trade_view(i),
                    p,
                    &owner.policy[i],
                    Some(&owner.actions[p][i]),
                    &config,
                    MarginPathRisk {
                        law: &data.laws[p],
                        slots: &slots,
                        work: &mut ConvertibleMarginWork::default(),
                    },
                )?;
                tape.push(
                    path.into_iter()
                        .map(|n| {
                            // Each admitted spot direction moves only its own equity. Thus
                            // direct cross entries vanish; cross IM/account risk is replayed,
                            // not discarded. Diagonals retain the full J/H/T/K contraction.
                            let lift = |x: MarginDual<E>, second: &dyn Fn(usize) -> f64| {
                                ql_ad::Dual2::<E>::jet(
                                    x.val,
                                    |d| x.d[d],
                                    |a, b| if a == b { second(a) } else { 0.0 },
                                )
                            };
                            LedgerNode {
                                value: lift(n.value, &|d| n.cash_second[d][0]),
                                paid: lift(n.paid, &|d| n.cash_second[d][1]),
                                factors: n
                                    .factors
                                    .iter()
                                    .enumerate()
                                    .map(|(i, &x)| lift(x, &|d| n.factor_second[d][i]))
                                    .collect(),
                                cash_second: Vec::new(),
                                factor_second: Vec::new(),
                                kink: n.kink,
                            }
                        })
                        .collect(),
                );
            }
            std::sync::Arc::new(tape)
        };
        units.push(unit);
    }
    let baseline = run_spot_book(
        owner,
        &config,
        &data.risk,
        &data.laws,
        &slots,
        &units,
        owner.trades.iter().map(|t| t.signed_face_notional),
    )?;
    Ok(PreparedConvertibleSpotBlockCache {
        base,
        equity_ids: request.equity_ids.map(str::to_owned),
        spots,
        config,
        risk: data.risk.clone(),
        laws: data.laws.clone(),
        slots,
        units,
        baseline,
    })
}

pub fn evaluate_convertible_spot_block<const E: usize>(
    cache: &PreparedConvertibleSpotBlockCache<'_, '_, '_, E>,
    unwinds: &[ConvertibleUnwindInstruction],
) -> Result<ConvertibleSpotBlockReport<E>, AscotXvaError> {
    let owner = cache.base.owner;
    let remaining = stress_remaining(&[cache.base.report().clone()], unwinds)?;
    let updated = (!positions_unchanged(owner, &remaining[0]))
        .then(|| {
            run_spot_book(
                owner,
                &cache.config,
                &cache.risk,
                &cache.laws,
                &cache.slots,
                &cache.units,
                remaining[0].iter().copied(),
            )
        })
        .transpose()?;
    let (baseline, first_base) = &cache.baseline;
    let proposed = updated.as_ref().unwrap_or(&cache.baseline);
    let mut delta_se = [None; E];
    let mut gamma_se = [[None; E]; E];
    let mut risks = Vec::with_capacity(3);
    for side in 0..3 {
        let (run, first) = if side == 0 { &cache.baseline } else { proposed };
        let status = stress_status(
            owner,
            &cache.config,
            run.kink || (side == 2 && baseline.kink),
        );
        let stats = |lane| match (first, first_base) {
            (Some(f), Some(b)) => spot_statistics(f, b, side == 2, lane, true),
            _ => spot_statistics(run, baseline, side == 2, lane, false),
        };
        let mut risk = ConvertibleSpotBlockRisk {
            values: stats(None).0,
            deltas: std::array::from_fn(|_| ConvertibleRiskChannel::unavailable()),
            gammas: std::array::from_fn(|_| {
                std::array::from_fn(|_| ConvertibleRiskChannel::unavailable())
            }),
        };
        for i in 0..E {
            let (delta, se) = stats(Some(i));
            risk.deltas[i] = ConvertibleRiskChannel {
                derivative: Some(delta.divided(cache.spots[i])),
                status,
            };
            if side == 2 {
                delta_se[i] = se.map(|r| r.map(|v| v / cache.spots[i]));
            }
            for j in i..E {
                let (gamma, se) = row_statistics(run.paths.len(), |p| {
                    let (a, b) = (&run.paths[p], &baseline.paths[p]);
                    std::array::from_fn(|k| {
                        let v = if side == 2 {
                            let cross = a[k].d2[i][j] - b[k].d2[i][j];
                            if i == j {
                                cross - a[k].d1[i] + b[k].d1[i]
                            } else {
                                cross
                            }
                        } else if i == j {
                            a[k].d2[i][j] - a[k].d1[i]
                        } else {
                            a[k].d2[i][j]
                        };
                        v / cache.spots[i] / cache.spots[j]
                    })
                });
                risk.gammas[i][j] = ConvertibleRiskChannel {
                    derivative: Some(gamma),
                    status,
                };
                risk.gammas[j][i] = risk.gammas[i][j].clone();
                if side == 2 {
                    gamma_se[i][j] = se;
                    gamma_se[j][i] = gamma_se[i][j];
                }
            }
        }
        if !risk.values.valid()
            || risk
                .deltas
                .iter()
                .chain(risk.gammas.iter().flatten())
                .any(|c| c.derivative.is_some_and(|v| !v.valid()))
        {
            return Err(AscotXvaError::Numerical(
                "spot block market-unit conversion overflow",
            ));
        }
        risks.push(risk);
    }
    if delta_se
        .iter()
        .chain(gamma_se.iter().flatten())
        .any(|s| !valid_se(*s))
    {
        return Err(AscotXvaError::Numerical(
            "spot block standard error overflow",
        ));
    }
    let mut risks = risks.into_iter();
    Ok(ConvertibleSpotBlockReport {
        netting_set_id: owner.config.csa.netting_set_id.into(),
        equity_ids: cache.equity_ids.clone(),
        initial_spots: cache.spots,
        baseline: risks.next().unwrap(),
        proposed: risks.next().unwrap(),
        incremental: risks.next().unwrap(),
        delta_standard_errors: delta_se,
        gamma_standard_errors: gamma_se,
        unwinds: unwinds.to_vec(),
        scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
        work: ConvertibleMarginWork {
            ledger_sweeps: usize::from(updated.is_some()) * (1 + usize::from(E == 1)),
            ..Default::default()
        },
    })
}
