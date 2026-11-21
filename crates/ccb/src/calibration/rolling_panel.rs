//! Joint future-clause/credit/jump/delivery fits on fixed physical row grids.
//! Historical observations retain their original legal threshold provenance.
#![forbid(unsafe_code)]
use super::*;
use crate::pide::*;
use crate::{Date, ObservationStatus};

#[derive(Clone, Copy, Debug)]
pub struct CbRollingObservationSession {
    pub date: Date,
    pub status: ObservationStatus,
}

/// Future thresholds are absolute ratios; loadings may describe counterfactual policies.
#[derive(Clone, Copy, Debug)]
pub struct CbRollingPanelLoading {
    pub column: usize,
    pub parameter: CbRollingDeliveryRiskParameter,
    pub coefficient: f64,
}
#[derive(Clone, Copy)]
pub enum CbRollingPanelInstrument {
    Bond,
    // Single-name subset: Issuer survival/ZC and equity forward/call.
    Anchor(EbTwoNameAnchor),
}
#[derive(Clone, Copy)]
pub struct CbRollingPanelOasReference<'a> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub jumps: Option<CcbJumpModel>,
    pub delivery: &'a ConversionDeliveryPolicy,
    pub clauses: &'a DeliveryClauseConfig,
    pub spreads: DeliverySpreads,
    pub bracket: (f64, f64),
}
#[derive(Clone, Copy)]
pub struct CbRollingDeliveryPanelRow<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub jumps: Option<CcbJumpModel>,
    pub delivery: &'a ConversionDeliveryPolicy,
    pub clauses: &'a DeliveryClauseConfig,
    pub spreads: DeliverySpreads,
    pub numerics: &'a CbRollingDeliveryPideConfig,
    pub future_sessions: &'a [CbRollingObservationSession],
    pub instrument: CbRollingPanelInstrument,
    pub quote: DeliveryFitQuote,
    pub loadings: &'a [CbRollingPanelLoading],
    pub oas_reference: Option<CbRollingPanelOasReference<'a>>,
}
pub struct CbRollingPanelCalibrationConfig {
    pub solver: CbHybridDeliveryCalibrationConfig,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbRollingBasisStage {
    StraightDebt,
    ImmediateConversionCB,
    RollingTriggerClauseCB,
    DelayedCallThresholdCB,
    FullDeliveryLiquidityCB,
}
pub struct CbRollingClauseDeliveryAttribution {
    pub row_index: usize,
    pub stages: [CbRollingBasisStage; 5],
    pub stage_values: [f64; 5],
    pub price_components: [f64; 5],
    pub stage_debt_equivalent_oas: [f64; 5],
    pub spread_components: [f64; 5],
    pub price_identity_residual: f64,
    pub spread_identity_residual: f64,
}
pub struct CbRollingClauseDeliveryBasisConfig {
    pub calibration: CbRollingPanelCalibrationConfig,
    pub quote_tolerance: f64,
    pub attribution_oas_bracket: (f64, f64),
}
pub struct CbRollingClauseDeliveryBasisReport {
    pub fit: CbDeliveryCalibrationReport,
    // Quote-major vectors in fitted coordinate units, only for classical IFT.
    pub quote_sensitivities: Option<Vec<Vec<f64>>>,
    pub attribution: Vec<CbRollingClauseDeliveryAttribution>,
}

fn owners(c: &ResolvedConvertibleBond) -> Vec<(bool, f64)> {
    c.spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|x| x.trigger.map(|r| (true, r.threshold)))
        .chain(
            c.spec
                .spec
                .holder_puts
                .iter()
                .filter_map(|x| x.trigger.map(|r| (false, r.threshold))),
        )
        .chain(
            c.spec
                .spec
                .resets
                .iter()
                .filter_map(|x| x.trigger.map(|r| (false, r.threshold))),
        )
        .collect()
}
fn primitives(
    row: &CbRollingDeliveryPanelRow<'_>,
    n: usize,
) -> Result<Vec<CbRollingPanelLoading>, CbPricingError> {
    let mut keys = vec![];
    for l in row.loadings {
        if l.column >= n || !l.coefficient.is_finite() {
            return Err(delivery_fit_error("invalid rolling loading"));
        }
        if !keys.contains(&l.parameter) {
            keys.push(l.parameter);
        }
    }
    keys.sort_by_key(|p| format!("{p:?}"));
    let mut result = vec![];
    for parameter in keys {
        for column in 0..n {
            let coefficient = ordered_sum(
                row.loadings
                    .iter()
                    .filter(|l| l.parameter == parameter && l.column == column)
                    .map(|l| l.coefficient),
            );
            if coefficient != 0.0 {
                result.push(CbRollingPanelLoading {
                    parameter,
                    column,
                    coefficient,
                });
            }
        }
    }
    Ok(result)
}
fn mapped(loadings: &[CbRollingPanelLoading]) -> Vec<DeliveryParameterLoading> {
    loadings
        .iter()
        .filter_map(|l| {
            Some(DeliveryParameterLoading {
                column: l.column,
                coefficient: l.coefficient,
                parameter: match l.parameter {
                    CbRollingDeliveryRiskParameter::Market(p) => DeliveryFitParameter::Market(p),
                    CbRollingDeliveryRiskParameter::PendingRecovery => {
                        DeliveryFitParameter::PendingRecovery
                    }
                    CbRollingDeliveryRiskParameter::PendingBorrow => {
                        DeliveryFitParameter::DeliveryBorrow
                    }
                    CbRollingDeliveryRiskParameter::LiquidityOas => {
                        DeliveryFitParameter::LiquidityOas
                    }
                    _ => return None,
                },
            })
        })
        .collect()
}
fn legacy<'a>(
    row: &CbRollingDeliveryPanelRow<'a>,
    loadings: &'a [DeliveryParameterLoading],
) -> CbDeliveryPanelRow<'a> {
    CbDeliveryPanelRow {
        contract: row.contract,
        market: row.market,
        jumps: row.jumps,
        delivery: row.delivery,
        clauses: row.clauses,
        claim: DeliveryPanelClaim::LiveConvertible,
        quote: row.quote,
        spreads: row.spreads,
        loadings,
        oas_reference: None,
    }
}
#[derive(Clone)]
struct RollingTrial {
    market: ConvertibleMarketSnapshot,
    jumps: CcbJumpModel,
    delivery: ConversionDeliveryPolicy,
    spreads: DeliverySpreads,
    thresholds: Vec<f64>,
}
fn trial(row: &CbRollingDeliveryPanelRow<'_>, x: &[f64]) -> Result<RollingTrial, CbPricingError> {
    let loadings = mapped(row.loadings);
    let (mut market, jumps, delivery, spreads) = delivery_trial(&legacy(row, &loadings), x)?;
    let mut thresholds: Vec<_> = owners(row.contract).into_iter().map(|(_, a)| a).collect();
    for (i, a) in thresholds.iter_mut().enumerate() {
        *a += ordered_sum(
            row.loadings
                .iter()
                .filter(|l| {
                    l.parameter == CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(i)
                })
                .map(|l| l.coefficient * x[l.column]),
        );
    }
    if row.loadings.iter().any(|l| matches!(l.parameter, CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(i) if i >= thresholds.len())) {
        return Err(delivery_fit_error("rolling owner index is not calls/puts/resets order"));
    }
    market.spot += ordered_sum(
        row.loadings
            .iter()
            .filter(|l| l.parameter == CbRollingDeliveryRiskParameter::Spot)
            .map(|l| l.coefficient * x[l.column]),
    );
    if let Some(s) = &mut market.equity_surface {
        s.spot = market.spot;
    }
    let (lo, hi) = row.numerics.positive_spot_bounds;
    if thresholds.iter().any(|a| !a.is_finite() || *a <= 0.0)
        || market.spot < lo
        || market.spot > hi
        || market
            .equity_surface
            .is_none_or(|s| s.flat_volatility > row.numerics.volatility_cap)
    {
        return Err(delivery_fit_error(
            "rolling trial outside threshold/physical grid domain",
        ));
    }
    Ok(RollingTrial {
        market,
        jumps,
        delivery,
        spreads,
        thresholds,
    })
}
fn geometry(
    row: &CbRollingDeliveryPanelRow<'_>,
    cfg: &CbRollingPanelCalibrationConfig,
) -> Result<EbPanelGeometry, CbPricingError> {
    validate_rolling_sessions(row.contract, row.future_sessions)?;
    let mut shared = cfg.solver.shared();
    shared.pide = row.numerics.pide;
    let mapped = mapped(row.loadings);
    let mut jumps = delivery_geometry(&legacy(row, &mapped), &shared)?;
    if let Some(reference) = row.oas_reference {
        let model = reference.jumps.unwrap_or_else(zero_jump);
        jumps.include(PreparedJumpGeometry::new(
            model,
            model,
            row.numerics.volatility_cap,
            &shared.pide,
        )?)?;
    }
    let n = row.numerics.pide.afv.spot_nodes;
    let (lo, hi) = row.numerics.positive_spot_bounds;
    if n < 3
        || !lo.is_finite()
        || !hi.is_finite()
        || lo <= 0.0
        || lo >= hi
        || !row.numerics.volatility_cap.is_finite()
        || row.numerics.volatility_cap < 0.0
    {
        return Err(delivery_fit_error("invalid rolling physical geometry"));
    }
    n.checked_add(1)
        .and_then(|n| n.checked_mul(4 * 33 * 48))
        .filter(|n| *n <= row.numerics.pide.afv.max_working_cells)
        .ok_or_else(|| CbPricingError::ResourceLimit("rolling panel geometry".into()))?;
    let mut points = vec![
        vec![0.0; shared.bounds.len()],
        shared.initial_shifts.clone(),
    ];
    let mut parameters: Vec<_> = row.loadings.iter().map(|l| l.parameter).collect();
    // Slab extrema also include cancellation between parallel and pillar shifts.
    parameters.extend(
        (0..row.market.discount_curve.times.len())
            .map(|i| CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::DiscountPillar(i))),
    );
    parameters.extend(
        (0..row
            .market
            .credit_curve
            .as_ref()
            .map_or(0, |c| c.hazard_rates.len()))
            .map(|i| CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::HazardPillar(i))),
    );
    for parameter in parameters {
        for upper in [false, true] {
            points.push(
                (0..shared.bounds.len())
                    .map(|j| {
                        let a = ordered_sum(
                            row.loadings
                                .iter()
                                .filter(|l| {
                                    l.column == j
                                        && (l.parameter == parameter
                                            || matches!(
                                                (parameter, l.parameter),
                                                (
                                                    CbRollingDeliveryRiskParameter::Market(
                                                        JumpRiskParameter::HazardPillar(_)
                                                    ),
                                                    CbRollingDeliveryRiskParameter::Market(
                                                        JumpRiskParameter::ParallelHazard
                                                    )
                                                ) | (
                                                    CbRollingDeliveryRiskParameter::Market(
                                                        JumpRiskParameter::DiscountPillar(_)
                                                    ),
                                                    CbRollingDeliveryRiskParameter::Market(
                                                        JumpRiskParameter::ParallelRate
                                                    )
                                                )
                                            ))
                                })
                                .map(|l| l.coefficient),
                        );
                        if (a >= 0.0) == upper {
                            shared.bounds[j].1
                        } else {
                            shared.bounds[j].0
                        }
                    })
                    .collect(),
            );
        }
    }
    let mut rate = 0.0_f64;
    let mut hazard = 0.0_f64;
    let mut carry = 0.0_f64;
    let mut spread = 0.0_f64;
    let mut intensity = 0.0_f64;
    let mut moment = 1.0_f64;
    let mut absorb = |t: &RollingTrial| -> Result<(), CbPricingError> {
        let d = &t.market.discount_curve;
        let mut bound = d.discounts[0].ln().abs() / d.times[0];
        for i in 1..d.times.len() {
            bound += (d.discounts[i].ln().abs() + d.discounts[i - 1].ln().abs())
                / (d.times[i] - d.times[i - 1]);
        }
        rate = rate.max(bound);
        hazard = hazard.max(
            t.market
                .credit_curve
                .as_ref()
                .map_or(0.0, |c| c.hazard_rates.iter().sum()),
        );
        carry = carry.max(
            t.market
                .borrow_curve
                .as_ref()
                .map_or(0.0, |c| c.values.iter().map(|b| b.abs()).sum::<f64>())
                + t.spreads.pending_borrow_shift.abs(),
        );
        spread = spread.max(t.spreads.liquidity_oas.abs());
        let (lambda, mean) = match t.jumps {
            CcbJumpModel::Merton {
                lambda,
                mu_j,
                sigma_j,
            } => (lambda, (mu_j + 0.5 * sigma_j * sigma_j).exp()),
            CcbJumpModel::Kou { lambda, eta_up, .. } => (lambda, eta_up / (eta_up - 1.0)),
        };
        intensity = intensity.max(lambda);
        moment = moment.max(mean);
        Ok(())
    };
    for point in points {
        absorb(&trial(row, &point)?)?;
    }
    if let Some(r) = row.oas_reference {
        let reference = CbRollingDeliveryPanelRow {
            market: r.market,
            jumps: r.jumps,
            delivery: r.delivery,
            clauses: r.clauses,
            spreads: r.spreads,
            loadings: &[],
            ..*row
        };
        if !r.bracket.0.is_finite() || !r.bracket.1.is_finite() || r.bracket.0 >= r.bracket.1 {
            return Err(delivery_fit_error("invalid rolling OAS bracket"));
        }
        for z in [r.bracket.0, r.bracket.1] {
            let mut t = trial(&reference, &[])?;
            t.spreads.liquidity_oas += z;
            absorb(&t)?;
        }
    }
    let spots: Vec<_> = std::iter::once(0.0)
        .chain((0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64))
        .collect();
    let drift = rate + carry + hazard + jumps.drift_bound.max(intensity * (2.0 + moment));
    let mut bound = 1.0_f64;
    for i in 1..spots.len() {
        let down = spots[i] - spots[i - 1];
        let up = if i + 1 < spots.len() {
            spots[i + 1] - spots[i]
        } else {
            down
        };
        bound = bound.max(
            row.numerics.volatility_cap.powi(2) * spots[i].powi(2) / (down * up)
                + drift * spots[i] / down.min(up)
                + hazard
                + intensity,
        );
    }
    let uniformization_rate = 1.25 * (bound + rate + spread + 1.0);
    if !uniformization_rate.is_finite() {
        return Err(delivery_fit_error("unrepresentable rolling parameter box"));
    }
    let mut coefficient_times = row.market.curve_knot_times(f64::INFINITY);
    if let Some(reference) = row.oas_reference {
        coefficient_times.extend(reference.market.curve_knot_times(f64::INFINITY));
    }
    coefficient_times.sort_by(f64::total_cmp);
    coefficient_times.dedup();
    Ok(EbPanelGeometry {
        spots,
        jumps,
        uniformization_rate,
        coefficient_times,
    })
}
fn price(
    row: &CbRollingDeliveryPanelRow<'_>,
    t: &RollingTrial,
    g: &EbPanelGeometry,
    risk: &[CbRollingDeliveryRiskParameter],
    features: (bool, bool),
    work: &mut [usize; 2],
) -> Result<CbRollingDeliveryPideReport, CbPricingError> {
    let mut counts = [work[0] as u64, work[1] as u64];
    let result = with_pide_work(
        &mut counts,
        [u64::MAX; 2],
        u64::MAX,
        "rolling calibration work",
        || {
            if matches!(row.instrument, CbRollingPanelInstrument::Anchor(_)) {
                crate::pide::charge_pide_work(1, 0)?;
            }
            rolling_price(
                row.contract,
                &t.market,
                Some(t.jumps),
                &t.delivery,
                row.clauses,
                t.spreads,
                row.numerics,
                &CbRollingDeliveryTangentRequest { parameters: risk },
                &t.thresholds,
                row.future_sessions,
                Some(g),
                features,
                match row.instrument {
                    CbRollingPanelInstrument::Bond => None,
                    CbRollingPanelInstrument::Anchor(a) => Some(a),
                },
                None,
            )
        },
    );
    *work = [
        usize::try_from(counts[0]).map_err(|_| delivery_fit_error("work overflow"))?,
        usize::try_from(counts[1]).map_err(|_| delivery_fit_error("work overflow"))?,
    ];
    result
}
fn native_quote(
    row: &CbRollingDeliveryPanelRow<'_>,
    value: f64,
    g: &EbPanelGeometry,
    work: &mut [usize; 2],
) -> Result<(f64, f64, DeliveryDerivativeStatus), CbPricingError> {
    let DeliveryFitQuote::Bond { quote, .. } = row.quote else {
        return Ok((value, 1.0, DeliveryDerivativeStatus::SmoothBranch));
    };
    if !matches!(row.instrument, CbRollingPanelInstrument::Bond) {
        return Err(delivery_fit_error("rolling anchors require cash quotes"));
    }
    if quote.convention != QuoteConvention::Oas {
        if !matches!(
            quote.convention,
            QuoteConvention::DirtyPrice | QuoteConvention::CleanPrice
        ) {
            return Err(delivery_fit_error("unsupported rolling quote convention"));
        }
        return Ok((
            model_quote_value(row.contract, value, quote.convention),
            100.0 / row.contract.spec.spec.face_per_unit,
            DeliveryDerivativeStatus::SmoothBranch,
        ));
    }
    let r = row
        .oas_reference
        .ok_or_else(|| delivery_fit_error("immutable rolling OAS reference required"))?;
    let reference = CbRollingDeliveryPanelRow {
        market: r.market,
        jumps: r.jumps,
        delivery: r.delivery,
        clauses: r.clauses,
        spreads: r.spreads,
        loadings: &[],
        ..*row
    };
    let base = trial(&reference, &[])?;
    let mut value_at = |z| -> Result<f64, CbPricingError> {
        let mut t = base.clone();
        t.spreads.liquidity_oas += z;
        let p = price(&reference, &t, g, &[], (true, true), work)?;
        Ok(p.valuation.model_price - value)
    };
    let (lo, hi) = r.bracket;
    if value_at(lo)? < 0.0 || value_at(hi)? > 0.0 {
        return Err(delivery_fit_error("rolling OAS quote outside bracket"));
    }
    let mut error = None;
    let root = brent_solve(
        |z| match value_at(z) {
            Ok(v) => v,
            Err(e) => {
                error = Some(e);
                f64::NAN
            }
        },
        lo,
        hi,
        1e-13,
        128,
    );
    if let Some(e) = error {
        return Err(e);
    }
    let z = root.map_err(|_| delivery_fit_error("rolling OAS inversion"))?;
    let mut t = base;
    t.spreads.liquidity_oas += z;
    let p = price(
        &reference,
        &t,
        g,
        &[CbRollingDeliveryRiskParameter::LiquidityOas],
        (true, true),
        work,
    )?;
    let slope = p.sensitivities[0]
        .price
        .ok_or_else(|| delivery_fit_error("unavailable rolling reference tangent"))?;
    if !slope.is_finite() || slope >= 0.0 {
        return Err(delivery_fit_error("nondecreasing rolling OAS reference"));
    }
    let status = p.sensitivities[0].status;
    Ok((z, 1.0 / slope, status))
}
fn evaluate(
    rows: &[CbRollingDeliveryPanelRow<'_>],
    cfg: &CbRollingPanelCalibrationConfig,
    grids: &[EbPanelGeometry],
    x: &[f64],
    work: &mut [usize; 2],
) -> Result<DeliveryEvaluation, CbPricingError> {
    let c = &cfg.solver;
    let mut e = DeliveryEvaluation {
        quotes: vec![],
        residuals: vec![],
        cash: vec![],
        jac: vec![],
        cash_jac: vec![],
        data: vec![],
        robust: vec![],
        status: vec![],
        objective: 0.0,
    };
    let mut losses = vec![];
    for (row, g) in rows.iter().zip(grids) {
        let t = trial(row, x)?;
        let mut parameters = vec![];
        for l in row.loadings {
            if !parameters.contains(&l.parameter) {
                parameters.push(l.parameter);
            }
        }
        let mut derivatives = vec![];
        let mut primal = None;
        let mut row_work = 0usize;
        for chunk in parameters.chunks(32).chain(if parameters.is_empty() {
            Some(&[][..])
        } else {
            None
        }) {
            let p = price(row, &t, g, chunk, (true, true), work)?;
            let pair = (p.valuation.model_price, p.valuation.bond_floor);
            if primal.is_some_and(|old: (f64, f64)| {
                (old.0 - pair.0).abs() > 1e-11 * (1.0 + pair.0.abs())
                    || (old.1 - pair.1).abs() > 1e-11 * (1.0 + pair.1.abs())
            }) {
                return Err(delivery_fit_error("rolling chunk changed primal"));
            }
            if primal.is_none() {
                primal = Some(pair);
            }
            row_work = row_work.checked_add(p.transport_work).ok_or_else(|| {
                CbPricingError::ResourceLimit("rolling chunk work overflow".into())
            })?;
            if row_work > row.numerics.pide.max_jump_work {
                return Err(CbPricingError::ResourceLimit(
                    "rolling primitive chunks exceed transport budget".into(),
                ));
            }
            derivatives.extend(p.sensitivities);
        }
        let (value, cash) = primal.unwrap();
        let (q, slope, quote_status) = native_quote(row, value, g, work)?;
        let mut jac = vec![0.0; x.len()];
        let mut cash_jac = jac.clone();
        let mut status = DeliveryDerivativeStatus::SmoothBranch;
        status = merge_delivery_status(status, quote_status);
        for l in row.loadings {
            let s = derivatives
                .iter()
                .find(|s| s.parameter == l.parameter)
                .unwrap();
            jac[l.column] += slope
                * l.coefficient
                * s.price
                    .ok_or_else(|| delivery_fit_error("nonsmooth rolling trial"))?;
            cash_jac[l.column] += l.coefficient
                * s.cash_component
                    .ok_or_else(|| delivery_fit_error("nonsmooth rolling cash trial"))?;
            status = merge_delivery_status(status, s.status);
        }
        let (target, weight, scale) = row.quote.data();
        let residual = (q - target) / scale;
        let delta = c.huber_delta.unwrap_or(f64::INFINITY);
        e.robust.push(if residual.abs() > delta {
            delta / residual.abs()
        } else {
            1.0
        });
        losses.push(
            weight
                * if residual.abs() > delta {
                    delta * (residual.abs() - 0.5 * delta)
                } else {
                    0.5 * residual * residual
                },
        );
        e.data.push(
            jac.iter()
                .zip(&c.scales)
                .map(|(j, d)| weight.sqrt() * j * d / scale)
                .collect(),
        );
        e.quotes.push(q);
        e.residuals.push(residual);
        e.cash.push(cash);
        e.jac.push(jac);
        e.cash_jac.push(cash_jac);
        e.status.push(status);
    }
    losses.extend(
        (0..x.len()).map(|j| {
            0.5 * c.prior_precision[j] * ((x[j] - c.prior_center[j]) / c.scales[j]).powi(2)
        }),
    );
    e.objective = ordered_sum(losses.into_iter());
    if !e.objective.is_finite() || e.data.iter().flatten().any(|v| !v.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(e)
}
pub fn calibrate_cb_rolling_delivery_panel_joint(
    rows: &[CbRollingDeliveryPanelRow<'_>],
    config: &CbRollingPanelCalibrationConfig,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    let shared = config.solver.shared();
    let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
    validate_delivery_fit_config(&quotes, &shared)?;
    if shared.bounds.is_empty()
        || rows
            .len()
            .checked_mul(shared.bounds.len())
            .is_none_or(|n| n > 1_000_000)
    {
        return Err(delivery_fit_error("invalid rolling panel size"));
    }
    let loadings = rows
        .iter()
        .map(|r| primitives(r, shared.bounds.len()))
        .collect::<Result<Vec<_>, _>>()?;
    let rows: Vec<_> = rows
        .iter()
        .zip(&loadings)
        .map(|(r, l)| CbRollingDeliveryPanelRow { loadings: l, ..*r })
        .collect();
    for row in &rows {
        if let DeliveryFitQuote::Bond { quote, .. } = row.quote {
            validate_joint_quote(&quote, &CbCalibrationObjective::default())?;
        }
    }
    let grids = rows
        .iter()
        .map(|r| geometry(r, config))
        .collect::<Result<Vec<_>, _>>()?;
    bounded_delivery_fit(&quotes, &shared, |x, refine, work| {
        if !refine {
            return evaluate(&rows, config, &grids, x, work);
        }
        let fine: Vec<_> = rows
            .iter()
            .map(|r| {
                let mut n = r.numerics.clone();
                n.pide.afv.spot_nodes = n
                    .pide
                    .afv
                    .spot_nodes
                    .checked_mul(2)
                    .and_then(|v| v.checked_sub(1))
                    .ok_or_else(|| delivery_fit_error("rolling refinement overflow"))?;
                n.pide.afv.time_steps = n
                    .pide
                    .afv
                    .time_steps
                    .checked_mul(2)
                    .ok_or_else(|| delivery_fit_error("rolling refinement overflow"))?;
                Ok(n)
            })
            .collect::<Result<_, CbPricingError>>()?;
        let rows: Vec<_> = rows
            .iter()
            .zip(&fine)
            .map(|(r, n)| CbRollingDeliveryPanelRow { numerics: n, ..*r })
            .collect();
        let grids = rows
            .iter()
            .map(|r| geometry(r, config))
            .collect::<Result<Vec<_>, _>>()?;
        evaluate(&rows, config, &grids, x, work)
    })
}

pub fn solve_cb_rolling_clause_delivery_basis(
    rows: &[CbRollingDeliveryPanelRow<'_>],
    config: &CbRollingClauseDeliveryBasisConfig,
) -> Result<CbRollingClauseDeliveryBasisReport, CbPricingError> {
    let (lo, hi) = config.attribution_oas_bracket;
    if !config.quote_tolerance.is_finite()
        || config.quote_tolerance <= 0.0
        || !lo.is_finite()
        || !hi.is_finite()
        || lo >= hi
    {
        return Err(delivery_fit_error(
            "invalid rolling basis tolerances/bracket",
        ));
    }
    let fit = calibrate_cb_rolling_delivery_panel_joint(rows, &config.calibration)?;
    if rows
        .iter()
        .zip(&fit.model_quotes)
        .any(|(r, q)| (q - r.quote.data().0).abs() > config.quote_tolerance)
    {
        return Err(delivery_fit_error(
            "rolling basis quote tolerance not achieved",
        ));
    }
    let mut attribution = vec![];
    for (row_index, row) in rows.iter().enumerate() {
        if !matches!(row.instrument, CbRollingPanelInstrument::Bond) {
            continue;
        }
        let loadings = primitives(row, config.calibration.solver.bounds.len())?;
        let row = CbRollingDeliveryPanelRow {
            loadings: &loadings,
            ..*row
        };
        let g = geometry(&row, &config.calibration)?;
        let full = trial(&row, &fit.fitted_shifts)?;
        let mut immediate = row.contract.clone();
        immediate.spec.spec.conversion.settlement_lag_days = 0;
        immediate
            .spec
            .spec
            .conversion_settlement
            .settlement_lag_days = 0;
        let immediate_row = CbRollingDeliveryPanelRow {
            contract: &immediate,
            ..row
        };
        let mut stage = full.clone();
        stage.spreads = DeliverySpreads::default();
        let mut stage_values = [0.0; 5];
        stage_values[0] = price(&immediate_row, &stage, &g, &[], (false, false), &mut [0; 2])?
            .valuation
            .model_price;
        stage_values[1] = price(&immediate_row, &stage, &g, &[], (true, false), &mut [0; 2])?
            .valuation
            .model_price;
        for (i, (call, alpha)) in owners(row.contract).into_iter().enumerate() {
            if call {
                stage.thresholds[i] = alpha;
            }
        }
        stage_values[2] = price(&immediate_row, &stage, &g, &[], (true, true), &mut [0; 2])?
            .valuation
            .model_price;
        stage.thresholds = full.thresholds.clone();
        stage_values[3] = price(&immediate_row, &stage, &g, &[], (true, true), &mut [0; 2])?
            .valuation
            .model_price;
        stage_values[4] = price(&row, &full, &g, &[], (true, true), &mut [0; 2])?
            .valuation
            .model_price;
        let strip: Vec<_> = row
            .contract
            .event_book
            .events
            .iter()
            .filter(|e| {
                e.date >= row.contract.valuation_date
                    && matches!(
                        e.kind,
                        crate::events::EventKind::Coupon | crate::events::EventKind::Redemption
                    )
            })
            .map(|e| {
                (
                    (e.date - row.contract.valuation_date) as f64 / 365.0,
                    e.cash_amount,
                )
            })
            .collect();
        if strip.iter().any(|(_, c)| !c.is_finite() || *c < 0.0)
            || !strip.iter().any(|(t, c)| *t > 0.0 && *c > 0.0)
        {
            return Err(delivery_fit_error(
                "debt reference requires positive future promised cashflows",
            ));
        }
        let c0 = ordered_sum(strip.iter().filter(|(t, _)| *t == 0.0).map(|(_, c)| *c));
        let reference = |z: f64| {
            ordered_sum(
                strip
                    .iter()
                    .map(|(t, c)| c * full.market.discount_factor(*t) * (-z * t).exp()),
            )
        };
        let derivative = |z: f64| {
            ordered_sum(
                strip
                    .iter()
                    .map(|(t, c)| -t * c * full.market.discount_factor(*t) * (-z * t).exp()),
            )
        };
        let mut stage_debt_equivalent_oas = [0.0; 5];
        for (j, &v) in stage_values.iter().enumerate() {
            if !v.is_finite()
                || v <= c0
                || !reference(lo).is_finite()
                || !reference(hi).is_finite()
                || reference(lo) < v
                || reference(hi) > v
            {
                return Err(delivery_fit_error(
                    "stage outside positive debt-equivalent strip bracket",
                ));
            }
            let z = brent_solve(|z| reference(z) - v, lo, hi, 1e-14, 128)
                .map_err(|_| delivery_fit_error("debt-equivalent OAS inversion"))?;
            if !derivative(z).is_finite() || derivative(z) >= 0.0 {
                return Err(delivery_fit_error("singular debt-equivalent strip"));
            }
            stage_debt_equivalent_oas[j] = z;
        }
        let differences = |a: [f64; 5]| [a[0], a[1] - a[0], a[2] - a[1], a[3] - a[2], a[4] - a[3]];
        let price_components = differences(stage_values);
        let spread_components = differences(stage_debt_equivalent_oas);
        attribution.push(CbRollingClauseDeliveryAttribution {
            row_index,
            stages: [
                CbRollingBasisStage::StraightDebt,
                CbRollingBasisStage::ImmediateConversionCB,
                CbRollingBasisStage::RollingTriggerClauseCB,
                CbRollingBasisStage::DelayedCallThresholdCB,
                CbRollingBasisStage::FullDeliveryLiquidityCB,
            ],
            stage_values,
            price_components,
            stage_debt_equivalent_oas,
            spread_components,
            price_identity_residual: (ordered_sum(price_components.into_iter()) - stage_values[4])
                .abs(),
            spread_identity_residual: (ordered_sum(spread_components.into_iter())
                - stage_debt_equivalent_oas[4])
                .abs(),
        });
    }
    let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
    let quote_sensitivities = delivery_quote_inverse(
        &fit,
        &quotes,
        &config.calibration.solver,
        config.quote_tolerance,
    );
    Ok(CbRollingClauseDeliveryBasisReport {
        fit,
        quote_sensitivities,
        attribution,
    })
}
