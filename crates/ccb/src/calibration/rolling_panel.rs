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
    /// Independent issuer survival or credit zero coupon, equity
    /// forward or call. Use cash quotes and market or spot loadings.
    /// The template bond's redemption does not settle the anchor.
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
    Ok(bond_halt_queue_panel::grouped_loadings(
        row.loadings
            .iter()
            .map(|l| (l.column, l.parameter, l.coefficient)),
        n,
    )
    .map_err(|e| delivery_fit_error(&e.to_string()))?
    .into_iter()
    .map(|(column, parameter, coefficient)| CbRollingPanelLoading {
        column,
        parameter,
        coefficient,
    })
    .collect())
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
        || !market.spot.is_finite()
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
    if matches!(row.instrument, CbRollingPanelInstrument::Anchor(_))
        && row.loadings.iter().any(|l| {
            !matches!(
                l.parameter,
                CbRollingDeliveryRiskParameter::Market(_) | CbRollingDeliveryRiskParameter::Spot
            )
        })
    {
        return Err(delivery_fit_error(
            "bond-specific loading on rolling anchor",
        ));
    }
    let mut shared = cfg.solver.shared();
    shared.pide = row.numerics.pide;
    let mapped = mapped(row.loadings);
    let (extrema, mut jumps) = delivery_geometry(&legacy(row, &mapped), &shared)?;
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
    if !row.numerics.volatility_cap.is_finite() || row.numerics.volatility_cap < 0.0 {
        return Err(delivery_fit_error("invalid rolling physical geometry"));
    }
    n.checked_add(1)
        .and_then(|n| n.checked_mul(4 * 33 * 48))
        .filter(|n| *n <= row.numerics.pide.afv.max_working_cells)
        .ok_or_else(|| CbPricingError::ResourceLimit("rolling panel geometry".into()))?;
    let spots = rolling_spot_grid(row.numerics)?;
    let base = trial(row, &vec![0.0; shared.bounds.len()])?;
    for group in row.loadings.chunk_by(|a, b| a.parameter == b.parameter) {
        use CbRollingDeliveryRiskParameter::{OwnerThresholdMultiplier, Spot};
        let parameter = group[0].parameter;
        if !matches!(parameter, Spot | OwnerThresholdMultiplier(_)) {
            continue;
        }
        let [lower, upper] = delivery_panel::loading_range(
            &shared.bounds,
            group.iter().map(|l| (l.column, l.coefficient)),
        )?;
        let valid = match parameter {
            Spot => base.market.spot + lower >= lo && base.market.spot + upper <= hi,
            OwnerThresholdMultiplier(i) => base
                .thresholds
                .get(i)
                .is_some_and(|&a| a + lower > 0.0 && (a + upper).is_finite()),
            _ => true,
        };
        if !valid {
            return Err(delivery_fit_error(
                "rolling parameter box exceeds the physical domain",
            ));
        }
    }
    let analytic = matches!(
        row.instrument,
        CbRollingPanelInstrument::Anchor(
            EbTwoNameAnchor::Survival { .. }
                | EbTwoNameAnchor::CreditZeroCoupon { .. }
                | EbTwoNameAnchor::EquityCall { time: 0.0, .. }
                | EbTwoNameAnchor::EquityForward { time: 0.0 }
        )
    );
    let mut rate = 0.0_f64;
    // A parallel shift preserves the slope ordering. Independent pillar
    // shifts also require the two opposite endpoint combinations.
    if row.loadings.iter().any(|l| {
        matches!(
            l.parameter,
            CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::DiscountPillar(_))
        )
    }) {
        let [lo, hi] = extrema.each_ref().map(|x| &x.0.discount_curve);
        for i in 1..lo.times.len() {
            let dt = lo.times[i] - lo.times[i - 1];
            for (a, b) in [(lo, hi), (hi, lo)] {
                rate = rate.max((a.discounts[i - 1].ln() - b.discounts[i].ln()).abs() / dt);
            }
        }
    }
    let mut hazard = 0.0_f64;
    let mut carry = 0.0_f64;
    let mut spread = 0.0_f64;
    let mut intensity = 0.0_f64;
    let mut moment = 1.0_f64;
    let mut absorb = |market: &ConvertibleMarketSnapshot,
                      jumps: CcbJumpModel,
                      spreads: DeliverySpreads|
     -> Result<(), CbPricingError> {
        if market
            .equity_surface
            .is_none_or(|s| s.flat_volatility > row.numerics.volatility_cap)
        {
            return Err(delivery_fit_error(
                "rolling volatility exceeds fixed geometry cap",
            ));
        }
        if analytic {
            return Ok(());
        }
        let mut start = 0.0;
        for &end in &market.discount_curve.times {
            rate = rate.max(market.instantaneous_rate(start, end).abs());
            start = end;
        }
        hazard = hazard.max(
            market
                .credit_curve
                .as_ref()
                .map_or(0.0, |c| c.hazard_rates.iter().sum()),
        );
        carry = carry.max(
            market
                .borrow_curve
                .as_ref()
                .map_or(0.0, |c| c.values.iter().map(|b| b.abs()).sum::<f64>())
                + spreads.pending_borrow_shift.abs(),
        );
        spread = spread.max(spreads.liquidity_oas.abs());
        let (lambda, mean) = match jumps {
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
    absorb(&base.market, base.jumps, base.spreads)?;
    for (market, law, _, spreads) in extrema {
        absorb(&market, law, spreads)?;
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
        let t = trial(&reference, &[])?;
        for z in [r.bracket.0, r.bracket.1] {
            let mut spreads = t.spreads;
            spreads.liquidity_oas += z;
            absorb(&t.market, t.jumps, spreads)?;
        }
    }
    if analytic {
        return Ok(EbPanelGeometry {
            spots,
            jumps,
            uniformization_rate: 1.0,
            coefficient_times: vec![],
        });
    }
    let drift = rate + carry + hazard + jumps.drift_bound.max(intensity * (2.0 + moment));
    let mut bound = 1.0_f64;
    for i in 1..spots.len() {
        let down = spots[i] - spots[i - 1];
        let up = if i + 1 < spots.len() {
            spots[i + 1] - spots[i]
        } else {
            down
        };
        let sigma = row.numerics.volatility_cap;
        let scaled_down = spots[i] / down;
        let scaled_up = spots[i] / up;
        let diffusion = (sigma * scaled_down) * (sigma * scaled_up);
        bound = bound.max(diffusion + drift * scaled_down.max(scaled_up) + hazard + intensity);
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
) -> Result<(f64, (f64, f64), DeliveryDerivativeStatus), CbPricingError> {
    let DeliveryFitQuote::Bond { quote, .. } = row.quote else {
        return Ok((value, (1.0, 1.0), DeliveryDerivativeStatus::SmoothBranch));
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
            (100.0, row.contract.spec.spec.face_per_unit),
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
    let mut t = trial(&reference, &[])?;
    let (lo, hi) = r.bracket;
    let z = delivery_panel::delivery_oas_root(r.bracket, |z| {
        t.spreads.liquidity_oas = r.spreads.liquidity_oas + z;
        let p = price(&reference, &t, g, &[], (true, true), work)?;
        let residual = p.valuation.model_price - value;
        if (z == lo && residual < 0.0) || (z == hi && residual > 0.0) {
            return Err(delivery_fit_error("rolling OAS quote outside bracket"));
        }
        Ok(residual)
    })?;
    t.spreads.liquidity_oas = r.spreads.liquidity_oas + z;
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
    Ok((z, (1.0, slope), status))
}
fn evaluate(
    rows: &[CbRollingDeliveryPanelRow<'_>],
    cfg: &CbDeliveryCalibrationConfig,
    grids: &[EbPanelGeometry],
    x: &[f64],
    work: &mut [usize; 2],
) -> Result<DeliveryEvaluation, CbPricingError> {
    use delivery_panel::PanelValue;
    let mut e = DeliveryEvaluation::default();
    for (row, g) in rows.iter().zip(grids) {
        let t = trial(row, x)?;
        let groups = row.loadings.chunk_by(|a, b| a.parameter == b.parameter);
        let parameters: Vec<_> = groups.clone().map(|g| g[0].parameter).collect();
        let mut value =
            PanelValue::evaluate(&parameters, row.numerics.pide.max_jump_work, |risk| {
                let p = price(row, &t, g, risk, (true, true), work)?;
                let mut status = DeliveryDerivativeStatus::SmoothBranch;
                let mut derivatives = Vec::with_capacity(p.sensitivities.len());
                for s in p.sensitivities {
                    status = merge_delivery_status(status, s.status);
                    derivatives.push((
                        s.price
                            .ok_or_else(|| delivery_fit_error("nonsmooth rolling trial"))?,
                        s.cash_component
                            .ok_or_else(|| delivery_fit_error("nonsmooth rolling cash trial"))?,
                    ));
                }
                Ok(PanelValue {
                    price: p.valuation.model_price,
                    cash: p.valuation.bond_floor,
                    status,
                    derivatives,
                    work: p.transport_work,
                })
            })?;
        let (q, (numerator, denominator), quote_status) = native_quote(row, value.price, g, work)?;
        let slope = numerator / denominator;
        // Keep the ordinary reduction order, delaying the division if
        // the standalone quote conversion cannot be represented.
        let (scale, divisor) = if slope.is_normal() {
            (slope, 1.0)
        } else {
            (numerator, denominator)
        };
        value.status = merge_delivery_status(value.status, quote_status);
        let terms = groups.zip(&value.derivatives).flat_map(|(group, &(p, c))| {
            group.iter().map(move |l| {
                (
                    l.column,
                    bond_halt_queue_panel::panel_jacobian(scale, l.coefficient, p, divisor),
                    l.coefficient * c,
                )
            })
        });
        e.record(q, &value, x.len(), terms);
    }
    Ok(e.finish(rows.iter().map(|r| r.quote), cfg, x))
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
    let grids = rows
        .iter()
        .map(|r| geometry(r, config))
        .collect::<Result<Vec<_>, _>>()?;
    bounded_delivery_fit(&quotes, &shared, |x, refine, work| {
        if !refine {
            return evaluate(&rows, &shared, &grids, x, work);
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
        evaluate(&rows, &shared, &grids, x, work)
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
        let stage_debt_equivalent_oas = eb_rolling_panel::debt_reference_oas(
            row.contract,
            &full.market,
            &stage_values,
            true,
            (lo, hi),
        )?;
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
