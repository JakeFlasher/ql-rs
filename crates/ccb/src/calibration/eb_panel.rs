//! Additive row loadings in marginal/common hazard coordinates. Numerical
//! geometry is fixed per row; rank diagnostics use only the data Jacobian.
use super::*;
use crate::pide::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbTwoNameFitParameter {
    FlatVolatility,
    IssuerMarginalHazardPillar(usize),
    UnderlyingMarginalHazardPillar(usize),
    CoJumpHazardPillar(usize),
    IssuerOnlyStockLoss,
    LiveCashRecovery,
    PendingCashRecovery,
    LiquidityOas,
    PendingBorrow,
    JumpIntensity,
    MertonMean,
    MertonStdDev,
    KouUpProbability,
    KouUpDecay,
    KouDownDecay,
    Pledge(EbPledgeRiskParameter),
}
#[derive(Clone, Copy, Debug)]
pub struct EbTwoNameParameterLoading {
    pub column: usize,
    pub parameter: EbTwoNameFitParameter,
    pub coefficient: f64,
}
#[derive(Clone, Copy)]
pub enum EbTwoNamePanelInstrument<'a> {
    Bond(EbTwoNameClaim<'a>),
    Anchor(EbTwoNameAnchor),
}
#[derive(Clone, Copy)]
pub struct EbTwoNameOasReference<'a> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub model: &'a EbTwoNameJumpModel,
    pub delivery: &'a EbTwoNameDeliveryPolicy,
    pub pledge: Option<&'a EbPledgeCloseoutTerms>,
    pub spreads: DeliverySpreads,
    pub bracket: (f64, f64),
}
#[derive(Clone, Copy)]
pub struct EbTwoNameDeliveryPanelRow<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub model: &'a EbTwoNameJumpModel,
    pub delivery: &'a EbTwoNameDeliveryPolicy,
    pub pledge: Option<&'a EbPledgeCloseoutTerms>,
    pub clauses: &'a DeliveryClauseConfig,
    pub spreads: DeliverySpreads,
    pub instrument: EbTwoNamePanelInstrument<'a>,
    pub quote: DeliveryFitQuote,
    pub loadings: &'a [EbTwoNameParameterLoading],
    pub oas_reference: Option<EbTwoNameOasReference<'a>>,
}
pub struct EbTwoNameDeliveryCalibrationConfig {
    pub solver: CbHybridDeliveryCalibrationConfig,
    pub numerics: EbTwoNamePideConfig,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbPledgeBasisAxis {
    LiveCoverage,
    LiquidationHaircut,
    PendingSegregatedFraction,
}
pub struct EbTwoNameBasisConfig {
    pub calibration: EbTwoNameDeliveryCalibrationConfig,
    pub pledge_axis: EbPledgeBasisAxis,
    pub quote_tolerance: f64,
    pub attribution_oas_bracket: (f64, f64),
}
pub struct EbTwoNameSpreadAttribution {
    pub row_index: usize,
    pub stage_values: [f64; 5],
    pub price_components: [f64; 5],
    pub stage_debt_equivalent_oas: [f64; 5],
    pub spread_components: [f64; 5],
    pub price_identity_residual: f64,
    pub spread_identity_residual: f64,
}
pub struct EbTwoNameBasisReport {
    pub fit: CbDeliveryCalibrationReport,
    pub fitted_basis_coordinates: [f64; 3],
    pub quote_sensitivities: Option<Vec<[f64; 3]>>,
    pub attribution: Vec<EbTwoNameSpreadAttribution>,
}
#[derive(Clone)]
struct Trial {
    market: ConvertibleMarketSnapshot,
    model: EbTwoNameJumpModel,
    delivery: EbTwoNameDeliveryPolicy,
    pledge: Option<EbPledgeCloseoutTerms>,
    spreads: DeliverySpreads,
}
impl EbTwoNameFitParameter {
    fn directions(self) -> Vec<(EbTwoNameRiskParameter, f64)> {
        use EbTwoNameFitParameter as F;
        use EbTwoNameRiskParameter as R;
        vec![(
            match self {
                F::FlatVolatility => R::FlatVolatility,
                F::IssuerMarginalHazardPillar(k) => R::IssuerIntensityPillar(k),
                F::UnderlyingMarginalHazardPillar(k) => R::UnderlyingIntensityPillar(k),
                F::CoJumpHazardPillar(k) => {
                    return vec![
                        (R::CommonIntensityPillar(k), 1.0),
                        (R::IssuerIntensityPillar(k), -1.0),
                        (R::UnderlyingIntensityPillar(k), -1.0),
                    ];
                }
                F::IssuerOnlyStockLoss => R::IssuerOnlyStockLoss,
                F::LiveCashRecovery => R::LiveCashRecovery,
                F::PendingCashRecovery => R::PendingCashRecovery,
                F::LiquidityOas => R::LiquidityOas,
                F::PendingBorrow => R::PendingBorrow,
                F::JumpIntensity => R::JumpIntensity,
                F::MertonMean => R::MertonMean,
                F::MertonStdDev => R::MertonStdDev,
                F::KouUpProbability => R::KouUpProbability,
                F::KouUpDecay => R::KouUpDecay,
                F::KouDownDecay => R::KouDownDecay,
                F::Pledge(_) => return vec![],
            },
            1.0,
        )]
    }
}
fn trial(row: &EbTwoNameDeliveryPanelRow<'_>, x: &[f64]) -> Result<Trial, CbPricingError> {
    let mut t = Trial {
        market: row.market.clone(),
        model: row.model.clone(),
        delivery: *row.delivery,
        pledge: row.pledge.cloned(),
        spreads: row.spreads,
    };
    let mut primitive: Vec<(EbTwoNameRiskParameter, Vec<f64>)> = vec![];
    let mut pledged: Vec<(EbPledgeRiskParameter, Vec<f64>)> = vec![];
    let mut hazards = vec![vec![Vec::<f64>::new(); row.model.intensities.common.len()]; 3];
    for l in row.loadings {
        if l.column >= x.len() || !l.coefficient.is_finite() {
            return Err(delivery_fit_error("invalid EB loading"));
        }
        let hazard = match l.parameter {
            EbTwoNameFitParameter::IssuerMarginalHazardPillar(k) => Some((0, k)),
            EbTwoNameFitParameter::UnderlyingMarginalHazardPillar(k) => Some((1, k)),
            EbTwoNameFitParameter::CoJumpHazardPillar(k) => Some((2, k)),
            _ => None,
        };
        if let Some((name, k)) = hazard {
            hazards[name]
                .get_mut(k)
                .ok_or_else(|| delivery_fit_error("EB hazard pillar"))?
                .push(l.coefficient * x[l.column]);
            continue;
        }
        if let EbTwoNameFitParameter::Pledge(p) = l.parameter {
            if let Some((_, v)) = pledged.iter_mut().find(|(q, _)| *q == p) {
                v.push(l.coefficient * x[l.column]);
            } else {
                pledged.push((p, vec![l.coefficient * x[l.column]]));
            }
        }
        for (p, a) in l.parameter.directions() {
            if let Some((_, v)) = primitive.iter_mut().find(|(q, _)| *q == p) {
                v.push(a * l.coefficient * x[l.column]);
            } else {
                primitive.push((p, vec![a * l.coefficient * x[l.column]]));
            }
        }
    }
    for k in 0..row.model.intensities.common.len() {
        if hazards.iter().all(|h| h[k].is_empty()) {
            continue;
        }
        let base = &row.model.intensities;
        let h_i = base
            .issuer_only
            .get(k)
            .ok_or_else(|| delivery_fit_error("issuer pillar shape"))?
            + base.common[k]
            + ordered_sum(hazards[0][k].iter().copied());
        let h_u = base
            .underlying_only
            .get(k)
            .ok_or_else(|| delivery_fit_error("underlying pillar shape"))?
            + base.common[k]
            + ordered_sum(hazards[1][k].iter().copied());
        let common = base.common[k] + ordered_sum(hazards[2][k].iter().copied());
        let marked = &mut t.model.intensities;
        marked.common[k] = common;
        marked.issuer_only[k] = h_i - common;
        marked.issuer_only[k] += h_i - (marked.issuer_only[k] + common);
        marked.underlying_only[k] = h_u - common;
        marked.underlying_only[k] += h_u - (marked.underlying_only[k] + common);
    }
    for (p, v) in primitive {
        let shift = ordered_sum(v.into_iter());
        match p {
            EbTwoNameRiskParameter::LiquidityOas => t.spreads.liquidity_oas += shift,
            EbTwoNameRiskParameter::PendingBorrow => t.spreads.pending_borrow_shift += shift,
            _ => eb_rolling_panel::shift_market(
                &mut t.market,
                &mut t.model,
                Some(&mut t.delivery),
                p,
                shift,
            )?,
        }
    }
    for (p, v) in pledged {
        let z = t
            .pledge
            .as_mut()
            .ok_or_else(|| delivery_fit_error("pledge loading without pledge"))?;
        let field = match p {
            EbPledgeRiskParameter::LiveCoverage => &mut z.live_coverage,
            EbPledgeRiskParameter::LiquidationHaircut => &mut z.liquidation_haircut,
            EbPledgeRiskParameter::PendingSegregatedFraction => &mut z.pending_segregated_fraction,
            EbPledgeRiskParameter::PendingUnsecuredRecovery => &mut z.pending_unsecured_recovery,
            EbPledgeRiskParameter::PendingFixedCashRecovery => &mut z.pending_fixed_cash_recovery,
        };
        *field += ordered_sum(v.into_iter());
    }
    Ok(t)
}
fn geometry(
    row: &EbTwoNameDeliveryPanelRow<'_>,
    cfg: &EbTwoNameDeliveryCalibrationConfig,
) -> Result<EbPanelGeometry, CbPricingError> {
    use EbTwoNameFitParameter as F;
    use EbTwoNameRiskParameter as P;
    row.market.validate_for_pricing()?;
    let coefficients: Vec<_> = row
        .loadings
        .iter()
        .flat_map(|l| {
            l.parameter
                .directions()
                .into_iter()
                .map(move |(p, a)| (l.column, p, a * l.coefficient))
        })
        .collect();
    eb_rolling_panel::validate_hazard_box(
        row.model,
        &cfg.solver.bounds,
        coefficients.iter().copied(),
    )?;
    if let Some(pledge) = row.pledge {
        pledge.validate(row.model, row.delivery)?;
    }
    let base = trial(row, &vec![0.0; cfg.solver.bounds.len()])?;
    // Use the physical loading itself. A unit perturbation can round to
    // zero at the base level even if a box endpoint violates the domain.
    let range = |f: F, x: f64, l: f64, u: f64| {
        let [lo, hi] = delivery_panel::loading_range(
            &cfg.solver.bounds,
            row.loadings
                .iter()
                .filter_map(|a| (a.parameter == f).then_some((a.column, a.coefficient))),
        )?
        .map(|v| x + v);
        if !lo.is_finite() || !hi.is_finite() || lo < l || hi > u {
            return Err(delivery_fit_error(
                "EB parameter box violates affine physical domain",
            ));
        }
        Ok([lo, hi])
    };
    let positive = |p, v| range(p, v, 0.0, f64::INFINITY);
    let unrestricted = |p, v| range(p, v, f64::NEG_INFINITY, f64::INFINITY);
    let fraction = |p, v| range(p, v, 0.0, 1.0);
    let sigma = positive(
        F::FlatVolatility,
        base.market
            .equity_surface
            .map_or(0.0, |s| s.flat_volatility),
    )?[1];
    let oas = unrestricted(F::LiquidityOas, base.spreads.liquidity_oas)?;
    let borrow = unrestricted(F::PendingBorrow, base.spreads.pending_borrow_shift)?;
    fraction(F::IssuerOnlyStockLoss, base.model.issuer_only_stock_loss)?;
    match base.model.live_default {
        EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => {
            fraction(F::LiveCashRecovery, recovery)?;
        }
        EbLiveDefaultSettlement::GreaterOfCashAndShares {
            cash_recovery,
            fraction_of_conversion_shares,
        } => {
            fraction(F::LiveCashRecovery, cash_recovery)?;
            if !(0.0..=1.0).contains(&fraction_of_conversion_shares) {
                return Err(delivery_fit_error("invalid EB live share fraction"));
            }
        }
        EbLiveDefaultSettlement::PostDefaultShares {
            fraction_of_conversion_shares,
        } => {
            if !(0.0..=1.0).contains(&fraction_of_conversion_shares) {
                return Err(delivery_fit_error("invalid EB live share fraction"));
            }
        }
    }
    let pending = match base.delivery.issuer_default {
        EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => recovery,
        EbPendingIssuerDefault::SegregatedShares {
            fixed_cash_recovery,
        } => fixed_cash_recovery,
    };
    range(
        F::PendingCashRecovery,
        pending,
        0.0,
        if base.pledge.is_some() { 0.0 } else { 1.0 },
    )?;
    if let Some(p) = &base.pledge {
        use EbPledgeRiskParameter as R;
        positive(F::Pledge(R::LiveCoverage), p.live_coverage)?;
        fraction(F::Pledge(R::LiquidationHaircut), p.liquidation_haircut)?;
        fraction(
            F::Pledge(R::PendingSegregatedFraction),
            p.pending_segregated_fraction,
        )?;
        fraction(
            F::Pledge(R::PendingUnsecuredRecovery),
            p.pending_unsecured_recovery,
        )?;
        fraction(
            F::Pledge(R::PendingFixedCashRecovery),
            p.pending_fixed_cash_recovery,
        )?;
    }
    let [low, high] = match base.model.nondefault_jumps {
        Some(CcbJumpModel::Merton {
            lambda,
            mu_j,
            sigma_j,
        }) => {
            let lambda = positive(F::JumpIntensity, lambda)?;
            let mu = unrestricted(F::MertonMean, mu_j)?;
            let sig = positive(F::MertonStdDev, sigma_j)?;
            [0, 1].map(|i| CcbJumpModel::Merton {
                lambda: lambda[i],
                mu_j: mu[i],
                sigma_j: sig[i],
            })
        }
        Some(CcbJumpModel::Kou {
            lambda,
            p_up,
            eta_up,
            eta_down,
        }) => {
            let lambda = positive(F::JumpIntensity, lambda)?;
            let p = fraction(F::KouUpProbability, p_up)?;
            let up = positive(F::KouUpDecay, eta_up)?;
            let down = positive(F::KouDownDecay, eta_down)?;
            if up[0] <= 1.0 || down[0] <= 0.0 {
                return Err(delivery_fit_error("invalid EB jump decay box"));
            }
            [0, 1].map(|i| CcbJumpModel::Kou {
                lambda: lambda[i],
                p_up: p[i],
                eta_up: up[i],
                eta_down: down[i],
            })
        }
        None => [zero_jump(); 2],
    };
    let mut hazard = 0.0;
    for (pillar, curve) in [
        (
            P::IssuerIntensityPillar as fn(usize) -> P,
            &row.model.intensities.issuer_only,
        ),
        (
            P::UnderlyingIntensityPillar,
            &row.model.intensities.underlying_only,
        ),
        (P::CommonIntensityPillar, &row.model.intensities.common),
    ] {
        for (k, &h) in curve.iter().enumerate() {
            let max_shift = delivery_panel::loading_range(
                &cfg.solver.bounds,
                coefficients
                    .iter()
                    .filter_map(|&(j, p, a)| (p == pillar(k)).then_some((j, a))),
            )?[1];
            hazard += h + max_shift;
        }
    }
    let n = &cfg.numerics;
    if n.spot_nodes < 3 || !n.log_half_width.is_finite() || n.log_half_width <= 0.0 {
        return Err(delivery_fit_error("invalid EB grid"));
    }
    n.spot_nodes
        .checked_add(1)
        .and_then(|size| size.checked_mul(4 * 33 * 48))
        .filter(|size| *size <= n.max_working_cells)
        .ok_or_else(|| CbPricingError::ResourceLimit("EB panel grid budget".into()))?;
    let mut scale = row
        .contract
        .spec
        .spec
        .conversion
        .initial_price
        .max(row.market.spot)
        .max(1.0);
    if let EbTwoNamePanelInstrument::Anchor(EbTwoNameAnchor::EquityCall { strike, .. }) =
        row.instrument
    {
        scale = scale.max(strike);
    }
    scale += row.market.dividends.iter().map(|d| d.amount).sum::<f64>();
    let width = (n.log_half_width.exp() + 8.0).ln();
    let spots: Vec<_> =
        std::iter::once(0.0)
            .chain((0..n.spot_nodes).map(|i| {
                scale * (-width + 2.0 * width * i as f64 / (n.spot_nodes - 1) as f64).exp()
            }))
            .collect();
    let jump_cfg = JumpAfvPideConfig {
        jump_nodes: n.jump_nodes,
        jump_tail_tolerance: n.jump_tail_tolerance,
        ..Default::default()
    };
    let jumps = PreparedJumpGeometry::new(low, high, sigma, &jump_cfg)?;
    let jump_bound = match high {
        CcbJumpModel::Merton {
            lambda,
            mu_j,
            sigma_j,
        } => lambda * (2.0 + (mu_j + 0.5 * sigma_j * sigma_j).exp()),
        CcbJumpModel::Kou { lambda, .. } => {
            if let CcbJumpModel::Kou { eta_up, .. } = low {
                lambda * (2.0 + eta_up / (eta_up - 1.0))
            } else {
                0.0
            }
        }
    };
    let contract_horizon =
        (row.contract.spec.spec.maturity_date - row.market.valuation_date) as f64 / 365.0;
    let horizon = match row.instrument {
        EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::FrozenDelivery { delivery, .. }) => {
            contract_horizon
                .max((delivery.settlement_date - row.market.valuation_date) as f64 / 365.0)
        }
        EbTwoNamePanelInstrument::Anchor(anchor) => match anchor {
            EbTwoNameAnchor::Survival { time, .. }
            | EbTwoNameAnchor::JointSurvival { time }
            | EbTwoNameAnchor::CreditZeroCoupon { time, .. }
            | EbTwoNameAnchor::EquityCall { time, .. }
            | EbTwoNameAnchor::EquityForward { time } => contract_horizon.max(time),
        },
        _ => contract_horizon,
    };
    let mut times = vec![0.0, horizon.max(1e-8)];
    times.extend(row.market.curve_knot_times(horizon));
    times.sort_by(f64::total_cmp);
    times.dedup();
    let rates = times
        .windows(2)
        .map(|w| {
            row.market.instantaneous_rate(w[0], w[1]).abs()
                + row.market.average_borrow_rate(w[0], w[1]).abs()
        })
        .fold(0.0, f64::max);
    let drift = rates + hazard + jump_bound + borrow[0].abs().max(borrow[1].abs());
    let mut bound = 1.0_f64;
    for i in 1..spots.len() {
        let s = spots[i];
        let down = s - spots[i - 1];
        let up = if i + 1 < spots.len() {
            spots[i + 1] - s
        } else {
            down
        };
        bound = bound.max(
            sigma.powi(2) * s * s / (down * up) + drift * s / down.min(up) + hazard + jump_bound,
        );
    }
    let uniformization_rate = 1.25 * (bound + rates + oas[0].abs().max(oas[1].abs()) + 1.0);
    if !uniformization_rate.is_finite() || spots.iter().any(|s| !s.is_finite()) {
        return Err(delivery_fit_error("unrepresentable EB box geometry"));
    }
    Ok(EbPanelGeometry {
        spots,
        uniformization_rate,
        jumps,
        coefficient_times: vec![],
    })
}
fn price(
    row: &EbTwoNameDeliveryPanelRow<'_>,
    t: &Trial,
    n: &EbTwoNamePideConfig,
    g: &EbPanelGeometry,
    risk: &[EbTwoNameRiskParameter],
    pledge_risk: &[EbPledgeRiskParameter],
) -> Result<EbPledgedDeliveryReport, CbPricingError> {
    let request = EbTwoNameTangentRequest { parameters: risk };
    match row.instrument {
        EbTwoNamePanelInstrument::Bond(claim) => eb_price(
            row.contract,
            &t.market,
            &t.model,
            claim,
            &t.delivery,
            t.pledge.as_ref(),
            row.clauses,
            t.spreads,
            n,
            &request,
            pledge_risk,
            Some(g),
        ),
        EbTwoNamePanelInstrument::Anchor(anchor) => Ok(EbPledgedDeliveryReport {
            pricing: anchor_price(&t.market, &t.model, anchor, n, &request, Some(g))?,
            pledge_sensitivities: pledge_risk
                .iter()
                .map(|&parameter| EbPledgeSensitivity {
                    parameter,
                    price: Some(0.0),
                    cash_component: Some(0.0),
                    status: DeliveryDerivativeStatus::SmoothBranch,
                })
                .collect(),
        }),
    }
}
fn native_quote(
    row: &EbTwoNameDeliveryPanelRow<'_>,
    value: f64,
    n: &EbTwoNamePideConfig,
    g: &EbPanelGeometry,
) -> Result<(f64, f64, DeliveryDerivativeStatus), CbPricingError> {
    let DeliveryFitQuote::Bond { quote, .. } = row.quote else {
        return Ok((value, 1.0, DeliveryDerivativeStatus::SmoothBranch));
    };
    if !matches!(
        row.instrument,
        EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::LiveConvertible)
    ) {
        return Err(delivery_fit_error(
            "anchor/frozen EB requires CashPerPosition",
        ));
    }
    if quote.convention != QuoteConvention::Oas {
        if !matches!(
            quote.convention,
            QuoteConvention::DirtyPrice | QuoteConvention::CleanPrice
        ) {
            return Err(delivery_fit_error(
                "EB panel supports dirty, clean, cash and OAS quotes",
            ));
        }
        return Ok((
            model_quote_value(row.contract, value, quote.convention),
            100.0 / row.contract.spec.spec.face_per_unit,
            DeliveryDerivativeStatus::SmoothBranch,
        ));
    }
    let reference = row
        .oas_reference
        .ok_or_else(|| delivery_fit_error("immutable EB OAS reference required"))?;
    let (lo, hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(delivery_fit_error("invalid EB OAS bracket"));
    }
    let r = EbTwoNameDeliveryPanelRow {
        market: reference.market,
        model: reference.model,
        delivery: reference.delivery,
        pledge: reference.pledge,
        spreads: reference.spreads,
        loadings: &[],
        ..*row
    };
    let base = trial(&r, &[])?;
    let z = delivery_panel::delivery_oas_root(reference.bracket, |z| {
        let mut t = base.clone();
        t.spreads.liquidity_oas += z;
        let residual = price(&r, &t, n, g, &[], &[])?.pricing.dirty_value - value;
        if (z == lo && residual < 0.0) || (z == hi && residual > 0.0) {
            return Err(delivery_fit_error("EB OAS outside reference bracket"));
        }
        Ok(residual)
    })?;
    let mut t = base;
    t.spreads.liquidity_oas += z;
    let p = price(&r, &t, n, g, &[EbTwoNameRiskParameter::LiquidityOas], &[])?.pricing;
    let slope = p.sensitivities[0]
        .price
        .ok_or_else(|| delivery_fit_error("EB OAS tangent unavailable"))?;
    if !slope.is_finite() || slope >= -1e-12 {
        return Err(delivery_fit_error("singular EB OAS reference"));
    }
    let status = p.sensitivities[0].status;
    Ok((z, 1.0 / slope, status))
}
fn evaluate(
    rows: &[EbTwoNameDeliveryPanelRow<'_>],
    cfg: &EbTwoNameDeliveryCalibrationConfig,
    grids: &[EbPanelGeometry],
    x: &[f64],
    work: &mut [usize; 2],
) -> Result<DeliveryEvaluation, CbPricingError> {
    let mut counts = [work[0] as u64, work[1] as u64];
    let result = crate::pide::with_pide_work(
        &mut counts,
        [u64::MAX; 2],
        u64::MAX,
        "EB calibration work limit",
        || evaluate_inner(rows, cfg, grids, x),
    );
    *work = [
        usize::try_from(counts[0]).map_err(|_| delivery_fit_error("work overflow"))?,
        usize::try_from(counts[1]).map_err(|_| delivery_fit_error("work overflow"))?,
    ];
    result
}
fn evaluate_inner(
    rows: &[EbTwoNameDeliveryPanelRow<'_>],
    cfg: &EbTwoNameDeliveryCalibrationConfig,
    grids: &[EbPanelGeometry],
    x: &[f64],
) -> Result<DeliveryEvaluation, CbPricingError> {
    let n = x.len();
    let c = cfg.solver.shared();
    let mut e = DeliveryEvaluation::default();
    for (row, g) in rows.iter().zip(grids) {
        let t = trial(row, x)?;
        let mut dirs = vec![];
        let mut pd = vec![];
        for l in row.loadings.iter().filter(|l| l.coefficient != 0.0) {
            for (p, _) in l.parameter.directions() {
                if !dirs.contains(&p) {
                    dirs.push(p);
                }
            }
            if let EbTwoNameFitParameter::Pledge(p) = l.parameter
                && !pd.contains(&p)
            {
                pd.push(p);
            }
        }
        let mut deriv = vec![];
        let mut pderiv = vec![];
        let mut value = None;
        for chunk in dirs.chunks(32) {
            let r = price(row, &t, &cfg.numerics, g, chunk, &[])?;
            deriv.extend(r.pricing.sensitivities.clone());
            value = Some(r.pricing);
        }
        if !pd.is_empty() || value.is_none() {
            let r = price(row, &t, &cfg.numerics, g, &[], &pd)?;
            pderiv = r.pledge_sensitivities;
            value = Some(r.pricing);
        }
        let value = value.ok_or_else(|| delivery_fit_error("missing EB valuation"))?;
        let (q, slope, quote_status) = native_quote(row, value.dirty_value, &cfg.numerics, g)?;
        let mut columns = vec![Vec::new(); n];
        let mut status = quote_status;
        for l in row.loadings.iter().filter(|l| l.coefficient != 0.0) {
            let mut dd = vec![];
            for (p, a) in l.parameter.directions() {
                let s = deriv
                    .iter()
                    .find(|s| s.parameter == p)
                    .ok_or_else(|| delivery_fit_error("missing EB tangent"))?;
                dd.push((s.price, s.cash_component, s.status, a));
            }
            if let EbTwoNameFitParameter::Pledge(p) = l.parameter {
                let s = pderiv
                    .iter()
                    .find(|s| s.parameter == p)
                    .ok_or_else(|| delivery_fit_error("missing EB pledge tangent"))?;
                dd.push((s.price, s.cash_component, s.status, 1.0));
            }
            for (dv, db, st, a) in dd {
                let coefficient = l.coefficient * a;
                columns[l.column].push((
                    coefficient
                        * dv.ok_or_else(|| delivery_fit_error("nonsmooth EB trial direction"))?,
                    coefficient
                        * db.ok_or_else(|| {
                            delivery_fit_error("nonsmooth EB trial cash direction")
                        })?,
                ));
                status = merge_delivery_status(status, st);
            }
        }
        let (mut jac, cash) = eb_rolling_panel::column_tangents(columns);
        for v in &mut jac {
            *v *= slope;
        }
        e.quotes.push(q);
        e.cash.push(value.cash_component);
        e.jac.push(jac);
        e.cash_jac.push(cash);
        e.status.push(status);
    }
    Ok(e.finish(rows.iter().map(|r| r.quote), &c, x))
}

fn grouped_loadings(
    row: &EbTwoNameDeliveryPanelRow<'_>,
    n: usize,
) -> Result<Vec<EbTwoNameParameterLoading>, CbPricingError> {
    let terms = bond_halt_queue_panel::grouped_loadings(
        row.loadings
            .iter()
            .map(|l| (l.column, l.parameter, l.coefficient)),
        n,
    )
    .map_err(|e| delivery_fit_error(&e.to_string()))?;
    Ok(terms
        .into_iter()
        .map(
            |(column, parameter, coefficient)| EbTwoNameParameterLoading {
                column,
                parameter,
                coefficient,
            },
        )
        .collect())
}

pub fn calibrate_eb_two_name_delivery_panel_joint(
    rows: &[EbTwoNameDeliveryPanelRow<'_>],
    config: &EbTwoNameDeliveryCalibrationConfig,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    let cfg = config.solver.shared();
    let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
    validate_delivery_fit_config(&quotes, &cfg)?;
    if rows
        .len()
        .checked_mul(cfg.bounds.len())
        .is_none_or(|n| n > 1_000_000)
    {
        return Err(CbPricingError::ResourceLimit("EB panel storage".into()));
    }
    if cfg.bounds.is_empty() {
        return Err(delivery_fit_error(
            "EB panel requires a fitted or pinned coordinate",
        ));
    }
    let mut loadings = Vec::with_capacity(rows.len());
    for row in rows {
        loadings.push(grouped_loadings(row, cfg.bounds.len())?);
        if matches!(row.quote, DeliveryFitQuote::Bond { .. })
            && !matches!(
                row.instrument,
                EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::LiveConvertible)
            )
        {
            return Err(delivery_fit_error("anchor/frozen EB quote units"));
        }
    }
    let rows = rows
        .iter()
        .zip(&loadings)
        .map(|(row, l)| EbTwoNameDeliveryPanelRow {
            loadings: l,
            ..*row
        })
        .collect::<Vec<_>>();
    let grids = rows
        .iter()
        .map(|r| geometry(r, config))
        .collect::<Result<Vec<_>, _>>()?;
    bounded_delivery_fit(&quotes, &cfg, |x, refine, work| {
        if !refine {
            return evaluate(&rows, config, &grids, x, work);
        }
        let mut n = config.numerics.clone();
        n.spot_nodes = n
            .spot_nodes
            .checked_mul(2)
            .and_then(|n| n.checked_sub(1))
            .ok_or_else(|| delivery_fit_error("EB refinement overflow"))?;
        n.time_steps_per_year = n
            .time_steps_per_year
            .checked_mul(2)
            .ok_or_else(|| delivery_fit_error("EB refinement overflow"))?;
        let fine = EbTwoNameDeliveryCalibrationConfig {
            solver: config.solver.clone(),
            numerics: n,
        };
        let grids = rows
            .iter()
            .map(|r| geometry(r, &fine))
            .collect::<Result<Vec<_>, _>>()?;
        evaluate(&rows, &fine, &grids, x, work)
    })
}

pub fn solve_eb_two_name_oas_pledge_and_cojump_basis(
    rows: &[EbTwoNameDeliveryPanelRow<'_>],
    config: &EbTwoNameBasisConfig,
) -> Result<EbTwoNameBasisReport, CbPricingError> {
    let axis = match config.pledge_axis {
        EbPledgeBasisAxis::LiveCoverage => EbPledgeRiskParameter::LiveCoverage,
        EbPledgeBasisAxis::LiquidationHaircut => EbPledgeRiskParameter::LiquidationHaircut,
        EbPledgeBasisAxis::PendingSegregatedFraction => {
            EbPledgeRiskParameter::PendingSegregatedFraction
        }
    };
    if config.calibration.solver.bounds.len() != 3
        || !config.quote_tolerance.is_finite()
        || config.quote_tolerance <= 0.0
        || rows.iter().flat_map(|r| r.loadings).any(|l| {
            !matches!((l.column,l.parameter),
            (0,EbTwoNameFitParameter::Pledge(p)) if p==axis)
                && !matches!(
                    (l.column, l.parameter),
                    (1, EbTwoNameFitParameter::CoJumpHazardPillar(_))
                        | (2, EbTwoNameFitParameter::LiquidityOas)
                )
        })
    {
        return Err(delivery_fit_error(
            "EB basis coordinates must be pledge, fixed-marginal common hazard, liquidity OAS",
        ));
    }
    let fit = calibrate_eb_two_name_delivery_panel_joint(rows, &config.calibration)?;
    if rows
        .iter()
        .zip(&fit.model_quotes)
        .any(|(r, q)| (q - r.quote.data().0).abs() > config.quote_tolerance)
    {
        return Err(delivery_fit_error("EB basis quote tolerance not achieved"));
    }
    let (lo, hi) = config.attribution_oas_bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(CbPricingError::InvalidRequest(
            "invalid debt-equivalent OAS bracket".into(),
        ));
    }
    let mut attribution = vec![];
    for (row_index, row) in rows.iter().enumerate() {
        if !matches!(row.instrument, EbTwoNamePanelInstrument::Bond(_)) {
            continue;
        }
        let loadings = grouped_loadings(row, fit.fitted_shifts.len())?;
        let row = &EbTwoNameDeliveryPanelRow {
            loadings: &loadings,
            ..*row
        };
        let g = geometry(row, &config.calibration)?;
        let full = trial(row, &fit.fitted_shifts)?;
        let mut independent = full.clone();
        for k in 0..independent.model.intensities.common.len() {
            independent.model.intensities.issuer_only[k] += independent.model.intensities.common[k];
            independent.model.intensities.underlying_only[k] +=
                independent.model.intensities.common[k];
            independent.model.intensities.common[k] = 0.0;
        }
        independent.model.issuer_only_stock_loss = 0.0;
        independent.spreads.liquidity_oas = 0.0;
        let mut debt = independent.clone();
        debt.pledge = None;
        let mut debt_contract = row.contract.clone();
        debt_contract.spec.spec.issuer_calls.clear();
        debt_contract.spec.spec.holder_puts.clear();
        debt_contract.exercise_schedules.clear();
        debt_contract.spec.spec.conversion.window_start =
            debt_contract.spec.spec.maturity_date.add_days(1);
        debt_contract.spec.spec.conversion.mandatory_conversion_date = None;
        debt_contract.event_book.events.retain(|e| {
            !matches!(
                e.kind,
                crate::events::EventKind::IssuerCall { .. }
                    | crate::events::EventKind::HolderPut { .. }
                    | crate::events::EventKind::MandatoryConversion
            )
        });
        let debt_row = EbTwoNameDeliveryPanelRow {
            contract: &debt_contract,
            instrument: EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::LiveConvertible),
            ..*row
        };
        let n = &config.calibration.numerics;
        let d = price(&debt_row, &debt, n, &g, &[], &[])?
            .pricing
            .dirty_value;
        let p = price(row, &independent, n, &g, &[], &[])?
            .pricing
            .dirty_value;
        let mut unpledged = independent.clone();
        if let Some(pledge) = &mut unpledged.pledge {
            pledge.live_coverage = 0.0;
            pledge.pending_segregated_fraction = 0.0;
        }
        let e = price(row, &unpledged, n, &g, &[], &[])?.pricing.dirty_value;
        let mut marked = full.clone();
        marked.spreads.liquidity_oas = 0.0;
        let c = price(row, &marked, n, &g, &[], &[])?.pricing.dirty_value;
        let l = price(row, &full, n, &g, &[], &[])?.pricing.dirty_value;
        let stage_values = [d, e, p, c, l];
        let strip = eb_rolling_panel::debt_reference(row.contract, row.market)?;
        let live = matches!(
            row.instrument,
            EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::LiveConvertible)
        );
        // The debt comparator itself is live even for a frozen election.
        let mut targets = stage_values;
        for (i, v) in targets.iter_mut().enumerate() {
            if live || i == 0 {
                *v -= strip.opening;
            }
        }
        let reference = |z: f64| {
            let pv = ordered_sum(strip.future.iter().map(|(t, c)| c * (-z * t).exp()));
            pv.is_finite()
                .then_some(pv)
                .ok_or(CbPricingError::NonFiniteResult)
        };
        let outside = || {
            CbPricingError::InvalidRequest(
                "stage outside positive debt-equivalent strip bracket".into(),
            )
        };
        let stage_debt_equivalent_oas = bond_halt_queue_panel::spread_roots(
            &targets,
            (lo, hi),
            1e-14,
            reference,
            outside,
            |e| match e {
                ql_math::MathError::NotBracketed => outside(),
                _ => delivery_fit_error("debt-equivalent spread root failed"),
            },
        )
        .map_err(|(_, e)| e)?;
        let differences = |a: [f64; 5]| [a[0], a[1] - a[0], a[2] - a[1], a[3] - a[2], a[4] - a[3]];
        let price_components = differences(stage_values);
        let spread_components = differences(stage_debt_equivalent_oas);
        let price_identity_residual =
            (price_components.iter().sum::<f64>() - stage_values[4]).abs();
        let spread_identity_residual =
            (spread_components.iter().sum::<f64>() - stage_debt_equivalent_oas[4]).abs();
        if price_identity_residual > 1e-12 || spread_identity_residual > 1e-12 {
            return Err(delivery_fit_error("EB basis telescoping precision"));
        }
        attribution.push(EbTwoNameSpreadAttribution {
            row_index,
            stage_values,
            price_components,
            stage_debt_equivalent_oas,
            spread_components,
            price_identity_residual,
            spread_identity_residual,
        });
    }
    let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
    let quote_sensitivities = delivery_quote_inverse(
        &fit,
        &quotes,
        &config.calibration.solver,
        config.quote_tolerance,
    )
    .map(|columns| columns.into_iter().map(|v| [v[0], v[1], v[2]]).collect());
    Ok(EbTwoNameBasisReport {
        fitted_basis_coordinates: [
            fit.fitted_shifts[0],
            fit.fitted_shifts[1],
            fit.fitted_shifts[2],
        ],
        fit,
        quote_sensitivities,
        attribution,
    })
}
