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
        use EbTwoNameRiskParameter::*;
        let field = match p {
            FlatVolatility => {
                &mut t
                    .market
                    .equity_surface
                    .as_mut()
                    .ok_or_else(|| delivery_fit_error("missing EB volatility"))?
                    .flat_volatility
            }
            IssuerIntensityPillar(k) => t
                .model
                .intensities
                .issuer_only
                .get_mut(k)
                .ok_or_else(|| delivery_fit_error("issuer pillar"))?,
            UnderlyingIntensityPillar(k) => t
                .model
                .intensities
                .underlying_only
                .get_mut(k)
                .ok_or_else(|| delivery_fit_error("underlying pillar"))?,
            CommonIntensityPillar(k) => t
                .model
                .intensities
                .common
                .get_mut(k)
                .ok_or_else(|| delivery_fit_error("common pillar"))?,
            IssuerOnlyStockLoss => &mut t.model.issuer_only_stock_loss,
            LiveCashRecovery => match &mut t.model.live_default {
                EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => recovery,
                EbLiveDefaultSettlement::GreaterOfCashAndShares { cash_recovery, .. } => {
                    cash_recovery
                }
                _ => return Err(delivery_fit_error("live cash recovery absent")),
            },
            PendingCashRecovery => match &mut t.delivery.issuer_default {
                EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => recovery,
                EbPendingIssuerDefault::SegregatedShares {
                    fixed_cash_recovery,
                } => fixed_cash_recovery,
            },
            LiquidityOas => &mut t.spreads.liquidity_oas,
            PendingBorrow => &mut t.spreads.pending_borrow_shift,
            _ => match (&mut t.model.nondefault_jumps, p) {
                (
                    Some(CcbJumpModel::Merton { lambda, .. } | CcbJumpModel::Kou { lambda, .. }),
                    JumpIntensity,
                ) => lambda,
                (Some(CcbJumpModel::Merton { mu_j, .. }), MertonMean) => mu_j,
                (Some(CcbJumpModel::Merton { sigma_j, .. }), MertonStdDev) => sigma_j,
                (Some(CcbJumpModel::Kou { p_up, .. }), KouUpProbability) => p_up,
                (Some(CcbJumpModel::Kou { eta_up, .. }), KouUpDecay) => eta_up,
                (Some(CcbJumpModel::Kou { eta_down, .. }), KouDownDecay) => eta_down,
                _ => return Err(delivery_fit_error("incompatible EB jump loading")),
            },
        };
        *field += shift;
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
/// Physical affine functionals; strict lower bounds are marked separately.
fn physical(t: &Trial) -> Vec<(f64, f64, f64, bool)> {
    let mut v = vec![
        (
            t.market.equity_surface.map_or(0.0, |s| s.flat_volatility),
            0.0,
            f64::INFINITY,
            false,
        ),
        (t.model.issuer_only_stock_loss, 0.0, 1.0, false),
        (
            t.spreads.liquidity_oas,
            f64::NEG_INFINITY,
            f64::INFINITY,
            false,
        ),
        (
            t.spreads.pending_borrow_shift,
            f64::NEG_INFINITY,
            f64::INFINITY,
            false,
        ),
    ];
    for curve in [
        &t.model.intensities.issuer_only,
        &t.model.intensities.underlying_only,
        &t.model.intensities.common,
    ] {
        v.extend(curve.iter().map(|x| (*x, 0.0, f64::INFINITY, false)));
    }
    match t.model.live_default {
        EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => {
            v.push((recovery, 0.0, 1.0, false))
        }
        EbLiveDefaultSettlement::GreaterOfCashAndShares {
            cash_recovery,
            fraction_of_conversion_shares,
        } => {
            v.push((cash_recovery, 0.0, 1.0, false));
            v.push((fraction_of_conversion_shares, 0.0, 1.0, false));
        }
        EbLiveDefaultSettlement::PostDefaultShares {
            fraction_of_conversion_shares,
        } => v.push((fraction_of_conversion_shares, 0.0, 1.0, false)),
    }
    v.push((
        match t.delivery.issuer_default {
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => recovery,
            EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery,
            } => fixed_cash_recovery,
        },
        0.0,
        if t.pledge.is_some() { 0.0 } else { 1.0 },
        false,
    ));
    if let Some(j) = t.model.nondefault_jumps {
        match j {
            CcbJumpModel::Merton {
                lambda,
                mu_j,
                sigma_j,
            } => v.extend([
                (lambda, 0.0, f64::INFINITY, false),
                (mu_j, f64::NEG_INFINITY, f64::INFINITY, false),
                (sigma_j, 0.0, f64::INFINITY, false),
            ]),
            CcbJumpModel::Kou {
                lambda,
                p_up,
                eta_up,
                eta_down,
            } => v.extend([
                (lambda, 0.0, f64::INFINITY, false),
                (p_up, 0.0, 1.0, false),
                (eta_up, 1.0, f64::INFINITY, true),
                (eta_down, 0.0, f64::INFINITY, true),
            ]),
        }
    }
    if let Some(p) = &t.pledge {
        v.push((p.live_coverage, 0.0, f64::INFINITY, false));
        v.extend(
            [
                p.liquidation_haircut,
                p.pending_segregated_fraction,
                p.pending_unsecured_recovery,
                p.pending_fixed_cash_recovery,
            ]
            .map(|x| (x, 0.0, 1.0, false)),
        );
    }
    v
}
fn geometry(
    row: &EbTwoNameDeliveryPanelRow<'_>,
    cfg: &EbTwoNameDeliveryCalibrationConfig,
) -> Result<EbPanelGeometry, CbPricingError> {
    let m = cfg.solver.bounds.len();
    row.market.validate_for_pricing()?;
    let curve = &row.model.intensities;
    if curve.end_times.is_empty()
        || curve.end_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || curve.end_times.windows(2).any(|w| w[0] >= w[1])
        || [&curve.issuer_only, &curve.underlying_only, &curve.common]
            .iter()
            .any(|v| v.len() != curve.end_times.len())
    {
        return Err(delivery_fit_error("invalid EB panel intensity curve"));
    }
    if let Some(pledge) = row.pledge {
        pledge.validate(row.model, row.delivery)?;
    }
    let zero = vec![0.0; m];
    let base = trial(row, &zero)?;
    let fields = physical(&base);
    let mut coefficients = vec![vec![0.0; m]; fields.len()];
    for j in 0..m {
        let mut unit = zero.clone();
        unit[j] = 1.0;
        for (k, (x, _, _, _)) in physical(&trial(row, &unit)?).into_iter().enumerate() {
            coefficients[k][j] = x - fields[k].0;
        }
    }
    let mut extrema = Vec::new();
    for (k, &(b, l, u, strict)) in fields.iter().enumerate() {
        let lo = b + ordered_sum(
            coefficients[k]
                .iter()
                .zip(&cfg.solver.bounds)
                .map(|(a, (l, u))| a * if *a >= 0.0 { *l } else { *u }),
        );
        let hi = b + ordered_sum(
            coefficients[k]
                .iter()
                .zip(&cfg.solver.bounds)
                .map(|(a, (l, u))| a * if *a >= 0.0 { *u } else { *l }),
        );
        if !lo.is_finite() || !hi.is_finite() || lo < l || hi > u || strict && lo <= l {
            return Err(delivery_fit_error(
                "EB parameter box violates affine physical domain",
            ));
        }
        extrema.push((lo, hi));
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
    let mut low = base.model.nondefault_jumps.unwrap_or_else(zero_jump);
    let mut high = low;
    let jump_offset = 4
        + 3 * base.model.intensities.common.len()
        + match base.model.live_default {
            EbLiveDefaultSettlement::GreaterOfCashAndShares { .. } => 2,
            _ => 1,
        }
        + 1;
    match (&mut low, &mut high) {
        (
            CcbJumpModel::Merton {
                lambda: a,
                mu_j: b,
                sigma_j: c,
            },
            CcbJumpModel::Merton {
                lambda: d,
                mu_j: e,
                sigma_j: f,
            },
        ) if base.model.nondefault_jumps.is_some() => {
            *a = extrema[jump_offset].0;
            *d = extrema[jump_offset].1;
            *b = extrema[jump_offset + 1].0;
            *e = extrema[jump_offset + 1].1;
            *c = extrema[jump_offset + 2].0;
            *f = extrema[jump_offset + 2].1;
        }
        (
            CcbJumpModel::Kou {
                lambda: a,
                p_up: b,
                eta_up: c,
                eta_down: d,
            },
            CcbJumpModel::Kou {
                lambda: e,
                p_up: f,
                eta_up: g,
                eta_down: h,
            },
        ) => {
            *a = extrema[jump_offset].0;
            *e = extrema[jump_offset].1;
            *b = extrema[jump_offset + 1].0;
            *f = extrema[jump_offset + 1].1;
            *c = extrema[jump_offset + 2].0;
            *g = extrema[jump_offset + 2].1;
            *d = extrema[jump_offset + 3].0;
            *h = extrema[jump_offset + 3].1;
        }
        _ => {}
    }
    let jump_cfg = JumpAfvPideConfig {
        jump_nodes: n.jump_nodes,
        jump_tail_tolerance: n.jump_tail_tolerance,
        ..Default::default()
    };
    let jumps = PreparedJumpGeometry::new(low, high, extrema[0].1, &jump_cfg)?;
    let hazard = extrema[4..4 + 3 * base.model.intensities.common.len()]
        .iter()
        .map(|(_, u)| *u)
        .sum::<f64>();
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
    let drift = rates + hazard + jump_bound + extrema[3].0.abs().max(extrema[3].1.abs());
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
            extrema[0].1.powi(2) * s * s / (down * up)
                + drift * s / down.min(up)
                + hazard
                + jump_bound,
        );
    }
    let uniformization_rate =
        1.25 * (bound + rates + extrema[2].0.abs().max(extrema[2].1.abs()) + 1.0);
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
    let value_at = |z| -> Result<f64, CbPricingError> {
        let mut t = base.clone();
        t.spreads.liquidity_oas += z;
        let p = price(&r, &t, n, g, &[], &[])?.pricing;
        Ok(p.dirty_value - value)
    };
    if value_at(lo)? < 0.0 || value_at(hi)? > 0.0 {
        return Err(delivery_fit_error("EB OAS outside reference bracket"));
    }
    let mut error = None;
    let z = ql_math::brent_solve(
        |z| match value_at(z) {
            Ok(f) => f,
            Err(e) => {
                error = Some(e);
                f64::NAN
            }
        },
        lo,
        hi,
        1e-13,
        100,
    );
    if let Some(e) = error {
        return Err(e);
    }
    let z = z.map_err(|_| delivery_fit_error("EB OAS root failed"))?;
    let mut t = base;
    t.spreads.liquidity_oas += z;
    let p = price(&r, &t, n, g, &[EbTwoNameRiskParameter::LiquidityOas], &[])?.pricing;
    let slope = p.sensitivities[0]
        .price
        .ok_or_else(|| delivery_fit_error("EB OAS tangent unavailable"))?;
    if slope >= -1e-12 {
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
        let value = value.unwrap();
        let (q, slope, quote_status) = native_quote(row, value.dirty_value, &cfg.numerics, g)?;
        let mut jac = vec![0.0; n];
        let mut cash = jac.clone();
        let mut status = DeliveryDerivativeStatus::SmoothBranch;
        status = merge_delivery_status(status, quote_status);
        for l in row.loadings.iter().filter(|l| l.coefficient != 0.0) {
            let mut dd = vec![];
            for (p, a) in l.parameter.directions() {
                let s = deriv.iter().find(|s| s.parameter == p).unwrap();
                dd.push((s.price, s.cash_component, s.status, a));
            }
            if let EbTwoNameFitParameter::Pledge(p) = l.parameter {
                let s = pderiv.iter().find(|s| s.parameter == p).unwrap();
                dd.push((s.price, s.cash_component, s.status, 1.0));
            }
            for (dv, db, st, a) in dd {
                jac[l.column] += slope
                    * l.coefficient
                    * a
                    * dv.ok_or_else(|| delivery_fit_error("nonsmooth EB trial direction"))?;
                cash[l.column] += l.coefficient
                    * a
                    * db.ok_or_else(|| delivery_fit_error("nonsmooth EB trial cash direction"))?;
                status = merge_delivery_status(status, st);
            }
        }
        let (target, weight, scale) = row.quote.data();
        let residual = (q - target) / scale;
        let delta = c.huber_delta.unwrap_or(f64::INFINITY);
        let robust = if residual.abs() > delta {
            delta / residual.abs()
        } else {
            1.0
        };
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
                .map(|(j, a)| weight.sqrt() * j * a / scale)
                .collect(),
        );
        e.quotes.push(q);
        e.residuals.push(residual);
        e.cash.push(value.cash_component);
        e.jac.push(jac);
        e.cash_jac.push(cash);
        e.robust.push(robust);
        e.status.push(status);
    }
    losses.extend(
        (0..n).map(|j| {
            0.5 * c.prior_precision[j] * ((x[j] - c.prior_center[j]) / c.scales[j]).powi(2)
        }),
    );
    e.objective = ordered_sum(losses.into_iter());
    if !e.objective.is_finite() || e.data.iter().flatten().any(|x| !x.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(e)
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
    if cfg.bounds.is_empty() || !quotes.iter().any(|q| q.data().1 > 0.0) {
        return Err(delivery_fit_error(
            "EB panel requires 1..32 coordinates and positive data weight",
        ));
    }
    for row in rows {
        let (target, w, s) = row.quote.data();
        if !target.is_finite() || !w.is_finite() || w < 0.0 || !s.is_finite() || s <= 0.0 {
            return Err(delivery_fit_error("invalid EB quote"));
        }
        if let DeliveryFitQuote::Bond { quote, .. } = row.quote {
            validate_joint_quote(&quote, &CbCalibrationObjective::default())?;
        }
        if matches!(row.quote, DeliveryFitQuote::Bond { .. })
            && !matches!(
                row.instrument,
                EbTwoNamePanelInstrument::Bond(EbTwoNameClaim::LiveConvertible)
            )
        {
            return Err(delivery_fit_error("anchor/frozen EB quote units"));
        }
    }
    let grids = rows
        .iter()
        .map(|r| geometry(r, config))
        .collect::<Result<Vec<_>, _>>()?;
    bounded_delivery_fit(&quotes, &cfg, |x, refine, work| {
        if !refine {
            return evaluate(rows, config, &grids, x, work);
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
        evaluate(rows, &fine, &grids, x, work)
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
                "debt reference requires positive promised cashflows",
            ));
        }
        let c0: f64 = strip
            .iter()
            .filter(|(t, _)| *t == 0.0)
            .map(|(_, c)| *c)
            .sum();
        let reference = |z: f64| {
            ordered_sum(
                strip
                    .iter()
                    .map(|(t, c)| c * row.market.discount_factor(*t) * (-z * t).exp()),
            )
        };
        let mut stage_debt_equivalent_oas = [0.0; 5];
        for (j, value) in stage_values.iter().enumerate() {
            if *value <= c0 || reference(lo) < *value || reference(hi) > *value {
                return Err(CbPricingError::InvalidRequest(
                    "stage outside positive debt-equivalent strip bracket".into(),
                ));
            }
            stage_debt_equivalent_oas[j] =
                ql_math::brent_solve(|z| reference(z) - value, lo, hi, 1e-14, 128)
                    .map_err(|_| delivery_fit_error("debt-equivalent spread root failed"))?;
        }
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
