//! Prepared joint calibration for actual-share rolling pledges.
//!
//! The panel deliberately keeps the public surface small.  Rows borrow all
//! contractual inputs; a prepared panel owns only immutable row references and
//! the solver configuration, so evaluations cannot silently rebuild a
//! different physical layout.
#![forbid(unsafe_code)]

use super::*;
use crate::errors::CcbError;
use crate::market::ConvertibleMarketSnapshot;
use crate::pide::{
    EbPledgeRiskParameter, EbRollingCollateralTerms, EbRollingPledgeClaim,
    EbRollingPledgePideConfig, EbRollingPledgeRiskParameter, EbRollingPledgeTangentRequest,
    EbTwoNameAnchor, EbTwoNameDeliveryPolicy, EbTwoNameJumpModel, EbTwoNamePideConfig,
    EbTwoNameRiskParameter, EbTwoNameTangentRequest,
    price_eb_rolling_window_pledge_delivery_with_tangents, price_eb_two_name_anchor_with_tangents,
};
use crate::resolve::ResolvedConvertibleBond;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EbRollingPanelTransform {
    Identity,
    LogAbove { floor: f64 },
    LogitBetween { lower: f64, upper: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbRollingPanelParameter {
    Primitive(EbRollingPledgeRiskParameter),
    IssuerMarginalHazardPillar(usize),
    UnderlyingMarginalHazardPillar(usize),
    CommonHazardAtFixedMarginalsPillar(usize),
}

#[derive(Clone, Copy, Debug)]
pub struct EbRollingPanelLoading {
    pub column: usize,
    pub parameter: EbRollingPanelParameter,
    pub coefficient: f64,
}

#[derive(Clone, Copy)]
pub enum EbRollingPanelInstrument<'a> {
    Bond(EbRollingPledgeClaim<'a>),
    Anchor(EbTwoNameAnchor),
}

pub struct EbRollingPanelOasReference<'a> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub model: &'a EbTwoNameJumpModel,
    pub delivery: &'a EbTwoNameDeliveryPolicy,
    pub collateral: &'a EbRollingCollateralTerms<'a>,
    pub clauses: &'a DeliveryClauseConfig,
    pub future_sessions: &'a [CbRollingObservationSession],
    pub spreads: DeliverySpreads,
    pub bracket: (f64, f64),
}

pub struct EbRollingPanelRow<'a> {
    pub row_id: &'a str,
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub model: &'a EbTwoNameJumpModel,
    pub delivery: &'a EbTwoNameDeliveryPolicy,
    pub collateral: &'a EbRollingCollateralTerms<'a>,
    pub clauses: &'a DeliveryClauseConfig,
    pub future_sessions: &'a [CbRollingObservationSession],
    pub spreads: DeliverySpreads,
    pub numerics: &'a EbRollingPledgePideConfig,
    pub instrument: EbRollingPanelInstrument<'a>,
    pub quote: DeliveryFitQuote,
    pub loadings: &'a [EbRollingPanelLoading],
    pub oas_reference: Option<&'a EbRollingPanelOasReference<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EbRollingPanelRiskMethod {
    ExactSquareIft,
    ScaledWeightedPseudoinverse,
    FrozenWeightGaussNewton { ridge: f64 },
}

#[derive(Clone, Debug)]
pub struct EbRollingPanelFitConfig {
    pub solver: CbHybridDeliveryCalibrationConfig,
    pub transforms: Vec<EbRollingPanelTransform>,
    pub quote_risk_method: EbRollingPanelRiskMethod,
    pub quote_tolerance: f64,
    pub inverse_backward_tolerance: f64,
    pub max_rows: usize,
    pub max_total_work: usize,
}

pub struct PreparedEbRollingPanel<'a> {
    rows: &'a [EbRollingPanelRow<'a>],
    config: &'a EbRollingPanelFitConfig,
}

pub struct EbRollingPanelEvaluation {
    pub native_quotes: Vec<f64>,
    pub dirty_cash_values: Vec<f64>,
    pub cash_components: Vec<f64>,
    pub quote_jacobian: Vec<Vec<f64>>,
    pub cash_jacobian: Vec<Vec<f64>>,
    pub branch_status: Vec<DeliveryDerivativeStatus>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbRollingPanelRiskStatus {
    Available,
    Nonconverged,
    NonexactResidual,
    RankDeficient,
    Nonsmooth,
    ActiveSetTransition,
    PriorOrRobustLoss,
    BackwardResidualFailed,
}

pub struct EbRollingPanelQuoteRisk {
    pub method: EbRollingPanelRiskMethod,
    pub status: EbRollingPanelRiskStatus,
    pub by_quote: Option<Vec<Vec<f64>>>,
    pub singular_values: Vec<f64>,
    pub effective_rank: usize,
    pub relative_backward_residual: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbRollingPanelBasisWedge {
    ImmediateExchangeOptionality,
    RollingCallPutReset,
    LiveSharePledgeAndTopUps,
    SettlementLagFrozenSegregationAndBorrow,
    CommonDefaultAndIssuerStockMark,
    LiquidityOas,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EbRollingPanelTwofold {
    pub hi: f64,
    pub lo: f64,
}

pub struct EbRollingPanelAttribution {
    pub row_index: usize,
    pub dirty_stage_values: [f64; 7],
    pub wedge_names: [EbRollingPanelBasisWedge; 6],
    pub dirty_wedges: [EbRollingPanelTwofold; 6],
    pub dirty_excess_over_floor: EbRollingPanelTwofold,
    pub debt_equivalent_oas: [f64; 7],
    pub oas_wedges: [EbRollingPanelTwofold; 6],
    pub price_identity_residual: f64,
    pub spread_identity_residual: f64,
}

pub struct EbRollingPanelBasisReport {
    pub calibration: EbRollingPanelFitReport,
    pub live_bond_attribution: Vec<EbRollingPanelAttribution>,
}

pub struct EbRollingPanelFitReport {
    pub fit: CbDeliveryCalibrationReport,
    pub quote_risk: EbRollingPanelQuoteRisk,
}

fn invalid(message: impl Into<String>) -> CcbError {
    CcbError::InvalidInput(message.into())
}

type PanelTrial = (
    ResolvedConvertibleBond,
    ConvertibleMarketSnapshot,
    EbTwoNameJumpModel,
    EbTwoNameDeliveryPolicy,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
);
type PanelRowEvaluation = (f64, f64, Vec<f64>, Vec<f64>, DeliveryDerivativeStatus);

fn panel_directions(
    parameter: EbRollingPanelParameter,
) -> Vec<(EbRollingPledgeRiskParameter, f64)> {
    match parameter {
        EbRollingPanelParameter::Primitive(p) => vec![(p, 1.0)],
        EbRollingPanelParameter::IssuerMarginalHazardPillar(k) => vec![(
            EbRollingPledgeRiskParameter::Market(EbTwoNameRiskParameter::IssuerIntensityPillar(k)),
            1.0,
        )],
        EbRollingPanelParameter::UnderlyingMarginalHazardPillar(k) => vec![(
            EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::UnderlyingIntensityPillar(k),
            ),
            1.0,
        )],
        EbRollingPanelParameter::CommonHazardAtFixedMarginalsPillar(k) => vec![
            (
                EbRollingPledgeRiskParameter::Market(
                    EbTwoNameRiskParameter::CommonIntensityPillar(k),
                ),
                1.0,
            ),
            (
                EbRollingPledgeRiskParameter::Market(
                    EbTwoNameRiskParameter::IssuerIntensityPillar(k),
                ),
                -1.0,
            ),
            (
                EbRollingPledgeRiskParameter::Market(
                    EbTwoNameRiskParameter::UnderlyingIntensityPillar(k),
                ),
                -1.0,
            ),
        ],
    }
}

fn anchor_directions(parameter: EbRollingPanelParameter) -> Vec<(EbTwoNameRiskParameter, f64)> {
    panel_directions(parameter)
        .into_iter()
        .filter_map(|(p, coefficient)| match p {
            EbRollingPledgeRiskParameter::Market(p) => Some((p, coefficient)),
            _ => None,
        })
        .collect()
}

fn rolling_config(
    n: &EbRollingPledgePideConfig,
    market: &ConvertibleMarketSnapshot,
    anchor: EbTwoNameAnchor,
) -> EbTwoNamePideConfig {
    let time = match anchor {
        EbTwoNameAnchor::Survival { time, .. }
        | EbTwoNameAnchor::JointSurvival { time }
        | EbTwoNameAnchor::CreditZeroCoupon { time, .. }
        | EbTwoNameAnchor::EquityCall { time, .. }
        | EbTwoNameAnchor::EquityForward { time } => time,
    };
    let horizon = if time.is_finite() && time > 0.0 {
        time.max(1.0 / 365.0)
    } else {
        1.0
    };
    let default_hw = EbTwoNamePideConfig::default().log_half_width;
    let (lo, hi) = n.rolling.positive_spot_bounds;
    let log_half_width = if lo.is_finite()
        && hi.is_finite()
        && lo > 0.0
        && hi > lo
        && market.spot.is_finite()
        && market.spot > 0.0
    {
        (market.spot / lo)
            .ln()
            .max((hi / market.spot).ln())
            .max(default_hw)
    } else {
        default_hw
    };
    EbTwoNamePideConfig {
        spot_nodes: n.rolling.pide.afv.spot_nodes,
        log_half_width,
        time_steps_per_year: (n.rolling.pide.afv.time_steps as f64 / horizon)
            .ceil()
            .max(1.0) as usize,
        jump_nodes: n.rolling.pide.jump_nodes,
        jump_tail_tolerance: n.rolling.pide.jump_tail_tolerance,
        poisson_tail_tolerance: n.poisson_tail_tolerance,
        max_uniformization_terms: n.max_uniformization_terms,
        max_legal_states: n.rolling.pide.max_legal_states,
        max_working_cells: n.rolling.pide.afv.max_working_cells,
        max_transport_work: n.rolling.pide.max_jump_work,
        ..Default::default()
    }
}

fn validate_transform(t: EbRollingPanelTransform) -> Result<(), CcbError> {
    match t {
        EbRollingPanelTransform::Identity => Ok(()),
        EbRollingPanelTransform::LogAbove { floor } if floor.is_finite() => Ok(()),
        EbRollingPanelTransform::LogitBetween { lower, upper }
            if lower.is_finite() && upper.is_finite() && lower < upper =>
        {
            Ok(())
        }
        _ => Err(invalid("invalid rolling panel coordinate transform")),
    }
}

fn transformed_coordinate(
    transform: EbRollingPanelTransform,
    z: f64,
) -> Result<(f64, f64), CcbError> {
    if !z.is_finite() {
        return Err(invalid("nonfinite rolling panel solver coordinate"));
    }
    let (x, dx) = match transform {
        EbRollingPanelTransform::Identity => (z, 1.0),
        EbRollingPanelTransform::LogAbove { floor } => {
            let e = z.exp();
            (floor + e, e)
        }
        EbRollingPanelTransform::LogitBetween { lower, upper } => {
            let sigmoid = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            let span = upper - lower;
            (lower + span * sigmoid, span * sigmoid * (1.0 - sigmoid))
        }
    };
    if !x.is_finite() || !dx.is_finite() || dx <= 0.0 {
        return Err(invalid("rolling panel transform overflow"));
    }
    Ok((x, dx))
}

fn transform_coordinates(
    config: &EbRollingPanelFitConfig,
    z: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), CcbError> {
    let mut x = Vec::with_capacity(z.len());
    let mut dx = Vec::with_capacity(z.len());
    for (j, &value) in z.iter().enumerate() {
        let transform = config
            .transforms
            .get(j)
            .copied()
            .unwrap_or(EbRollingPanelTransform::Identity);
        let (physical, derivative) = transformed_coordinate(transform, value)?;
        x.push(physical);
        dx.push(derivative);
    }
    Ok((x, dx))
}

fn shift_market(
    market: &mut ConvertibleMarketSnapshot,
    model: &mut EbTwoNameJumpModel,
    delivery: &mut EbTwoNameDeliveryPolicy,
    parameter: EbTwoNameRiskParameter,
    shift: f64,
) -> Result<(), CcbError> {
    use EbTwoNameRiskParameter as P;
    if !shift.is_finite() {
        return Err(invalid("nonfinite rolling panel loading"));
    }
    match parameter {
        P::Spot => {
            market.spot += shift;
            if let Some(surface) = market.equity_surface.as_mut() {
                surface.spot = market.spot;
            }
        }
        P::FlatVolatility => {
            market
                .equity_surface
                .as_mut()
                .ok_or_else(|| invalid("rolling panel requires equity volatility"))?
                .flat_volatility += shift;
        }
        P::ParallelRate => {
            for (time, discount) in market
                .discount_curve
                .times
                .iter()
                .zip(&mut market.discount_curve.discounts)
            {
                *discount *= (-shift * *time).exp();
            }
        }
        P::Carry => {
            if let Some(curve) = market.borrow_curve.as_mut() {
                for value in &mut curve.values {
                    *value += shift;
                }
            }
        }
        P::IssuerIntensityPillar(k) => {
            *model
                .intensities
                .issuer_only
                .get_mut(k)
                .ok_or_else(|| invalid("issuer hazard pillar out of range"))? += shift
        }
        P::UnderlyingIntensityPillar(k) => {
            *model
                .intensities
                .underlying_only
                .get_mut(k)
                .ok_or_else(|| invalid("underlying hazard pillar out of range"))? += shift
        }
        P::CommonIntensityPillar(k) => {
            *model
                .intensities
                .common
                .get_mut(k)
                .ok_or_else(|| invalid("common hazard pillar out of range"))? += shift
        }
        P::IssuerOnlyStockLoss => model.issuer_only_stock_loss += shift,
        P::LiveCashRecovery => match &mut model.live_default {
            crate::pide::EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery }
            | crate::pide::EbLiveDefaultSettlement::GreaterOfCashAndShares {
                cash_recovery: recovery,
                ..
            } => *recovery += shift,
            _ => return Err(invalid("live cash recovery is not available")),
        },
        P::PendingCashRecovery => match &mut delivery.issuer_default {
            crate::pide::EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => {
                *recovery += shift
            }
            crate::pide::EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery,
            } => *fixed_cash_recovery += shift,
        },
        P::JumpIntensity
        | P::MertonMean
        | P::MertonStdDev
        | P::KouUpProbability
        | P::KouUpDecay
        | P::KouDownDecay => match model.nondefault_jumps.as_mut() {
            Some(crate::pide::CcbJumpModel::Merton {
                lambda,
                mu_j,
                sigma_j,
            }) => match parameter {
                P::JumpIntensity => *lambda += shift,
                P::MertonMean => *mu_j += shift,
                P::MertonStdDev => *sigma_j += shift,
                _ => return Err(invalid("incompatible Merton loading")),
            },
            Some(crate::pide::CcbJumpModel::Kou {
                lambda,
                p_up,
                eta_up,
                eta_down,
            }) => match parameter {
                P::JumpIntensity => *lambda += shift,
                P::KouUpProbability => *p_up += shift,
                P::KouUpDecay => *eta_up += shift,
                P::KouDownDecay => *eta_down += shift,
                _ => return Err(invalid("incompatible Kou loading")),
            },
            None => return Err(invalid("jump loading without a jump law")),
        },
        P::PendingBorrow | P::LiquidityOas => {}
    }
    Ok(())
}

fn apply_coordinates(
    row: &EbRollingPanelRow<'_>,
    coordinates: &[f64],
) -> Result<PanelTrial, CcbError> {
    let mut contract = row.contract.clone();
    let mut market = row.market.clone();
    let mut model = row.model.clone();
    let mut delivery = *row.delivery;
    let mut haircut = row.collateral.liquidation_haircut;
    let mut segregated = row.collateral.pending_segregated_fraction;
    let mut unsecured = row.collateral.pending_unsecured_recovery;
    let mut fixed = row.collateral.pending_fixed_cash_recovery;
    let mut maintenance = row.collateral.maintenance_rule.threshold;
    let mut restore = row.collateral.restore_coverage;
    for loading in row.loadings {
        if loading.column >= coordinates.len() || !loading.coefficient.is_finite() {
            return Err(invalid("rolling panel loading column"));
        }
        let shift = loading.coefficient * coordinates[loading.column];
        match loading.parameter {
            EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Pledge(p)) => {
                match p {
                    EbPledgeRiskParameter::LiquidationHaircut => haircut += shift,
                    EbPledgeRiskParameter::PendingSegregatedFraction => segregated += shift,
                    EbPledgeRiskParameter::PendingUnsecuredRecovery => unsecured += shift,
                    EbPledgeRiskParameter::PendingFixedCashRecovery => fixed += shift,
                    EbPledgeRiskParameter::LiveCoverage => {
                        return Err(invalid("live coverage is not an actual-share coordinate"));
                    }
                }
            }
            EbRollingPanelParameter::Primitive(
                EbRollingPledgeRiskParameter::MaintenanceThreshold,
            ) => {
                maintenance += shift;
            }
            EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::RestoreCoverage) => {
                restore += shift;
            }
            EbRollingPanelParameter::Primitive(
                EbRollingPledgeRiskParameter::OwnerThresholdMultiplier(i),
            ) => {
                let mut seen = 0;
                for call in &mut contract.spec.spec.issuer_calls {
                    if let Some(trigger) = call.trigger.as_mut() {
                        if seen == i {
                            trigger.threshold += shift;
                        }
                        seen += 1;
                    }
                }
                for put in &mut contract.spec.spec.holder_puts {
                    if let Some(trigger) = put.trigger.as_mut() {
                        if seen == i {
                            trigger.threshold += shift;
                        }
                        seen += 1;
                    }
                }
                for reset in &mut contract.spec.spec.resets {
                    if let Some(trigger) = reset.trigger.as_mut() {
                        if seen == i {
                            trigger.threshold += shift;
                        }
                        seen += 1;
                    }
                }
            }
            EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(p)) => {
                shift_market(&mut market, &mut model, &mut delivery, p, shift)?;
            }
            EbRollingPanelParameter::IssuerMarginalHazardPillar(k) => {
                if let Some(v) = model.intensities.issuer_only.get_mut(k) {
                    *v += shift;
                } else {
                    return Err(invalid("issuer marginal hazard pillar out of range"));
                }
            }
            EbRollingPanelParameter::UnderlyingMarginalHazardPillar(k) => {
                if let Some(v) = model.intensities.underlying_only.get_mut(k) {
                    *v += shift;
                } else {
                    return Err(invalid("underlying marginal hazard pillar out of range"));
                }
            }
            EbRollingPanelParameter::CommonHazardAtFixedMarginalsPillar(k) => {
                let (i, u, c) = (
                    model.intensities.issuer_only.get_mut(k),
                    model.intensities.underlying_only.get_mut(k),
                    model.intensities.common.get_mut(k),
                );
                match (i, u, c) {
                    (Some(i), Some(u), Some(c)) => {
                        *i -= shift;
                        *u -= shift;
                        *c += shift;
                    }
                    _ => return Err(invalid("common marginal hazard pillar out of range")),
                }
            }
        }
    }
    Ok((
        contract,
        market,
        model,
        delivery,
        haircut,
        segregated,
        unsecured,
        fixed,
        maintenance,
        restore,
    ))
}

fn evaluate_row(
    row: &EbRollingPanelRow<'_>,
    coordinates: &[f64],
    ncoords: usize,
) -> Result<PanelRowEvaluation, CcbError> {
    let (
        contract,
        market,
        model,
        delivery,
        haircut,
        segregated,
        unsecured,
        fixed,
        maintenance_threshold,
        restore_coverage,
    ) = apply_coordinates(row, coordinates)?;
    let mut maintenance = row.collateral.maintenance_rule;
    // `apply_coordinates` stores the remaining scalar perturbations in the
    // local terms below; preserve the immutable share/history slices.
    let terms = EbRollingCollateralTerms {
        share_levels: row.collateral.share_levels,
        initial_level: row.collateral.initial_level,
        observation_dates: row.collateral.observation_dates,
        maintenance_rule: {
            maintenance.threshold = maintenance_threshold;
            maintenance
        },
        initial_maintenance_history: row.collateral.initial_maintenance_history,
        restore_coverage,
        liquidation_haircut: haircut,
        pending_segregated_fraction: segregated,
        pending_unsecured_recovery: unsecured,
        pending_fixed_cash_recovery: fixed,
    };
    let mut spreads = row.spreads;
    for loading in row.loadings {
        if let EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(p)) =
            loading.parameter
        {
            let shift = loading.coefficient * coordinates[loading.column];
            match p {
                EbTwoNameRiskParameter::LiquidityOas => spreads.liquidity_oas += shift,
                EbTwoNameRiskParameter::PendingBorrow => spreads.pending_borrow_shift += shift,
                _ => {}
            }
        }
    }
    let mut risk = Vec::<EbRollingPledgeRiskParameter>::new();
    for loading in row.loadings {
        for (p, _) in panel_directions(loading.parameter) {
            if !risk.contains(&p) {
                risk.push(p);
            }
        }
    }
    let mut prices = vec![0.0; ncoords];
    let mut cash_jac = vec![0.0; ncoords];
    let (value, cash, status) = match row.instrument {
        EbRollingPanelInstrument::Bond(claim) => {
            let report = price_eb_rolling_window_pledge_delivery_with_tangents(
                &contract,
                &market,
                &model,
                claim,
                &delivery,
                &terms,
                row.future_sessions,
                row.clauses,
                spreads,
                row.numerics,
                &EbRollingPledgeTangentRequest { parameters: &risk },
            )?;
            for loading in row.loadings {
                for (p, direction) in panel_directions(loading.parameter) {
                    if let Some(s) = report.sensitivities.iter().find(|s| s.parameter == p) {
                        if let Some(v) = s.price {
                            prices[loading.column] += loading.coefficient * direction * v;
                        }
                        if let Some(v) = s.cash_component {
                            cash_jac[loading.column] += loading.coefficient * direction * v;
                        }
                    }
                }
            }
            let status = report
                .sensitivities
                .iter()
                .map(|s| s.status)
                .find(|s| *s != DeliveryDerivativeStatus::SmoothBranch)
                .unwrap_or(DeliveryDerivativeStatus::SmoothBranch);
            (report.dirty_value, report.cash_component, status)
        }
        EbRollingPanelInstrument::Anchor(anchor) => {
            let mut arisk = Vec::new();
            for loading in row.loadings {
                for (p, _) in anchor_directions(loading.parameter) {
                    if !arisk.contains(&p) {
                        arisk.push(p);
                    }
                }
            }
            let report = price_eb_two_name_anchor_with_tangents(
                &market,
                &model,
                anchor,
                &rolling_config(row.numerics, &market, anchor),
                &EbTwoNameTangentRequest { parameters: &arisk },
            )?;
            for loading in row.loadings {
                for (p, direction) in anchor_directions(loading.parameter) {
                    if let Some(s) = report.sensitivities.iter().find(|s| s.parameter == p) {
                        if let Some(v) = s.price {
                            prices[loading.column] += loading.coefficient * direction * v;
                        }
                        if let Some(v) = s.cash_component {
                            cash_jac[loading.column] += loading.coefficient * direction * v;
                        }
                    }
                }
            }
            let status = report
                .sensitivities
                .iter()
                .map(|s| s.status)
                .find(|s| *s != DeliveryDerivativeStatus::SmoothBranch)
                .unwrap_or(DeliveryDerivativeStatus::SmoothBranch);
            (report.dirty_value, report.cash_component, status)
        }
    };
    Ok((value, cash, prices, cash_jac, status))
}

fn oas_value_and_slope(row: &EbRollingPanelRow<'_>, dirty: f64) -> Result<(f64, f64), CcbError> {
    let reference = row
        .oas_reference
        .ok_or_else(|| invalid("rolling OAS requires an immutable reference"))?;
    let EbRollingPanelInstrument::Bond(claim) = row.instrument else {
        return Err(invalid("rolling OAS is only defined for bond rows"));
    };
    let eval = |shift: f64| -> Result<(f64, f64), CcbError> {
        let mut spreads = reference.spreads;
        spreads.liquidity_oas += shift;
        let report = price_eb_rolling_window_pledge_delivery_with_tangents(
            row.contract,
            reference.market,
            reference.model,
            claim,
            reference.delivery,
            reference.collateral,
            reference.future_sessions,
            reference.clauses,
            spreads,
            row.numerics,
            &EbRollingPledgeTangentRequest {
                parameters: &[EbRollingPledgeRiskParameter::Market(
                    EbTwoNameRiskParameter::LiquidityOas,
                )],
            },
        )?;
        let slope = report
            .sensitivities
            .first()
            .and_then(|s| s.price)
            .ok_or_else(|| invalid("rolling OAS reference tangent unavailable"))?;
        Ok((report.dirty_value - dirty, slope))
    };
    let (lo, hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(invalid("invalid rolling OAS bracket"));
    }
    let flo = eval(lo)?.0;
    let fhi = eval(hi)?.0;
    if !flo.is_finite() || !fhi.is_finite() {
        return Err(invalid("rolling OAS quote outside reference bracket"));
    }
    if flo == 0.0 {
        let slope = eval(lo)?.1;
        return Ok((lo, slope));
    }
    if fhi == 0.0 {
        let slope = eval(hi)?.1;
        return Ok((hi, slope));
    }
    if flo.signum() == fhi.signum() {
        return Err(invalid("rolling OAS quote outside reference bracket"));
    }
    let oas = brent_solve(|z| eval(z).map_or(f64::NAN, |(f, _)| f), lo, hi, 1e-12, 128)
        .map_err(|_| invalid("rolling OAS inversion"))?;
    let slope = eval(oas)?.1;
    if !slope.is_finite() || slope.abs() < 1e-14 {
        return Err(invalid("singular rolling OAS reference"));
    }
    Ok((oas, slope))
}

fn quote_value(row: &EbRollingPanelRow<'_>, dirty: f64) -> Result<f64, CcbError> {
    match row.quote {
        DeliveryFitQuote::CashPerPosition { .. } => Ok(dirty),
        DeliveryFitQuote::Bond { quote, .. } => match quote.convention {
            QuoteConvention::DirtyPrice | QuoteConvention::CleanPrice => {
                Ok(model_quote_value(row.contract, dirty, quote.convention))
            }
            QuoteConvention::Oas => oas_value_and_slope(row, dirty).map(|(oas, _)| oas),
            QuoteConvention::Yield => {
                Err(invalid("yield quotes are unsupported for rolling panel"))
            }
        },
    }
}

pub fn prepare_eb_rolling_panel<'a>(
    rows: &'a [EbRollingPanelRow<'a>],
    config: &'a EbRollingPanelFitConfig,
) -> Result<PreparedEbRollingPanel<'a>, CcbError> {
    if rows.is_empty() || rows.len() > config.max_rows || config.max_rows == 0 {
        return Err(invalid("invalid rolling panel row budget"));
    }
    if config.max_total_work == 0
        || !config.quote_tolerance.is_finite()
        || config.quote_tolerance <= 0.0
        || !config.inverse_backward_tolerance.is_finite()
        || config.inverse_backward_tolerance <= 0.0
    {
        return Err(invalid("invalid rolling panel work/tolerance budget"));
    }
    if config.solver.bounds.len() > 32
        || config.solver.bounds.len() != config.solver.initial_shifts.len()
        || config.solver.bounds.len() != config.solver.scales.len()
        || config.solver.bounds.len() != config.solver.prior_center.len()
        || config.solver.bounds.len() != config.solver.prior_precision.len()
        || config.transforms.len() > config.solver.bounds.len()
    {
        return Err(invalid("invalid rolling panel solver dimensions"));
    }
    if rows
        .len()
        .checked_mul(config.solver.bounds.len().max(1))
        .is_none_or(|work| work > config.max_total_work)
    {
        return Err(CcbError::ResourceLimit("rolling panel work budget".into()));
    }
    for transform in &config.transforms {
        validate_transform(*transform)?;
    }
    for (row_index, row) in rows.iter().enumerate() {
        if row.row_id.is_empty()
            || rows[..row_index]
                .iter()
                .any(|candidate| candidate.row_id == row.row_id)
        {
            return Err(invalid("rolling panel row ids must be unique and nonempty"));
        }
        for loading in row.loadings {
            if loading.column >= config.solver.bounds.len() || !loading.coefficient.is_finite() {
                return Err(invalid("rolling panel loading outside solver coordinates"));
            }
        }
    }
    Ok(PreparedEbRollingPanel { rows, config })
}

pub fn evaluate_eb_rolling_panel(
    prepared: &PreparedEbRollingPanel<'_>,
    physical_coordinates: &[f64],
) -> Result<EbRollingPanelEvaluation, CcbError> {
    let n = prepared.config.solver.bounds.len();
    if physical_coordinates.len() != n || physical_coordinates.iter().any(|x| !x.is_finite()) {
        return Err(invalid("rolling panel coordinate shape"));
    }
    let mut out = EbRollingPanelEvaluation {
        native_quotes: Vec::with_capacity(prepared.rows.len()),
        dirty_cash_values: Vec::with_capacity(prepared.rows.len()),
        cash_components: Vec::with_capacity(prepared.rows.len()),
        quote_jacobian: Vec::with_capacity(prepared.rows.len()),
        cash_jacobian: Vec::with_capacity(prepared.rows.len()),
        branch_status: Vec::with_capacity(prepared.rows.len()),
    };
    for row in prepared.rows {
        let (dirty, cash, derivatives, cash_derivatives, status) =
            evaluate_row(row, physical_coordinates, n)?;
        let native = quote_value(row, dirty)?;
        let mut quote_derivatives = derivatives;
        match row.quote {
            DeliveryFitQuote::Bond { quote, .. } => match quote.convention {
                QuoteConvention::DirtyPrice | QuoteConvention::CleanPrice => {
                    let factor = 100.0 / row.contract.spec.spec.face_per_unit;
                    for derivative in &mut quote_derivatives {
                        *derivative *= factor;
                    }
                }
                QuoteConvention::Oas => {
                    let (_, slope) = oas_value_and_slope(row, dirty)?;
                    for derivative in &mut quote_derivatives {
                        *derivative = -*derivative / slope;
                    }
                }
                QuoteConvention::Yield => {
                    return Err(invalid("yield quotes are unsupported for rolling panel"));
                }
            },
            DeliveryFitQuote::CashPerPosition { .. } => {}
        }
        out.native_quotes.push(native);
        out.dirty_cash_values.push(dirty);
        out.cash_components.push(cash);
        out.quote_jacobian.push(quote_derivatives);
        out.cash_jacobian.push(cash_derivatives);
        out.branch_status.push(status);
    }
    Ok(out)
}

fn panel_evaluation(
    prepared: &PreparedEbRollingPanel<'_>,
    z: &[f64],
) -> Result<DeliveryEvaluation, CcbError> {
    let (x, dx_dz) = transform_coordinates(prepared.config, z)?;
    let mut e = evaluate_eb_rolling_panel(prepared, &x)?;
    for row in &mut e.quote_jacobian {
        for (j, derivative) in row.iter_mut().enumerate() {
            *derivative *= dx_dz[j];
        }
    }
    for row in &mut e.cash_jacobian {
        for (j, derivative) in row.iter_mut().enumerate() {
            *derivative *= dx_dz[j];
        }
    }
    let mut out = DeliveryEvaluation {
        quotes: e.native_quotes.clone(),
        residuals: Vec::with_capacity(e.native_quotes.len()),
        cash: e.cash_components.clone(),
        jac: e.quote_jacobian.clone(),
        cash_jac: e.cash_jacobian.clone(),
        data: Vec::new(),
        robust: Vec::new(),
        status: e.branch_status.clone(),
        objective: 0.0,
    };
    let cfg = &prepared.config.solver;
    for (i, row) in prepared.rows.iter().enumerate() {
        let (target, weight, scale) = row.quote.data();
        let residual = (e.native_quotes[i] - target) / scale;
        out.residuals.push(residual);
        let robust = cfg.huber_delta.map_or(1.0, |delta| {
            if residual.abs() > delta {
                delta / residual.abs()
            } else {
                1.0
            }
        });
        out.robust.push(robust);
        out.data.push(
            e.quote_jacobian[i]
                .iter()
                .zip(&cfg.scales)
                .map(|(v, d)| weight.sqrt() * v * d / scale)
                .collect(),
        );
        out.objective += weight * 0.5 * residual * residual;
    }
    Ok(out)
}

pub fn calibrate_eb_rolling_pledge_panel_joint(
    prepared: &PreparedEbRollingPanel<'_>,
) -> Result<EbRollingPanelFitReport, CcbError> {
    let cfg = prepared.config.solver.shared();
    let quotes: Vec<_> = prepared.rows.iter().map(|r| r.quote).collect();
    validate_delivery_fit_config(&quotes, &cfg)?;
    let mut fit = bounded_delivery_fit(&quotes, &cfg, |x, _refine, _work| {
        panel_evaluation(prepared, x)
    })?;
    // The nonlinear solver works in z-coordinates. Public reports and quote
    // risk are physical-coordinate quantities, so undo the exact chain rule
    // scaling before exposing the fit.
    let (physical, dz) = transform_coordinates(prepared.config, &fit.fitted_shifts)?;
    fit.fitted_shifts = physical;
    for row in &mut fit.quote_jacobian {
        for (j, derivative) in row.iter_mut().enumerate() {
            *derivative /= dz[j];
        }
    }
    for row in &mut fit.cash_jacobian {
        for (j, derivative) in row.iter_mut().enumerate() {
            *derivative /= dz[j];
        }
    }
    let data: Vec<Vec<f64>> = fit
        .quote_jacobian
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let (_, weight, scale) = prepared.rows[i].quote.data();
            let factor = weight.max(0.0).sqrt() / scale;
            row.iter().map(|value| factor * value).collect()
        })
        .collect();
    let svd = DataSvd::new(&data);
    fit.data_singular_values = svd.singular_values().to_vec();
    fit.effective_rank = svd.rank(prepared.config.solver.rank_tolerance);
    let free = prepared
        .config
        .solver
        .bounds
        .iter()
        .filter(|(lower, upper)| lower < upper)
        .count();
    fit.identifiable = fit.effective_rank == free;
    fit.condition_number = if fit.effective_rank == free {
        let values = svd.singular_values();
        values.first().copied().unwrap_or(f64::INFINITY)
            / values.last().copied().unwrap_or(f64::INFINITY)
    } else {
        f64::INFINITY
    };
    let risk = checked_eb_rolling_panel_quote_risk(prepared, &fit)?;
    Ok(EbRollingPanelFitReport {
        fit,
        quote_risk: risk,
    })
}

pub fn checked_eb_rolling_panel_quote_risk(
    prepared: &PreparedEbRollingPanel<'_>,
    fit: &CbDeliveryCalibrationReport,
) -> Result<EbRollingPanelQuoteRisk, CcbError> {
    let method = prepared.config.quote_risk_method;
    let m = fit.quote_jacobian.len();
    let n = fit.fitted_shifts.len();
    if n == 0 || fit.quote_jacobian.iter().any(|row| row.len() != n) {
        return Err(invalid("rolling panel quote Jacobian shape"));
    }
    let quotes: Vec<_> = prepared.rows.iter().map(|row| row.quote).collect();
    let weights: Vec<f64> = quotes.iter().map(|quote| quote.data().1).collect();
    let scales: Vec<f64> = quotes.iter().map(|quote| quote.data().2).collect();
    let data: Vec<Vec<f64>> = fit
        .quote_jacobian
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let factor = weights[i].max(0.0).sqrt() / scales[i];
            row.iter().map(|value| factor * value).collect()
        })
        .collect();
    let svd = DataSvd::new(&data);
    let singular_values = svd.singular_values().to_vec();
    let effective_rank = svd.rank(prepared.config.solver.rank_tolerance);
    let max_quote_residual = fit
        .model_quotes
        .iter()
        .zip(&quotes)
        .map(|(value, quote)| (value - quote.data().0).abs())
        .fold(0.0, f64::max);
    let mut status = if !fit.converged {
        EbRollingPanelRiskStatus::Nonconverged
    } else if max_quote_residual > prepared.config.quote_tolerance
        || matches!(method, EbRollingPanelRiskMethod::ExactSquareIft) && m != n
    {
        EbRollingPanelRiskStatus::NonexactResidual
    } else if fit.active_bounds.iter().any(|hit| *hit) {
        EbRollingPanelRiskStatus::ActiveSetTransition
    } else if fit
        .branch_status
        .iter()
        .any(|branch| *branch != DeliveryDerivativeStatus::SmoothBranch)
    {
        EbRollingPanelRiskStatus::Nonsmooth
    } else if effective_rank < n {
        EbRollingPanelRiskStatus::RankDeficient
    } else if fit.prior_used || prepared.config.solver.huber_delta.is_some() {
        EbRollingPanelRiskStatus::PriorOrRobustLoss
    } else {
        EbRollingPanelRiskStatus::Available
    };
    let mut by_quote = vec![vec![0.0; n]; m];
    if status == EbRollingPanelRiskStatus::Available {
        match method {
            EbRollingPanelRiskMethod::ExactSquareIft => {
                let mut rhs = vec![0.0; m];
                for (quote, output) in by_quote.iter_mut().enumerate() {
                    rhs[quote] = weights[quote].max(0.0).sqrt() / scales[quote];
                    *output = svd.solve(&rhs, prepared.config.solver.rank_tolerance);
                    rhs[quote] = 0.0;
                }
            }
            EbRollingPanelRiskMethod::ScaledWeightedPseudoinverse => {
                for (quote, output) in by_quote.iter_mut().enumerate() {
                    let mut rhs = vec![0.0; m];
                    rhs[quote] = weights[quote].max(0.0).sqrt() / scales[quote];
                    *output = svd.solve(&rhs, prepared.config.solver.rank_tolerance);
                }
            }
            EbRollingPanelRiskMethod::FrozenWeightGaussNewton { ridge } => {
                if !ridge.is_finite() || ridge < 0.0 {
                    return Err(invalid("invalid frozen Gauss-Newton ridge"));
                }
                if ridge == 0.0 {
                    for (quote, output) in by_quote.iter_mut().enumerate() {
                        let mut rhs = vec![0.0; m];
                        rhs[quote] = weights[quote].max(0.0).sqrt() / scales[quote];
                        *output = svd.solve(&rhs, prepared.config.solver.rank_tolerance);
                    }
                } else {
                    let mut augmented = data.clone();
                    for j in 0..n {
                        let mut row = vec![0.0; n];
                        row[j] = ridge.sqrt();
                        augmented.push(row);
                    }
                    let ridge_svd = DataSvd::new(&augmented);
                    for (quote, output) in by_quote.iter_mut().enumerate() {
                        let mut rhs = vec![0.0; m + n];
                        rhs[quote] = weights[quote].max(0.0).sqrt() / scales[quote];
                        *output = ridge_svd.solve(&rhs, prepared.config.solver.rank_tolerance);
                    }
                }
            }
        }
    }
    let mut relative_backward_residual = 0.0_f64;
    if status == EbRollingPanelRiskStatus::Available {
        // Check the actual weighted normal equations. For an exact square fit
        // also check the direct left-inverse identity.
        for (quote, inverse) in by_quote.iter().enumerate() {
            let target = (0..m)
                .map(|i| {
                    let residual = fit.quote_jacobian[i]
                        .iter()
                        .zip(inverse)
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        - f64::from(i == quote);
                    weights[i].max(0.0) * residual / scales[i].powi(2)
                })
                .collect::<Vec<_>>();
            let ridge = match method {
                EbRollingPanelRiskMethod::FrozenWeightGaussNewton { ridge } => ridge,
                _ => 0.0,
            };
            let normal = (0..n)
                .map(|j| {
                    fit.quote_jacobian
                        .iter()
                        .enumerate()
                        .map(|(i, row)| row[j] * target[i])
                        .sum::<f64>()
                        + ridge * inverse[j]
                })
                .fold(0.0_f64, |a, b| a.max(b.abs()));
            relative_backward_residual = relative_backward_residual.max(normal);
            if m == n && matches!(method, EbRollingPanelRiskMethod::ExactSquareIft) {
                relative_backward_residual = relative_backward_residual.max(
                    fit.quote_jacobian
                        .iter()
                        .enumerate()
                        .map(|(i, row)| {
                            (row.iter()
                                .zip(&by_quote[quote])
                                .map(|(a, b)| a * b)
                                .sum::<f64>()
                                - f64::from(i == quote))
                            .abs()
                        })
                        .fold(0.0, f64::max),
                );
            }
        }
        let ridge_scale = match method {
            EbRollingPanelRiskMethod::FrozenWeightGaussNewton { ridge } => ridge,
            _ => 0.0,
        };
        let scale = fit
            .quote_jacobian
            .iter()
            .flatten()
            .map(|value| value.abs())
            .fold(ridge_scale, f64::max);
        relative_backward_residual /= scale.max(1.0);
        if relative_backward_residual > prepared.config.inverse_backward_tolerance {
            status = EbRollingPanelRiskStatus::BackwardResidualFailed;
        }
    }
    Ok(EbRollingPanelQuoteRisk {
        method,
        status,
        by_quote: (status == EbRollingPanelRiskStatus::Available).then_some(by_quote),
        singular_values,
        effective_rank,
        relative_backward_residual,
    })
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let a_prime = s - b;
    let b_prime = s - a_prime;
    (s, (a - a_prime) + (b - b_prime))
}

fn two_diff(a: f64, b: f64) -> EbRollingPanelTwofold {
    let hi = a - b;
    let a_prime = hi + b;
    let b_prime = a_prime - hi;
    EbRollingPanelTwofold {
        hi,
        lo: (a - a_prime) - (b - b_prime),
    }
}

fn sum_twofolds(wedges: &[EbRollingPanelTwofold; 6]) -> EbRollingPanelTwofold {
    let mut hi = 0.0;
    let mut lo = 0.0;
    for wedge in wedges {
        let (next_hi, err) = two_sum(hi, wedge.hi);
        hi = next_hi;
        lo += err + wedge.lo;
    }
    EbRollingPanelTwofold { hi, lo }
}

fn twofold_residual(total: EbRollingPanelTwofold, excess: EbRollingPanelTwofold) -> f64 {
    let head = two_diff(total.hi, excess.hi);
    head.hi + (head.lo + (total.lo - excess.lo))
}

fn strip_to_straight_contract(contract: &ResolvedConvertibleBond) -> ResolvedConvertibleBond {
    let mut straight = contract.clone();
    straight.spec.spec.issuer_calls.clear();
    straight.spec.spec.holder_puts.clear();
    straight.spec.spec.resets.clear();
    straight.spec.spec.conversion.window_start = straight.spec.spec.maturity_date.add_days(1);
    straight.spec.spec.conversion.mandatory_conversion_date = None;
    straight.spec.spec.conversion.initial_ratio = 0.0;
    straight.state.conversion_ratio = 0.0;
    straight.conversion_available.fill(false);
    straight.future_exchange_dates.clear();
    straight.exercise_schedules.clear();
    straight.event_book.events.retain(|event| {
        !matches!(
            event.kind,
            crate::events::EventKind::IssuerCall { .. }
                | crate::events::EventKind::HolderPut { .. }
                | crate::events::EventKind::MandatoryConversion
                | crate::events::EventKind::Reset { .. }
        )
    });
    straight
}

fn immediate_exchange_contract(contract: &ResolvedConvertibleBond) -> ResolvedConvertibleBond {
    let mut immediate = contract.clone();
    immediate.spec.spec.issuer_calls.clear();
    immediate.spec.spec.holder_puts.clear();
    immediate.spec.spec.resets.clear();
    immediate.spec.spec.conversion.mandatory_conversion_date = None;
    immediate.exercise_schedules.retain(|schedule| {
        !matches!(
            schedule.kind,
            crate::events::ExerciseScheduleKind::IssuerCall
                | crate::events::ExerciseScheduleKind::HolderPut
        )
    });
    immediate.event_book.events.retain(|event| {
        !matches!(
            event.kind,
            crate::events::EventKind::IssuerCall { .. }
                | crate::events::EventKind::HolderPut { .. }
                | crate::events::EventKind::MandatoryConversion
                | crate::events::EventKind::Reset { .. }
        )
    });
    immediate
}

fn stage_terms<'a>(
    row: &'a EbRollingPanelRow<'a>,
    stage: usize,
) -> (
    ResolvedConvertibleBond,
    EbTwoNameJumpModel,
    EbTwoNameDeliveryPolicy,
    EbRollingCollateralTerms<'a>,
    DeliverySpreads,
) {
    let mut contract = row.contract.clone();
    if stage == 0 {
        contract = strip_to_straight_contract(&contract);
    } else if stage == 1 {
        contract = immediate_exchange_contract(&contract);
    }
    let mut model = row.model.clone();
    if stage < 5 {
        // The pre-common-default stages remove only the *dependence* carried
        // by the common leg.  Moving that hazard into both single-name legs
        // keeps each marginal survival curve unchanged instead of silently
        // reducing issuer and underlying default probabilities.
        for k in 0..model.intensities.common.len() {
            let common = model.intensities.common[k];
            model.intensities.issuer_only[k] += common;
            model.intensities.underlying_only[k] += common;
            model.intensities.common[k] = 0.0;
        }
        model.issuer_only_stock_loss = 0.0;
    }
    let mut delivery = *row.delivery;
    let mut spreads = row.spreads;
    let mut collateral = EbRollingCollateralTerms {
        share_levels: row.collateral.share_levels,
        initial_level: row.collateral.initial_level,
        observation_dates: row.collateral.observation_dates,
        maintenance_rule: row.collateral.maintenance_rule,
        initial_maintenance_history: row.collateral.initial_maintenance_history,
        restore_coverage: row.collateral.restore_coverage,
        liquidation_haircut: row.collateral.liquidation_haircut,
        pending_segregated_fraction: row.collateral.pending_segregated_fraction,
        pending_unsecured_recovery: row.collateral.pending_unsecured_recovery,
        pending_fixed_cash_recovery: row.collateral.pending_fixed_cash_recovery,
    };
    if stage < 3 {
        collateral.restore_coverage = row
            .collateral
            .restore_coverage
            .max(row.collateral.maintenance_rule.threshold);
        collateral.liquidation_haircut = 0.0;
        collateral.pending_segregated_fraction = 0.0;
        collateral.pending_unsecured_recovery = 0.0;
        collateral.pending_fixed_cash_recovery = 0.0;
    }
    if stage < 4 {
        spreads.pending_borrow_shift = 0.0;
        delivery.adjust_elected_shares_for_corporate_actions = false;
        contract.spec.spec.conversion.settlement_lag_days = 0;
        contract.spec.spec.conversion_settlement.settlement_lag_days = 0;
    }
    if stage < 6 {
        spreads.liquidity_oas = 0.0;
    }
    (contract, model, delivery, collateral, spreads)
}

fn debt_reference_value(
    row: &EbRollingPanelRow<'_>,
    z: f64,
    bracket: (f64, f64),
) -> Result<f64, CcbError> {
    let mut strip = Vec::new();
    for event in &row.contract.event_book.events {
        if event.date > row.contract.valuation_date
            && matches!(
                event.kind,
                crate::events::EventKind::Coupon | crate::events::EventKind::Redemption
            )
        {
            let time = (event.date - row.contract.valuation_date) as f64 / 365.0;
            strip.push((time, event.cash_amount));
        }
    }
    if strip.is_empty()
        || strip
            .iter()
            .any(|(_, cash)| !cash.is_finite() || *cash < 0.0)
        || !strip.iter().any(|(time, cash)| *time > 0.0 && *cash > 0.0)
    {
        return Err(invalid("debt OAS reference has no positive cashflow strip"));
    }
    let value = strip
        .iter()
        .map(|(time, cash)| cash * row.market.discount_factor(*time) * (-z * time).exp())
        .sum::<f64>();
    if !value.is_finite() || bracket.0 >= bracket.1 {
        return Err(invalid("invalid debt OAS bracket"));
    }
    Ok(value)
}

pub fn attribute_eb_rolling_pledge_panel_basis(
    prepared: &PreparedEbRollingPanel<'_>,
    fit: EbRollingPanelFitReport,
    debt_oas_bracket: (f64, f64),
) -> Result<EbRollingPanelBasisReport, CcbError> {
    let (lo, hi) = debt_oas_bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(invalid("invalid debt OAS bracket"));
    }
    let names = [
        EbRollingPanelBasisWedge::ImmediateExchangeOptionality,
        EbRollingPanelBasisWedge::RollingCallPutReset,
        EbRollingPanelBasisWedge::LiveSharePledgeAndTopUps,
        EbRollingPanelBasisWedge::SettlementLagFrozenSegregationAndBorrow,
        EbRollingPanelBasisWedge::CommonDefaultAndIssuerStockMark,
        EbRollingPanelBasisWedge::LiquidityOas,
    ];
    let mut attribution = Vec::new();
    for (row_index, row) in prepared.rows.iter().enumerate() {
        let EbRollingPanelInstrument::Bond(_) = row.instrument else {
            continue;
        };
        let (
            calibrated_contract,
            calibrated_market,
            calibrated_model,
            calibrated_delivery,
            haircut,
            segregated,
            unsecured,
            fixed,
            maintenance_threshold,
            restore_coverage,
        ) = apply_coordinates(row, &fit.fit.fitted_shifts)?;
        let mut calibrated_maintenance = row.collateral.maintenance_rule;
        calibrated_maintenance.threshold = maintenance_threshold;
        let calibrated_collateral = EbRollingCollateralTerms {
            share_levels: row.collateral.share_levels,
            initial_level: row.collateral.initial_level,
            observation_dates: row.collateral.observation_dates,
            maintenance_rule: calibrated_maintenance,
            initial_maintenance_history: row.collateral.initial_maintenance_history,
            restore_coverage,
            liquidation_haircut: haircut,
            pending_segregated_fraction: segregated,
            pending_unsecured_recovery: unsecured,
            pending_fixed_cash_recovery: fixed,
        };
        let mut calibrated_spreads = row.spreads;
        for loading in row.loadings {
            if let EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(p)) =
                loading.parameter
            {
                let shift = loading.coefficient * fit.fit.fitted_shifts[loading.column];
                match p {
                    EbTwoNameRiskParameter::LiquidityOas => {
                        calibrated_spreads.liquidity_oas += shift
                    }
                    EbTwoNameRiskParameter::PendingBorrow => {
                        calibrated_spreads.pending_borrow_shift += shift
                    }
                    _ => {}
                }
            }
        }
        let calibrated_row = EbRollingPanelRow {
            row_id: row.row_id,
            contract: &calibrated_contract,
            market: &calibrated_market,
            model: &calibrated_model,
            delivery: &calibrated_delivery,
            collateral: &calibrated_collateral,
            clauses: row.clauses,
            future_sessions: row.future_sessions,
            spreads: calibrated_spreads,
            numerics: row.numerics,
            instrument: row.instrument,
            quote: row.quote,
            loadings: row.loadings,
            oas_reference: row.oas_reference,
        };
        let EbRollingPanelInstrument::Bond(claim) = calibrated_row.instrument else {
            unreachable!();
        };
        let mut stage_values = [0.0; 7];
        for (stage, stage_value) in stage_values.iter_mut().enumerate() {
            let (contract, model, delivery, mut collateral, spreads) =
                stage_terms(&calibrated_row, stage);
            let zero_shares = [0.0_f64];
            if stage < 3 {
                collateral.share_levels = &zero_shares;
                collateral.initial_level = 0;
            }
            let report = price_eb_rolling_window_pledge_delivery_with_tangents(
                &contract,
                calibrated_row.market,
                &model,
                claim,
                &delivery,
                &collateral,
                row.future_sessions,
                row.clauses,
                spreads,
                row.numerics,
                &EbRollingPledgeTangentRequest { parameters: &[] },
            )?;
            *stage_value = report.dirty_value;
        }
        let mut dirty_wedges = [EbRollingPanelTwofold::default(); 6];
        for k in 0..6 {
            dirty_wedges[k] = two_diff(stage_values[k + 1], stage_values[k]);
        }
        let floor = debt_reference_value(&calibrated_row, hi, debt_oas_bracket)?;
        let floor_lo = debt_reference_value(&calibrated_row, lo, debt_oas_bracket)?;
        if !floor.is_finite() || !floor_lo.is_finite() {
            return Err(invalid("debt OAS reference is nonfinite"));
        }
        let mut debt_equivalent_oas = [0.0; 7];
        for (k, stage) in stage_values.iter().enumerate() {
            let f_lo = debt_reference_value(&calibrated_row, lo, debt_oas_bracket)? - *stage;
            let f_hi = debt_reference_value(&calibrated_row, hi, debt_oas_bracket)? - *stage;
            if !f_lo.is_finite()
                || !f_hi.is_finite()
                || (f_lo != 0.0 && f_hi != 0.0 && f_lo.signum() == f_hi.signum())
            {
                return Err(invalid("stage outside debt OAS bracket"));
            }
            debt_equivalent_oas[k] = if f_lo == 0.0 {
                lo
            } else if f_hi == 0.0 {
                hi
            } else {
                brent_solve(
                    |z| {
                        debt_reference_value(&calibrated_row, z, debt_oas_bracket)
                            .unwrap_or(f64::NAN)
                            - *stage
                    },
                    lo,
                    hi,
                    1e-13,
                    128,
                )
                .map_err(|_| invalid("debt-equivalent OAS inversion failed"))?
            };
        }
        let mut oas_wedges = [EbRollingPanelTwofold::default(); 6];
        for k in 0..6 {
            oas_wedges[k] = two_diff(debt_equivalent_oas[k + 1], debt_equivalent_oas[k]);
        }
        let dirty_total = sum_twofolds(&dirty_wedges);
        let oas_total = sum_twofolds(&oas_wedges);
        let dirty_excess = two_diff(stage_values[6], stage_values[0]);
        let oas_excess = two_diff(debt_equivalent_oas[6], debt_equivalent_oas[0]);
        let price_identity_residual = twofold_residual(dirty_total, dirty_excess);
        let spread_identity_residual = twofold_residual(oas_total, oas_excess);
        if price_identity_residual.abs() >= 1e-13 || spread_identity_residual.abs() >= 1e-13 {
            return Err(invalid("rolling panel basis telescoping precision"));
        }
        attribution.push(EbRollingPanelAttribution {
            row_index,
            dirty_stage_values: stage_values,
            wedge_names: names,
            dirty_wedges,
            dirty_excess_over_floor: dirty_excess,
            debt_equivalent_oas,
            oas_wedges,
            price_identity_residual,
            spread_identity_residual,
        });
    }
    Ok(EbRollingPanelBasisReport {
        calibration: fit,
        live_bond_attribution: attribution,
    })
}
