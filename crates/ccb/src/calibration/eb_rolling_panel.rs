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
    price_eb_rolling_window_pledge_delivery_with_tangents, price_eb_two_name_anchor_with_work,
    with_pide_work,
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

#[derive(Clone, Copy, Debug)]
pub struct CheckedEbRollingPanelRiskConfig {
    pub max_condition: f64,
    pub singular_absolute_tolerance: f64,
    pub singular_relative_tolerance: f64,
    pub inverse_backward_tolerance: f64,
}

impl Default for CheckedEbRollingPanelRiskConfig {
    fn default() -> Self {
        Self {
            max_condition: 1.0e12,
            singular_absolute_tolerance: 1.0e-12,
            singular_relative_tolerance: 1.0e-10,
            inverse_backward_tolerance: 1.0e-9,
        }
    }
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
            let curve = market
                .borrow_curve
                .as_mut()
                .ok_or_else(|| invalid("carry loading requires a borrow curve"))?;
            for value in &mut curve.values {
                *value += shift;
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
                let owner = crate::resolve::clause_owner_for_trigger_slot(&contract, i)?;
                let current = match owner {
                    crate::resolve::ClauseOwner::Call(index) => contract
                        .spec
                        .spec
                        .issuer_calls
                        .get(index)
                        .and_then(|call| call.trigger)
                        .map(|trigger| trigger.threshold),
                    crate::resolve::ClauseOwner::Put(index) => contract
                        .spec
                        .spec
                        .holder_puts
                        .get(index)
                        .and_then(|put| put.trigger)
                        .map(|trigger| trigger.threshold),
                    crate::resolve::ClauseOwner::Reset(index) => contract
                        .spec
                        .spec
                        .resets
                        .get(index)
                        .and_then(|reset| reset.trigger)
                        .map(|trigger| trigger.threshold),
                }
                .ok_or_else(|| invalid("owner threshold slot is not triggered"))?;
                crate::resolve::override_clause_owner_threshold(
                    &mut contract,
                    owner,
                    current + shift,
                )?;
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
            let status = report.sensitivities.iter().fold(
                DeliveryDerivativeStatus::SmoothBranch,
                |status, sensitivity| merge_delivery_status(status, sensitivity.status),
            );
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
            let report = price_eb_two_name_anchor_with_work(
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
            let status = report.sensitivities.iter().fold(
                DeliveryDerivativeStatus::SmoothBranch,
                |status, sensitivity| merge_delivery_status(status, sensitivity.status),
            );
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
    let primal = |shift: f64| -> Result<f64, CcbError> {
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
            &EbRollingPledgeTangentRequest { parameters: &[] },
        )?;
        Ok(report.dirty_value - dirty)
    };
    let (lo, hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(invalid("invalid rolling OAS bracket"));
    }
    let flo = primal(lo)?;
    let fhi = primal(hi)?;
    if !flo.is_finite() || !fhi.is_finite() {
        return Err(invalid("rolling OAS quote outside reference bracket"));
    }
    if flo == 0.0 {
        let root = lo;
        let mut spreads = reference.spreads;
        spreads.liquidity_oas += root;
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
        return Ok((root, slope));
    }
    if fhi == 0.0 {
        let root = hi;
        let mut spreads = reference.spreads;
        spreads.liquidity_oas += root;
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
        return Ok((root, slope));
    }
    if flo.signum() == fhi.signum() {
        return Err(invalid("rolling OAS quote outside reference bracket"));
    }
    let oas = brent_solve(|z| primal(z).unwrap_or(f64::NAN), lo, hi, 1e-12, 128)
        .map_err(|_| invalid("rolling OAS inversion"))?;
    let mut spreads = reference.spreads;
    spreads.liquidity_oas += oas;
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
            if matches!(
                loading.parameter,
                EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                    EbTwoNameRiskParameter::Carry
                ))
            ) && row.market.borrow_curve.is_none()
            {
                return Err(invalid("carry loading requires a borrow curve"));
            }
        }
        // Every marked intensity is affine in the panel coordinates.  The
        // extrema of an affine function over a coordinate box occur at a
        // corner, so checking these three minima is an exact feasibility test
        // for the fixed-marginal (i -= s, u -= s, c += s) direction.
        let pillars = row
            .model
            .intensities
            .issuer_only
            .len()
            .min(row.model.intensities.underlying_only.len())
            .min(row.model.intensities.common.len());
        for pillar in 0..pillars {
            let mut common = Vec::new();
            for loading in row.loadings {
                if matches!(
                    loading.parameter,
                    EbRollingPanelParameter::CommonHazardAtFixedMarginalsPillar(k) if k == pillar
                ) {
                    common.push((loading.column, loading.coefficient));
                }
            }
            if common.is_empty() {
                continue;
            }
            let minimum = |base: f64, sign: f64| {
                base + common
                    .iter()
                    .map(|(column, coefficient)| {
                        let (lo, hi) = config.solver.bounds[*column];
                        sign * coefficient * if sign * coefficient >= 0.0 { lo } else { hi }
                    })
                    .sum::<f64>()
            };
            if !minimum(row.model.intensities.issuer_only[pillar], -1.0).is_finite()
                || !minimum(row.model.intensities.underlying_only[pillar], -1.0).is_finite()
                || !minimum(row.model.intensities.common[pillar], 1.0).is_finite()
                || minimum(row.model.intensities.issuer_only[pillar], -1.0) < 0.0
                || minimum(row.model.intensities.underlying_only[pillar], -1.0) < 0.0
                || minimum(row.model.intensities.common[pillar], 1.0) < 0.0
            {
                return Err(invalid("fixed-marginal hazard box is infeasible"));
            }
        }
    }
    Ok(PreparedEbRollingPanel { rows, config })
}

pub fn evaluate_eb_rolling_panel(
    prepared: &PreparedEbRollingPanel<'_>,
    physical_coordinates: &[f64],
) -> Result<EbRollingPanelEvaluation, CcbError> {
    evaluate_eb_rolling_panel_with_work(prepared, physical_coordinates, &mut [0, 0])
}

fn evaluate_eb_rolling_panel_with_work(
    prepared: &PreparedEbRollingPanel<'_>,
    physical_coordinates: &[f64],
    work: &mut [usize; 2],
) -> Result<EbRollingPanelEvaluation, CcbError> {
    let mut counts = [work[0] as u64, work[1] as u64];
    let result = with_pide_work(
        &mut counts,
        [usize::MAX as u64; 2],
        prepared.config.max_total_work as u64,
        "rolling panel work budget",
        || evaluate_eb_rolling_panel_inner(prepared, physical_coordinates),
    );
    *work = [counts[0] as usize, counts[1] as usize];
    result
}

fn evaluate_eb_rolling_panel_inner(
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
    work: &mut [usize; 2],
) -> Result<DeliveryEvaluation, CcbError> {
    let (x, dx_dz) = transform_coordinates(prepared.config, z)?;
    let mut e = evaluate_eb_rolling_panel_with_work(prepared, &x, work)?;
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
        out.objective += weight * huber_loss(residual, cfg.huber_delta.unwrap_or(f64::INFINITY));
    }
    out.objective = ordered_sum(
        prepared
            .rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let (target, weight, scale) = row.quote.data();
                let residual = (out.quotes[i] - target) / scale;
                weight * huber_loss(residual, cfg.huber_delta.unwrap_or(f64::INFINITY))
            })
            .chain((0..x.len()).map(|j| {
                prior_loss(
                    x[j],
                    cfg.prior_center[j],
                    cfg.prior_precision[j],
                    cfg.scales[j],
                )
            })),
    );
    Ok(out)
}

pub fn calibrate_eb_rolling_pledge_panel_joint(
    prepared: &PreparedEbRollingPanel<'_>,
) -> Result<EbRollingPanelFitReport, CcbError> {
    let cfg = prepared.config.solver.shared();
    let quotes: Vec<_> = prepared.rows.iter().map(|r| r.quote).collect();
    validate_delivery_fit_config(&quotes, &cfg)?;
    let mut cumulative_work = [0, 0];
    let mut fit = bounded_delivery_fit(&quotes, &cfg, |x, _refine, work| {
        let before = cumulative_work;
        let result = panel_evaluation(prepared, x, &mut cumulative_work);
        // The shared solver reports validation separately, but it spends the
        // same panel budget as the fit and its rejected trials.
        for j in 0..2 {
            work[j] = work[j]
                .checked_add(cumulative_work[j] - before[j])
                .ok_or_else(|| {
                    CcbError::ResourceLimit("rolling panel work counter overflow".into())
                })?;
        }
        result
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
    let free_columns: Vec<usize> = prepared
        .config
        .solver
        .bounds
        .iter()
        .enumerate()
        .filter_map(|(j, (lower, upper))| (lower < upper).then_some(j))
        .collect();
    let data: Vec<Vec<f64>> = fit
        .quote_jacobian
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let (_, weight, scale) = prepared.rows[i].quote.data();
            let factor = weight.max(0.0).sqrt() / scale;
            free_columns.iter().map(|&j| factor * row[j]).collect()
        })
        .collect();
    let svd = DataSvd::new(&data);
    fit.data_singular_values = svd.singular_values().to_vec();
    fit.effective_rank = svd.rank(prepared.config.solver.rank_tolerance);
    let free = free_columns.len();
    fit.identifiable = fit.effective_rank == free;
    fit.condition_number = if free == 0 {
        1.0
    } else if fit.effective_rank == free {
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
    let free: Vec<usize> = prepared
        .config
        .solver
        .bounds
        .iter()
        .enumerate()
        .filter_map(|(j, (lower, upper))| (lower < upper).then_some(j))
        .collect();
    if free.is_empty() {
        return Ok(EbRollingPanelQuoteRisk {
            method,
            status: EbRollingPanelRiskStatus::Available,
            by_quote: None,
            singular_values: Vec::new(),
            effective_rank: 0,
            relative_backward_residual: 0.0,
        });
    }
    let data: Vec<Vec<f64>> = fit
        .quote_jacobian
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let factor = weights[i].max(0.0).sqrt() / scales[i];
            free.iter().map(|&j| factor * row[j]).collect()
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
        || matches!(method, EbRollingPanelRiskMethod::ExactSquareIft) && m != free.len()
    {
        EbRollingPanelRiskStatus::NonexactResidual
    } else if free.iter().any(|&j| fit.active_bounds[j]) {
        EbRollingPanelRiskStatus::ActiveSetTransition
    } else if fit
        .branch_status
        .iter()
        .any(|branch| *branch != DeliveryDerivativeStatus::SmoothBranch)
    {
        EbRollingPanelRiskStatus::Nonsmooth
    } else if effective_rank < free.len() {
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
                    let solved = svd.solve(&rhs, prepared.config.solver.rank_tolerance);
                    for (k, &j) in free.iter().enumerate() {
                        output[j] = solved[k];
                    }
                    rhs[quote] = 0.0;
                }
            }
            EbRollingPanelRiskMethod::ScaledWeightedPseudoinverse => {
                for (quote, output) in by_quote.iter_mut().enumerate() {
                    let mut rhs = vec![0.0; m];
                    rhs[quote] = weights[quote].max(0.0).sqrt() / scales[quote];
                    let solved = svd.solve(&rhs, prepared.config.solver.rank_tolerance);
                    for (k, &j) in free.iter().enumerate() {
                        output[j] = solved[k];
                    }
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
                        let solved = svd.solve(&rhs, prepared.config.solver.rank_tolerance);
                        for (k, &j) in free.iter().enumerate() {
                            output[j] = solved[k];
                        }
                    }
                } else {
                    let mut augmented = data.clone();
                    for _ in 0..free.len() {
                        let mut row = vec![0.0; free.len()];
                        row[augmented.len() - data.len()] = ridge.sqrt();
                        augmented.push(row);
                    }
                    let ridge_svd = DataSvd::new(&augmented);
                    for (quote, output) in by_quote.iter_mut().enumerate() {
                        let mut rhs = vec![0.0; m + free.len()];
                        rhs[quote] = weights[quote].max(0.0).sqrt() / scales[quote];
                        let solved = ridge_svd.solve(&rhs, prepared.config.solver.rank_tolerance);
                        for (k, &j) in free.iter().enumerate() {
                            output[j] = solved[k];
                        }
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
            if m == free.len() && matches!(method, EbRollingPanelRiskMethod::ExactSquareIft) {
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

pub fn checked_eb_rolling_panel_quote_risk_with_config(
    prepared: &PreparedEbRollingPanel<'_>,
    fit: &CbDeliveryCalibrationReport,
    config: CheckedEbRollingPanelRiskConfig,
) -> Result<EbRollingPanelQuoteRisk, CcbError> {
    if !config.max_condition.is_finite()
        || config.max_condition <= 0.0
        || !config.singular_absolute_tolerance.is_finite()
        || config.singular_absolute_tolerance < 0.0
        || !config.singular_relative_tolerance.is_finite()
        || config.singular_relative_tolerance < 0.0
        || !config.inverse_backward_tolerance.is_finite()
        || config.inverse_backward_tolerance <= 0.0
    {
        return Err(invalid("invalid checked rolling panel risk tolerances"));
    }
    let mut risk = checked_eb_rolling_panel_quote_risk(prepared, fit)?;
    let free: Vec<usize> = prepared
        .config
        .solver
        .bounds
        .iter()
        .enumerate()
        .filter_map(|(j, (lower, upper))| (lower < upper).then_some(j))
        .collect();
    if free.is_empty() {
        return Ok(risk);
    }
    let matrix: Vec<Vec<f64>> = fit
        .quote_jacobian
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let (_, weight, scale) = prepared.rows[i].quote.data();
            free.iter()
                .map(|&j| weight.max(0.0).sqrt() * row[j] / scale)
                .collect()
        })
        .collect();
    let svd = DataSvd::new(&matrix);
    let values = svd.singular_values();
    let sigma_max = values.first().copied().unwrap_or(0.0);
    let sigma_min = values.last().copied().unwrap_or(0.0);
    let condition = if sigma_min > 0.0 {
        sigma_max / sigma_min
    } else {
        f64::INFINITY
    };
    if svd.rank(prepared.config.solver.rank_tolerance) != free.len()
        || sigma_min
            < config.singular_absolute_tolerance + config.singular_relative_tolerance * sigma_max
        || !condition.is_finite()
        || condition > config.max_condition
        || risk.relative_backward_residual > config.inverse_backward_tolerance
    {
        risk.status = EbRollingPanelRiskStatus::RankDeficient;
        risk.by_quote = None;
    }
    Ok(risk)
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    if !s.is_finite() || !a.is_finite() || !b.is_finite() {
        return (s, 0.0);
    }
    let a_prime = s - b;
    let b_prime = s - a_prime;
    (s, (a - a_prime) + (b - b_prime))
}

fn two_diff(a: f64, b: f64) -> EbRollingPanelTwofold {
    let hi = a - b;
    if !hi.is_finite() || !a.is_finite() || !b.is_finite() {
        return EbRollingPanelTwofold { hi, lo: 0.0 };
    }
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
        let (next_lo, compensation) = two_sum(lo, err);
        let (next_lo, compensation2) = two_sum(next_lo, wedge.lo);
        lo = next_lo + compensation + compensation2;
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

#[cfg(test)]
mod work_tests {
    use super::*;
    use crate::*;

    #[test]
    fn rejected_trials_and_failed_oas_retain_panel_work() {
        let (contract, market, model, mut delivery, frozen) =
            crate::pide::panel_work_tests::eb_fixture();
        delivery.issuer_default =
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 };
        let collateral = EbRollingCollateralTerms {
            share_levels: &[1.0],
            initial_level: 0,
            observation_dates: &[],
            maintenance_rule: TriggerRule {
                threshold: 0.8,
                window_days: 1,
                required_days: 1,
                direction: TriggerDirection::AtMost,
                missing_policy: MissingObservationPolicy::Skip,
            },
            initial_maintenance_history: None,
            restore_coverage: 1.0,
            liquidation_haircut: 0.1,
            pending_segregated_fraction: 0.2,
            pending_unsecured_recovery: 0.3,
            pending_fixed_cash_recovery: 0.4,
        };
        let numerics = EbRollingPledgePideConfig {
            rolling: CbRollingDeliveryPideConfig {
                pide: JumpAfvPideConfig {
                    afv: AfvPdeConfig {
                        spot_nodes: 3,
                        time_steps: 1,
                        smoothing_width: 0.0,
                        future_trigger_mode: FutureTriggerMode::ExactDiscreteState,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                positive_spot_bounds: (1.0, 200.0),
                volatility_cap: 0.5,
                subgrid: CbRollingSubgrid::CellAverage,
            },
            poisson_tail_tolerance: 1e-8,
            max_uniformization_terms: 64,
            max_collateral_states: 2,
        };
        let clauses = DeliveryClauseConfig::default();
        let spreads = DeliverySpreads {
            include_pending_share_oas: true,
            ..Default::default()
        };
        let loadings = [EbRollingPanelLoading {
            column: 0,
            parameter: EbRollingPanelParameter::Primitive(EbRollingPledgeRiskParameter::Market(
                EbTwoNameRiskParameter::LiquidityOas,
            )),
            coefficient: 1.0,
        }];
        let mut rows = [EbRollingPanelRow {
            row_id: "rejected-work",
            contract: &contract,
            market: &market,
            model: &model,
            delivery: &delivery,
            collateral: &collateral,
            clauses: &clauses,
            future_sessions: &[],
            spreads,
            numerics: &numerics,
            instrument: EbRollingPanelInstrument::Bond(EbRollingPledgeClaim::FrozenDelivery {
                delivery: &frozen,
                state: EbNameState::BothAlive,
                segregated_shares_at_election: 0.2,
            }),
            quote: DeliveryFitQuote::CashPerPosition {
                target: 0.0,
                weight: 1.0,
                scale: 1.0,
            },
            loadings: &loadings,
            oas_reference: None,
        }];
        let mut config = EbRollingPanelFitConfig {
            solver: CbHybridDeliveryCalibrationConfig {
                initial_shifts: vec![-2.0],
                bounds: vec![(-2.0, 2.0)],
                initial_damping: 1e-12,
                max_iterations: 1,
                ..Default::default()
            },
            transforms: vec![EbRollingPanelTransform::LogAbove { floor: 0.0 }],
            quote_risk_method: EbRollingPanelRiskMethod::ExactSquareIft,
            quote_tolerance: 1e-8,
            inverse_backward_tolerance: 1e-8,
            max_rows: 1,
            max_total_work: 10_000,
        };
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let target = evaluate_eb_rolling_panel(&panel, &[1.0])
            .unwrap()
            .native_quotes[0];
        rows[0].quote = DeliveryFitQuote::CashPerPosition {
            target,
            weight: 1.0,
            scale: 1.0,
        };
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let mut initial_work = [0, 0];
        let initial = panel_evaluation(&panel, &[-2.0], &mut initial_work).unwrap();
        let mut rejected_work = [0, 0];
        let rejected = panel_evaluation(&panel, &[2.0], &mut rejected_work).unwrap();
        assert!(rejected.objective > initial.objective);
        assert_eq!(initial_work, rejected_work);
        assert!(initial_work[0] > 0 && initial_work[1] > 0);

        // The first Newton trial overshoots; damping must spend more than one trial.
        let fit = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap().fit;
        assert_eq!(fit.iterations, 1);
        assert!(fit.primal_rollbacks > 2 * initial_work[0]);
        assert!(fit.transport_steps > 2 * initial_work[1]);
        let total = fit.primal_rollbacks + fit.transport_steps;
        config.max_total_work = total;
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let capped = calibrate_eb_rolling_pledge_panel_joint(&panel).unwrap().fit;
        assert_eq!(capped.primal_rollbacks, fit.primal_rollbacks);
        assert_eq!(capped.transport_steps, fit.transport_steps);
        config.max_total_work = 2 * initial_work.iter().sum::<usize>();
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        assert!(matches!(
            calibrate_eb_rolling_pledge_panel_joint(&panel),
            Err(CcbError::ResourceLimit(message)) if message == "rolling panel work budget"
        ));

        let reference = EbRollingPanelOasReference {
            market: &market,
            model: &model,
            delivery: &delivery,
            collateral: &collateral,
            clauses: &clauses,
            future_sessions: &[],
            spreads,
            bracket: (-0.01, 0.01),
        };
        rows[0].oas_reference = Some(&reference);
        rows[0].quote = DeliveryFitQuote::Bond {
            quote: CalibrationQuote {
                target: 0.0,
                bid: None,
                ask: None,
                weight: 1.0,
                convention: QuoteConvention::Oas,
                stale: false,
                limit_hit: false,
            },
            scale: 1.0,
        };
        // Each failed bracket spends the row solve and both reference endpoints.
        config.max_total_work = 6 * initial_work.iter().sum::<usize>();
        let panel = prepare_eb_rolling_panel(&rows, &config).unwrap();
        let mut work = [0, 0];
        for attempts in 1..=2 {
            assert!(matches!(
                evaluate_eb_rolling_panel_with_work(&panel, &[0.1], &mut work),
                Err(CcbError::InvalidInput(message))
                    if message == "rolling OAS quote outside reference bracket"
            ));
            assert_eq!(work, initial_work.map(|n| 3 * attempts * n));
        }
        let spent = work;
        assert!(matches!(
            evaluate_eb_rolling_panel_with_work(&panel, &[0.1], &mut work),
            Err(CcbError::ResourceLimit(message)) if message == "rolling panel work budget"
        ));
        assert_eq!(work, spent);
    }
}
