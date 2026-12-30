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

#[derive(PartialEq)]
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

struct PanelTrial<'a> {
    contract: ResolvedConvertibleBond,
    market: ConvertibleMarketSnapshot,
    model: EbTwoNameJumpModel,
    delivery: EbTwoNameDeliveryPolicy,
    collateral: EbRollingCollateralTerms<'a>,
    spreads: DeliverySpreads,
}

type PrimitiveLoading = (usize, EbRollingPledgeRiskParameter, f64);

type PanelRowEvaluation = (f64, f64, Vec<f64>, Vec<f64>, DeliveryDerivativeStatus);

// A physical column can move several primitives whose price or cash effects cancel.
pub(super) fn column_tangents(columns: Vec<Vec<(f64, f64)>>) -> (Vec<f64>, Vec<f64>) {
    columns
        .into_iter()
        .map(|terms| match terms.as_slice() {
            [] => (0.0, 0.0),
            [term] => *term,
            terms => (
                ordered_sum(terms.iter().map(|t| t.0)),
                ordered_sum(terms.iter().map(|t| t.1)),
            ),
        })
        .unzip()
}

fn canonical_loadings(
    loadings: &[EbRollingPanelLoading],
    n: usize,
) -> Result<Vec<PrimitiveLoading>, CcbError> {
    let terms = loadings.iter().flat_map(|l| {
        panel_directions(l.parameter)
            .into_iter()
            .map(move |(p, d)| (l.column, p, l.coefficient * d))
    });
    bond_halt_queue_panel::grouped_loadings(terms, n).map_err(|e| invalid(e.to_string()))
}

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

pub(super) fn shift_market(
    market: &mut ConvertibleMarketSnapshot,
    model: &mut EbTwoNameJumpModel,
    delivery: Option<&mut EbTwoNameDeliveryPolicy>,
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
        P::PendingCashRecovery => match &mut delivery
            .ok_or_else(|| invalid("pending recovery requires delivery terms"))?
            .issuer_default
        {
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

fn apply_coordinates<'a>(
    row: &EbRollingPanelRow<'a>,
    coordinates: &[f64],
    loadings: &[PrimitiveLoading],
) -> Result<PanelTrial<'a>, CcbError> {
    use EbRollingPledgeRiskParameter as P;
    let mut contract = row.contract.clone();
    let mut market = row.market.clone();
    let mut model = row.model.clone();
    let mut delivery = *row.delivery;
    let mut collateral = EbRollingCollateralTerms { ..*row.collateral };
    let mut spreads = row.spreads;
    for group in loadings.chunk_by(|a, b| a.1 == b.1) {
        let shift =
            bond_halt_queue_panel::stable_sum(group.iter().map(|&(j, _, a)| a * coordinates[j]))
                .map_err(|_| CcbError::NonFiniteResult)?;
        match group[0].1 {
            P::Pledge(p) => match p {
                EbPledgeRiskParameter::LiquidationHaircut => {
                    collateral.liquidation_haircut += shift
                }
                EbPledgeRiskParameter::PendingSegregatedFraction => {
                    collateral.pending_segregated_fraction += shift
                }
                EbPledgeRiskParameter::PendingUnsecuredRecovery => {
                    collateral.pending_unsecured_recovery += shift
                }
                EbPledgeRiskParameter::PendingFixedCashRecovery => {
                    collateral.pending_fixed_cash_recovery += shift
                }
                EbPledgeRiskParameter::LiveCoverage => {
                    return Err(invalid("live coverage is not an actual-share coordinate"));
                }
            },
            P::MaintenanceThreshold => collateral.maintenance_rule.threshold += shift,
            P::RestoreCoverage => collateral.restore_coverage += shift,
            P::OwnerThresholdMultiplier(i) => {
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
            P::Market(EbTwoNameRiskParameter::LiquidityOas) => spreads.liquidity_oas += shift,
            P::Market(EbTwoNameRiskParameter::PendingBorrow) => {
                spreads.pending_borrow_shift += shift
            }
            P::Market(p) => shift_market(&mut market, &mut model, Some(&mut delivery), p, shift)?,
        }
    }
    Ok(PanelTrial {
        contract,
        market,
        model,
        delivery,
        collateral,
        spreads,
    })
}

fn evaluate_row(
    row: &EbRollingPanelRow<'_>,
    coordinates: &[f64],
    ncoords: usize,
) -> Result<PanelRowEvaluation, CcbError> {
    let loadings = canonical_loadings(row.loadings, ncoords)?;
    let PanelTrial {
        contract,
        market,
        model,
        delivery,
        collateral,
        spreads,
    } = apply_coordinates(row, coordinates, &loadings)?;
    let risk: Vec<_> = loadings
        .chunk_by(|a, b| a.1 == b.1)
        .map(|g| g[0].1)
        .collect();
    let mut columns = vec![Vec::new(); ncoords];
    let (value, cash, status) = match row.instrument {
        EbRollingPanelInstrument::Bond(claim) => {
            let report = price_eb_rolling_window_pledge_delivery_with_tangents(
                &contract,
                &market,
                &model,
                claim,
                &delivery,
                &collateral,
                row.future_sessions,
                row.clauses,
                spreads,
                row.numerics,
                &EbRollingPledgeTangentRequest { parameters: &risk },
            )?;
            for &(column, parameter, coefficient) in &loadings {
                let s = report
                    .sensitivities
                    .iter()
                    .find(|s| s.parameter == parameter)
                    .ok_or_else(|| invalid("missing rolling panel tangent"))?;
                columns[column].push((
                    coefficient * s.price.unwrap_or_default(),
                    coefficient * s.cash_component.unwrap_or_default(),
                ));
            }
            let status = report.sensitivities.iter().fold(
                DeliveryDerivativeStatus::SmoothBranch,
                |status, sensitivity| merge_delivery_status(status, sensitivity.status),
            );
            (report.dirty_value, report.cash_component, status)
        }
        EbRollingPanelInstrument::Anchor(anchor) => {
            let arisk = risk
                .iter()
                .map(|p| match p {
                    EbRollingPledgeRiskParameter::Market(p) => Ok(*p),
                    _ => Err(invalid("unsupported anchor loading")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let report = price_eb_two_name_anchor_with_work(
                &market,
                &model,
                anchor,
                &rolling_config(row.numerics, &market, anchor),
                &EbTwoNameTangentRequest { parameters: &arisk },
            )?;
            for &(column, parameter, coefficient) in &loadings {
                let s = report
                    .sensitivities
                    .iter()
                    .find(|s| EbRollingPledgeRiskParameter::Market(s.parameter) == parameter)
                    .ok_or_else(|| invalid("missing rolling anchor tangent"))?;
                columns[column].push((
                    coefficient * s.price.unwrap_or_default(),
                    coefficient * s.cash_component.unwrap_or_default(),
                ));
            }
            let status = report.sensitivities.iter().fold(
                DeliveryDerivativeStatus::SmoothBranch,
                |status, sensitivity| merge_delivery_status(status, sensitivity.status),
            );
            (report.dirty_value, report.cash_component, status)
        }
    };
    let (prices, cash_jac) = column_tangents(columns);
    Ok((value, cash, prices, cash_jac, status))
}

fn oas_value_and_slope(
    row: &EbRollingPanelRow<'_>,
    dirty: f64,
) -> Result<(f64, f64, DeliveryDerivativeStatus), CcbError> {
    let reference = row
        .oas_reference
        .ok_or_else(|| invalid("rolling OAS requires an immutable reference"))?;
    let EbRollingPanelInstrument::Bond(claim) = row.instrument else {
        return Err(invalid("rolling OAS is only defined for bond rows"));
    };
    let price = |shift: f64, parameters: &[EbRollingPledgeRiskParameter]| {
        let mut spreads = reference.spreads;
        spreads.liquidity_oas += shift;
        price_eb_rolling_window_pledge_delivery_with_tangents(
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
            &EbRollingPledgeTangentRequest { parameters },
        )
    };
    let (lo, hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(invalid("invalid rolling OAS bracket"));
    }
    let oas = ql_math::try_brent_solve(
        |z| Ok(price(z, &[])?.dirty_value - dirty),
        lo,
        hi,
        1e-12,
        128,
        |e| match e {
            ql_math::MathError::NotBracketed => {
                invalid("rolling OAS quote outside reference bracket")
            }
            _ => invalid("rolling OAS inversion"),
        },
    )?;
    let report = price(
        oas,
        &[EbRollingPledgeRiskParameter::Market(
            EbTwoNameRiskParameter::LiquidityOas,
        )],
    )?;
    let sensitivity = report
        .sensitivities
        .first()
        .ok_or_else(|| invalid("rolling OAS reference tangent unavailable"))?;
    let slope = sensitivity
        .price
        .filter(|v| v.is_finite() && v.abs() >= 1e-14)
        .ok_or_else(|| invalid("singular rolling OAS reference"))?;
    Ok((oas, slope, sensitivity.status))
}

// Every marked intensity is affine. Its minimum over a box is the
// sum of the base and each combined coefficient's lower contribution.
pub(super) fn validate_hazard_box(
    model: &EbTwoNameJumpModel,
    bounds: &[(f64, f64)],
    loadings: impl IntoIterator<Item = (usize, EbTwoNameRiskParameter, f64)>,
) -> Result<(), CcbError> {
    use EbTwoNameRiskParameter as P;
    let c = &model.intensities;
    let n = c.end_times.len();
    if n == 0
        || c.issuer_only.len() != n
        || c.underlying_only.len() != n
        || c.common.len() != n
        || c.end_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || c.end_times.windows(2).any(|w| w[0] >= w[1])
        || c.issuer_only
            .iter()
            .chain(&c.underlying_only)
            .chain(&c.common)
            .any(|h| !h.is_finite() || *h < 0.0)
    {
        return Err(invalid("invalid marked intensity curve"));
    }
    let terms = bond_halt_queue_panel::grouped_loadings(loadings, bounds.len())
        .map_err(|e| invalid(e.to_string()))?;
    for group in terms.chunk_by(|a, b| a.1 == b.1) {
        let base = match group[0].1 {
            P::IssuerIntensityPillar(i) => c.issuer_only.get(i),
            P::UnderlyingIntensityPillar(i) => c.underlying_only.get(i),
            P::CommonIntensityPillar(i) => c.common.get(i),
            _ => continue,
        }
        .ok_or_else(|| invalid("anchor hazard pillar out of range"))?;
        let minimum = ordered_sum(std::iter::once(*base).chain(group.iter().map(|&(j, _, a)| {
            let (lo, hi) = bounds[j];
            (a * lo).min(a * hi)
        })));
        if !minimum.is_finite() || minimum < 0.0 {
            return Err(invalid("fixed-marginal hazard box is infeasible"));
        }
    }
    Ok(())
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
    let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
    validate_delivery_fit_config(&quotes, &config.solver.shared())?;
    let physical_bounds: Vec<_> = config
        .solver
        .bounds
        .iter()
        .enumerate()
        .map(|(j, (lo, hi))| {
            let chart = config
                .transforms
                .get(j)
                .copied()
                .unwrap_or(EbRollingPanelTransform::Identity);
            Ok((
                transformed_coordinate(chart, *lo)?.0,
                transformed_coordinate(chart, *hi)?.0,
            ))
        })
        .collect::<Result<_, CcbError>>()?;
    for (row_index, row) in rows.iter().enumerate() {
        let loadings = canonical_loadings(row.loadings, physical_bounds.len())?;
        if matches!(row.instrument, EbRollingPanelInstrument::Anchor(_))
            && matches!(row.quote, DeliveryFitQuote::Bond { .. })
        {
            return Err(invalid("anchor requires cash quote"));
        }
        if row.row_id.is_empty()
            || rows[..row_index]
                .iter()
                .any(|candidate| candidate.row_id == row.row_id)
        {
            return Err(invalid("rolling panel row ids must be unique and nonempty"));
        }
        for &(_, parameter, _) in &loadings {
            if matches!(row.instrument, EbRollingPanelInstrument::Anchor(_))
                && !matches!(parameter, EbRollingPledgeRiskParameter::Market(_))
            {
                return Err(invalid("unsupported anchor loading"));
            }
            if matches!(
                parameter,
                EbRollingPledgeRiskParameter::Market(EbTwoNameRiskParameter::Carry)
            ) && row.market.borrow_curve.is_none()
            {
                return Err(invalid("carry loading requires a borrow curve"));
            }
        }
        let market_loadings = loadings.iter().filter_map(|&(j, p, a)| match p {
            EbRollingPledgeRiskParameter::Market(p) => Some((j, p, a)),
            _ => None,
        });
        validate_hazard_box(row.model, &physical_bounds, market_loadings)?;
    }
    Ok(PreparedEbRollingPanel { rows, config })
}

pub fn evaluate_eb_rolling_panel(
    prepared: &PreparedEbRollingPanel<'_>,
    physical_coordinates: &[f64],
) -> Result<EbRollingPanelEvaluation, CcbError> {
    evaluate_eb_rolling_panel_with_work(prepared, physical_coordinates, &mut [0, 0])
}

pub(crate) fn evaluate_eb_rolling_panel_with_work(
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
        let (dirty, cash, derivatives, cash_derivatives, mut status) =
            evaluate_row(row, physical_coordinates, n)?;
        let mut quote_derivatives = derivatives;
        let native = match row.quote {
            DeliveryFitQuote::CashPerPosition { .. } => dirty,
            DeliveryFitQuote::Bond { quote, .. } => match quote.convention {
                QuoteConvention::DirtyPrice | QuoteConvention::CleanPrice => {
                    let factor = 100.0 / row.contract.spec.spec.face_per_unit;
                    for derivative in &mut quote_derivatives {
                        *derivative *= factor;
                    }
                    model_quote_value(row.contract, dirty, quote.convention)
                }
                QuoteConvention::Oas => {
                    let (value, slope, reference_status) = oas_value_and_slope(row, dirty)?;
                    status = merge_delivery_status(status, reference_status);
                    for derivative in &mut quote_derivatives {
                        *derivative /= slope;
                    }
                    value
                }
                QuoteConvention::Yield => {
                    return Err(invalid("yield quotes are unsupported for rolling panel"));
                }
            },
        };
        if [native, dirty, cash]
            .iter()
            .chain(quote_derivatives.iter())
            .chain(cash_derivatives.iter())
            .any(|v| !v.is_finite())
        {
            return Err(CcbError::NonFiniteResult);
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

pub(crate) fn panel_evaluation_objective(
    prepared: &PreparedEbRollingPanel<'_>,
    z: &[f64],
    work: &mut [usize; 2],
) -> Result<f64, CcbError> {
    Ok(panel_evaluation(prepared, &prepared.config.solver.shared(), z, work)?.objective)
}

fn panel_evaluation(
    prepared: &PreparedEbRollingPanel<'_>,
    cfg: &CbDeliveryCalibrationConfig,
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
    Ok(DeliveryEvaluation {
        quotes: e.native_quotes,
        cash: e.cash_components,
        jac: e.quote_jacobian,
        cash_jac: e.cash_jacobian,
        status: e.branch_status,
        ..Default::default()
    }
    .finish(prepared.rows.iter().map(|r| r.quote), cfg, &x))
}

// These two reports describe the native physical Jacobian. Solver chart
// derivatives and coordinate scales affect the fit and quote risk separately.
pub(super) fn physical_spectrum(
    jacobian: &[Vec<f64>],
    bounds: &[(f64, f64)],
    quotes: impl Iterator<Item = (f64, f64, f64)>,
    tolerance: f64,
) -> Result<(Vec<f64>, usize, f64), CcbError> {
    let free: Vec<_> = bounds
        .iter()
        .enumerate()
        .filter_map(|(j, (lo, hi))| (lo < hi).then_some(j))
        .collect();
    if free.is_empty() {
        return Ok((Vec::new(), 0, 1.0));
    }
    let weighted: Vec<Vec<_>> = jacobian
        .iter()
        .zip(quotes)
        .map(|(row, (_, weight, scale))| {
            free.iter()
                .map(|&j| bond_halt_queue_panel::panel_jacobian(weight.sqrt(), row[j], 1.0, scale))
                .collect()
        })
        .collect();
    let svd = DataSvd::checked(&weighted)?;
    let rank = svd.rank(tolerance);
    let condition = svd.condition(tolerance);
    Ok((svd.singular, rank, condition))
}

fn spectrum(
    prepared: &PreparedEbRollingPanel<'_>,
    jacobian: &[Vec<f64>],
) -> Result<(Vec<f64>, usize, f64), CcbError> {
    physical_spectrum(
        jacobian,
        &prepared.config.solver.bounds,
        prepared.rows.iter().map(|r| r.quote.data()),
        prepared.config.solver.rank_tolerance,
    )
}

pub fn calibrate_eb_rolling_pledge_panel_joint(
    prepared: &PreparedEbRollingPanel<'_>,
) -> Result<EbRollingPanelFitReport, CcbError> {
    let cfg = prepared.config.solver.shared();
    let quotes: Vec<_> = prepared.rows.iter().map(|r| r.quote).collect();
    validate_delivery_fit_config(&quotes, &cfg)?;
    let mut cumulative_work = [0, 0];
    let mut fit = bounded_delivery_fit_charted(
        &quotes,
        &cfg,
        |x, refine, work| {
            let before = cumulative_work;
            if refine {
                if prepared
                    .rows
                    .iter()
                    .any(|row| matches!(row.instrument, EbRollingPanelInstrument::Bond(_)))
                {
                    return Err(CcbError::UnsupportedClause(
                        "rolling bond refinement requires separately prepared refined geometry"
                            .into(),
                    ));
                }
                // Analytic survival/credit anchors have no mesh error. Equity
                // anchors require an explicitly finer backend, not a repeated fit.
                if prepared.rows.iter().any(|row| {
                    matches!(
                        row.instrument,
                        EbRollingPanelInstrument::Anchor(
                            EbTwoNameAnchor::EquityCall { .. }
                                | EbTwoNameAnchor::EquityForward { .. }
                        )
                    )
                }) {
                    return Err(CcbError::UnsupportedClause(
                        "equity anchor refinement requires refined numerics".into(),
                    ));
                }
            }
            let result = panel_evaluation(prepared, &cfg, x, &mut cumulative_work);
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
        },
        |z| transform_coordinates(prepared.config, z),
    )?;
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
    (
        fit.data_singular_values,
        fit.effective_rank,
        fit.condition_number,
    ) = spectrum(prepared, &fit.quote_jacobian)?;
    fit.identifiable = fit.effective_rank == fit.data_singular_values.len();
    let risk = quote_risk(prepared, &fit, default_risk_config(prepared))?;
    Ok(EbRollingPanelFitReport {
        fit,
        quote_risk: risk,
    })
}

pub fn checked_eb_rolling_panel_quote_risk(
    prepared: &PreparedEbRollingPanel<'_>,
    fit: &CbDeliveryCalibrationReport,
) -> Result<EbRollingPanelQuoteRisk, CcbError> {
    checked_eb_rolling_panel_quote_risk_with_config(prepared, fit, default_risk_config(prepared))
}

fn default_risk_config(prepared: &PreparedEbRollingPanel<'_>) -> CheckedEbRollingPanelRiskConfig {
    CheckedEbRollingPanelRiskConfig {
        inverse_backward_tolerance: prepared.config.inverse_backward_tolerance,
        ..Default::default()
    }
}

pub fn checked_eb_rolling_panel_quote_risk_with_config(
    prepared: &PreparedEbRollingPanel<'_>,
    fit: &CbDeliveryCalibrationReport,
    config: CheckedEbRollingPanelRiskConfig,
) -> Result<EbRollingPanelQuoteRisk, CcbError> {
    validate_fit(prepared, fit, true)?;
    quote_risk(prepared, fit, config)
}

fn validate_fit(
    prepared: &PreparedEbRollingPanel<'_>,
    fit: &CbDeliveryCalibrationReport,
    allow_standalone: bool,
) -> Result<(), CcbError> {
    let n = prepared.config.solver.bounds.len();
    let m = prepared.rows.len();
    if fit.fitted_shifts.len() != n
        || fit.active_bounds.len() != n
        || fit.quote_jacobian.len() != m
        || fit.quote_jacobian.iter().any(|r| r.len() != n)
        || fit.model_quotes.len() != m
        || fit.standardized_residuals.len() != m
        || fit.branch_status.len() != m
        || fit.cash_components.len() != m
        || fit.cash_jacobian.len() != m
        || fit.cash_jacobian.iter().any(|r| r.len() != n)
        || fit
            .cash_jacobian
            .iter()
            .flatten()
            .chain(fit.quote_jacobian.iter().flatten())
            .chain(&fit.data_singular_values)
            .chain(&fit.fitted_shifts)
            .chain(&fit.model_quotes)
            .chain(&fit.standardized_residuals)
            .chain(&fit.cash_components)
            .any(|v| !v.is_finite())
        || !fit.weighted_objective.is_finite()
        || !fit.projected_gradient_inf_norm.is_finite()
        || fit.projected_gradient_inf_norm < 0.0
        || fit.converged != (fit.termination == JumpCalibrationTermination::ProjectedGradient)
        || prepared.rows.iter().enumerate().any(|(i, row)| {
            let (target, _, scale) = row.quote.data();
            joint_and_svd::standardized_difference(fit.model_quotes[i], target, scale)
                != fit.standardized_residuals[i]
        })
    {
        return Err(invalid("malformed rolling panel fit"));
    }
    // A standalone local matrix can declare rank without a measured spectrum.
    // The solver always reports its singular values for a positive data rank.
    let standalone = allow_standalone
        && fit.effective_rank > 0
        && fit.data_singular_values.is_empty()
        && fit.primal_rollbacks == 0
        && fit.transport_steps == 0
        && fit.validation_rollbacks == 0
        && fit.iterations == 0;
    if !standalone {
        let cfg = &prepared.config.solver;
        let (values, rank, condition) = spectrum(prepared, &fit.quote_jacobian)?;
        let mut losses = Vec::new();
        for (row, &r) in prepared.rows.iter().zip(&fit.standardized_residuals) {
            let weight = row.quote.data().1;
            if weight > 0.0 {
                losses.push(joint_and_svd::weighted_huber_loss(
                    r,
                    cfg.huber_delta.unwrap_or(f64::INFINITY),
                    weight,
                    1.0,
                ));
            }
        }
        for (j, &x) in fit.fitted_shifts.iter().enumerate() {
            let chart = prepared
                .config
                .transforms
                .get(j)
                .copied()
                .unwrap_or(EbRollingPanelTransform::Identity);
            let (lo, hi) = cfg.bounds[j];
            let (lower, upper) = (
                transformed_coordinate(chart, lo)?.0,
                transformed_coordinate(chart, hi)?.0,
            );
            if x < lower
                || x > upper
                || fit.active_bounds[j] != (lo < hi && (x == lower || x == upper))
            {
                return Err(invalid("rolling fit bound mask"));
            }
            if cfg.prior_precision[j] > 0.0 {
                losses.push(prior_loss(
                    x,
                    cfg.prior_center[j],
                    cfg.prior_precision[j],
                    cfg.scales[j],
                ));
            }
        }
        if fit.data_singular_values != values
            || fit.effective_rank != rank
            || fit.condition_number != condition
            || fit.identifiable != (rank == values.len())
            || fit.prior_used != cfg.prior_precision.iter().any(|&v| v > 0.0)
            || fit.weighted_objective != ordered_sum(losses.into_iter())
            || fit.converged != (fit.projected_gradient_inf_norm <= cfg.gradient_tolerance)
            || fit.iterations > cfg.max_iterations
        {
            return Err(invalid("rolling fit diagnostics disagree with panel"));
        }
        let e = evaluate_eb_rolling_panel(prepared, &fit.fitted_shifts)?;
        // The shared solver multiplies by dx/dz, then divides the final Jacobians back.
        let changed = |a: &[Vec<f64>], b: &[Vec<f64>]| {
            a.iter()
                .flatten()
                .zip(b.iter().flatten())
                .any(|(x, y)| (x - y).abs() > 4.0 * f64::EPSILON * x.abs().max(y.abs()))
        };
        if e.native_quotes != fit.model_quotes
            || e.cash_components != fit.cash_components
            || e.branch_status != fit.branch_status
            || changed(&e.quote_jacobian, &fit.quote_jacobian)
            || changed(&e.cash_jacobian, &fit.cash_jacobian)
        {
            return Err(invalid("rolling fit disagrees with panel evaluation"));
        }
    }
    Ok(())
}

fn quote_risk(
    prepared: &PreparedEbRollingPanel<'_>,
    fit: &CbDeliveryCalibrationReport,
    config: CheckedEbRollingPanelRiskConfig,
) -> Result<EbRollingPanelQuoteRisk, CcbError> {
    let n = prepared.config.solver.bounds.len();
    let coordinates = (0..n)
        .map(|j| {
            let transform = prepared
                .config
                .transforms
                .get(j)
                .copied()
                .unwrap_or(EbRollingPanelTransform::Identity);
            let (lo, hi) = prepared.config.solver.bounds[j];
            Ok(BondHaltQueueCoordinate {
                id: j.to_string(),
                initial_x: fit.fitted_shifts[j],
                physical_bounds: (
                    transformed_coordinate(transform, lo)?.0,
                    transformed_coordinate(transform, hi)?.0,
                ),
                scale_x: prepared.config.solver.scales[j],
                prior_center_x: prepared.config.solver.prior_center[j],
                prior_precision: prepared.config.solver.prior_precision[j],
                chart: VwapPanelChart::Identity,
            })
        })
        .collect::<Result<_, CcbError>>()?;
    let method = match prepared.config.quote_risk_method {
        EbRollingPanelRiskMethod::ExactSquareIft => BondHaltQueueRiskMethod::ExactSquareIft,
        EbRollingPanelRiskMethod::ScaledWeightedPseudoinverse => {
            BondHaltQueueRiskMethod::WeightedProjection
        }
        EbRollingPanelRiskMethod::FrozenWeightGaussNewton { ridge } => {
            BondHaltQueueRiskMethod::FrozenHuberGaussNewton { ridge }
        }
    };
    let (risk, effective_rank) = bond_halt_queue_panel::legacy_risk(
        bond_halt_queue_panel::LegacyRiskInput {
            coordinates,
            quotes: prepared.rows.iter().map(|r| r.quote.data()).collect(),
            values: &fit.model_quotes,
            residuals: &fit.standardized_residuals,
            jacobian: &fit.quote_jacobian,
            active: &fit.active_bounds,
            unavailable: fit
                .branch_status
                .iter()
                .map(|s| vec![*s != DeliveryDerivativeStatus::SmoothBranch; n])
                .collect(),
            converged: fit.converged,
            native_tolerance: prepared.config.quote_tolerance,
            gradient_tolerance: prepared.config.solver.gradient_tolerance,
            huber_delta: prepared.config.solver.huber_delta,
        },
        &BondHaltQueueRiskConfig {
            method,
            standardized_quote_tolerance: f64::MAX,
            singular_absolute_tolerance: config.singular_absolute_tolerance,
            singular_relative_tolerance: config.singular_relative_tolerance,
            max_condition: config.max_condition,
            backward_tolerance: config.inverse_backward_tolerance,
        },
    )
    .map_err(|e| invalid(e.to_string()))?;
    let status = legacy_risk_status(&risk.availability);
    Ok(EbRollingPanelQuoteRisk {
        method: prepared.config.quote_risk_method,
        status,
        by_quote: risk.by_quote,
        effective_rank,
        singular_values: risk.singular_values,
        relative_backward_residual: risk.scaled_backward_residual.unwrap_or(0.0),
    })
}

pub(super) fn legacy_risk_status(
    status: &BondHaltQueueRiskAvailability,
) -> EbRollingPanelRiskStatus {
    use BondHaltQueueRiskAvailability as A;
    match status {
        A::Available | A::NoFreeCoordinates => EbRollingPanelRiskStatus::Available,
        A::Nonconverged => EbRollingPanelRiskStatus::Nonconverged,
        A::Nonexact => EbRollingPanelRiskStatus::NonexactResidual,
        A::ActiveSetBoundary => EbRollingPanelRiskStatus::ActiveSetTransition,
        A::Nonsmooth => EbRollingPanelRiskStatus::Nonsmooth,
        A::RankDeficient | A::IllConditioned => EbRollingPanelRiskStatus::RankDeficient,
        A::ExcessiveBackwardError => EbRollingPanelRiskStatus::BackwardResidualFailed,
    }
}

pub(super) fn basis_wedges(
    values: &[f64; 7],
) -> Result<([EbRollingPanelTwofold; 6], EbRollingPanelTwofold, f64), CcbError> {
    let diff = |a, b| {
        let d =
            bond_halt_queue_panel::checked_two_diff(a, b).map_err(|_| CcbError::NonFiniteResult)?;
        Ok::<_, CcbError>(EbRollingPanelTwofold { hi: d.hi, lo: d.lo })
    };
    let mut wedges = [EbRollingPanelTwofold::default(); 6];
    for (w, pair) in wedges.iter_mut().zip(values.windows(2)) {
        *w = diff(pair[1], pair[0])?;
    }
    let excess = diff(values[6], values[0])?;
    let residual = bond_halt_queue_panel::expansion_sum(
        wedges
            .iter()
            .flat_map(|w| [w.hi, w.lo])
            .chain([-excess.hi, -excess.lo]),
    )
    .map_err(|_| CcbError::NonFiniteResult)?;
    let residual = residual.hi + residual.lo;
    if !residual.is_finite() || residual.abs() >= 1e-13 {
        return Err(invalid("panel basis telescoping precision"));
    }
    Ok((wedges, excess, residual))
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
        let c = &mut model.intensities;
        for ((issuer, underlying), common) in c
            .issuer_only
            .iter_mut()
            .zip(&mut c.underlying_only)
            .zip(&mut c.common)
        {
            *issuer += *common;
            *underlying += *common;
            *common = 0.0;
        }
        model.issuer_only_stock_loss = 0.0;
    }
    let mut delivery = *row.delivery;
    let mut spreads = row.spreads;
    let mut collateral = EbRollingCollateralTerms { ..*row.collateral };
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

// Exclude valuation-day cash only from a live bond. A frozen election
// no longer owns bond coupons. All stages compare to the same future strip.
pub(super) struct DebtReference {
    pub opening: f64,
    pub future: Vec<(f64, f64)>,
}

pub(super) fn debt_reference(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> Result<DebtReference, CcbError> {
    let mut future = Vec::new();
    let mut opening = Vec::new();
    let discounts = market.discount_view(crate::market::CurveExtrapolation::FlatForward);
    for event in &contract.event_book.events {
        if event.date < contract.valuation_date
            || !matches!(
                event.kind,
                crate::events::EventKind::Coupon | crate::events::EventKind::Redemption
            )
        {
            continue;
        }
        if !event.cash_amount.is_finite() || event.cash_amount < 0.0 {
            return Err(invalid("invalid debt OAS cashflow"));
        }
        if event.date == contract.valuation_date {
            opening.push(event.cash_amount);
        } else if event.cash_amount > 0.0 {
            let t = (event.date - contract.valuation_date) as f64 / 365.0;
            future.push((t, event.cash_amount * discounts.discount_factor(t)?));
        }
    }
    if future.is_empty() {
        return Err(invalid("debt OAS reference has no positive cashflow strip"));
    }
    Ok(DebtReference {
        opening: ordered_sum(opening.into_iter()),
        future,
    })
}

pub(super) fn debt_reference_oas<const N: usize>(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    stages: &[f64; N],
    live: bool,
    bracket: (f64, f64),
) -> Result<[f64; N], CcbError> {
    let strip = debt_reference(contract, market)?;
    let opening = if live { strip.opening } else { 0.0 };
    let targets = stages.map(|v| v - opening);
    let value = |z: f64| {
        let pv = strip
            .future
            .iter()
            .map(|(t, c)| c * (-z * t).exp())
            .sum::<f64>();
        pv.is_finite()
            .then_some(pv)
            .ok_or(CcbError::NonFiniteResult)
    };
    bond_halt_queue_panel::spread_roots(
        &targets,
        bracket,
        1e-13,
        value,
        || invalid("stage has no positive future cash value"),
        |e| match e {
            ql_math::MathError::NotBracketed => invalid("stage outside debt OAS bracket"),
            _ => invalid("debt-equivalent OAS inversion failed"),
        },
    )
    .map_err(|(_, e)| e)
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
    validate_fit(prepared, &fit.fit, false)?;
    if fit.quote_risk != quote_risk(prepared, &fit.fit, default_risk_config(prepared))? {
        return Err(invalid("stale rolling basis quote risk"));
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
        let EbRollingPanelInstrument::Bond(claim) = row.instrument else {
            continue;
        };
        let loadings = canonical_loadings(row.loadings, fit.fit.fitted_shifts.len())?;
        let trial = apply_coordinates(row, &fit.fit.fitted_shifts, &loadings)?;
        let calibrated_row = EbRollingPanelRow {
            contract: &trial.contract,
            market: &trial.market,
            model: &trial.model,
            delivery: &trial.delivery,
            collateral: &trial.collateral,
            spreads: trial.spreads,
            ..*row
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
        let debt_equivalent_oas = debt_reference_oas(
            &trial.contract,
            &trial.market,
            &stage_values,
            matches!(claim, EbRollingPledgeClaim::LiveConvertible),
            debt_oas_bracket,
        )?;
        let (dirty_wedges, dirty_excess, price_identity_residual) = basis_wedges(&stage_values)?;
        let (oas_wedges, _, spread_identity_residual) = basis_wedges(&debt_equivalent_oas)?;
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
