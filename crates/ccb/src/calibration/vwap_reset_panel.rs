//! Cross-sectional calibration for the rolling VWAP reset engine.
//!
//! The panel is intentionally a thin coordinator: all contractual evolution
//! remains in the pre-existing VWAP and two-name PIDE entry points.  This
//! module owns only chart geometry, row aggregation, robust fitting and the
//! quote-risk gates.

use super::*;
use crate::errors::CcbError;
use crate::market::ConvertibleMarketSnapshot;
use crate::pide::{
    CbRollingDeliveryRiskParameter, CbVwapRollingResetApproval, CbVwapRollingResetCandidate,
    CbVwapRollingResetFixing, CbVwapRollingResetProblem, CbVwapRollingResetReport,
    CbVwapRollingResetRiskParameter, CbVwapRollingResetTangentRequest, CcbJumpModel,
    EbTwoNameAnchor, EbTwoNameDeliveryReport, EbTwoNameJumpModel, EbTwoNamePideConfig,
    EbTwoNameRiskParameter, EbTwoNameTangentRequest, JumpRiskParameter, PreparedCbVwapRollingReset,
    is_nominal_ratio, price_cb_vwap_rolling_reset_with_tangents,
    price_eb_two_name_anchor_with_tangents, price_eb_two_name_anchor_with_work,
    validate_cb_vwap_rolling_reset_binding, with_pide_work,
};
use ql_math::brent_solve;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VwapPanelChart {
    Identity,
    LogAbove { floor: f64 },
    LogitBetween { lower: f64, upper: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VwapPanelParameter {
    Vwap(CbVwapRollingResetRiskParameter),
    FixedMarginalCommon { pillar: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct VwapPanelLoading {
    pub column: usize,
    pub parameter: VwapPanelParameter,
    pub coefficient: f64,
}

#[derive(Clone, Copy)]
pub enum VwapPanelInstrument<'a> {
    Reset {
        problem: &'a CbVwapRollingResetProblem<'a>,
        prepared: &'a PreparedCbVwapRollingReset,
    },
    Anchor {
        market: &'a ConvertibleMarketSnapshot,
        model: &'a EbTwoNameJumpModel,
        anchor: EbTwoNameAnchor,
        numerics: &'a EbTwoNamePideConfig,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum VwapPanelQuote {
    CashPerPosition {
        target: f64,
        weight: f64,
        scale: f64,
    },
    Bond {
        quote: CalibrationQuote,
        scale: f64,
    },
}

impl VwapPanelQuote {
    fn data(self) -> (f64, f64, f64) {
        match self {
            Self::CashPerPosition {
                target,
                weight,
                scale,
            } => (target, weight, scale),
            Self::Bond { quote, scale } => (quote.target, quote.weight, scale),
        }
    }
}

/// Immutable reference used by a Bond/OAS row.  Keeping the reference as a
/// borrowed problem prevents an inversion from accidentally using fitted
/// hazards or a tangent-filled endpoint value.
#[derive(Clone, Copy)]
pub struct VwapPanelOasReference<'a> {
    pub problem: &'a CbVwapRollingResetProblem<'a>,
    pub prepared: &'a PreparedCbVwapRollingReset,
    pub bracket: (f64, f64),
}

pub struct VwapPanelRow<'a> {
    pub row_id: &'a str,
    pub instrument: VwapPanelInstrument<'a>,
    pub quote: VwapPanelQuote,
    pub loadings: &'a [VwapPanelLoading],
    pub oas_reference: Option<VwapPanelOasReference<'a>>,
}

pub struct PreparedVwapResetPanel<'a> {
    pub rows: &'a [VwapPanelRow<'a>],
    pub config: &'a VwapPanelFitConfig,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VwapPanelRiskMethod {
    ExactSquareIft,
    ScaledWeightedPseudoinverse,
    FrozenWeightGaussNewton { ridge: f64 },
}

#[derive(Clone, Debug)]
pub struct VwapPanelSolverConfig {
    pub initial_z: Vec<f64>,
    pub physical_bounds: Vec<(f64, f64)>,
    pub scales_x: Vec<f64>,
    pub prior_center_x: Vec<f64>,
    pub prior_precision_x: Vec<f64>,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub rank_tolerance: f64,
    pub initial_damping: f64,
}

#[derive(Clone, Debug)]
pub struct VwapPanelFitConfig {
    pub charts: Vec<VwapPanelChart>,
    pub solver: VwapPanelSolverConfig,
    pub quote_risk_method: VwapPanelRiskMethod,
    pub quote_tolerance: f64,
    pub max_condition: f64,
    pub inverse_backward_tolerance: f64,
    pub max_rows: usize,
    pub max_total_work: usize,
}

pub struct VwapPanelEvaluation {
    pub native_quotes: Vec<f64>,
    pub dirty_cash_values: Vec<f64>,
    pub cash_components: Vec<f64>,
    pub quote_jacobian: Vec<Vec<f64>>,
    pub cash_jacobian: Vec<Vec<f64>>,
    pub residuals: Vec<f64>,
    pub branch_status: Vec<DeliveryDerivativeStatus>,
    pub unavailable_lanes: Vec<Vec<bool>>,
    pub objective: f64,
    pub work: [usize; 2],
}

#[derive(Clone)]
pub struct VwapPanelQuoteRisk {
    pub method: VwapPanelRiskMethod,
    pub status: EbRollingPanelRiskStatus,
    pub by_quote: Option<Vec<Vec<f64>>>,
    pub singular_values: Vec<f64>,
    pub effective_rank: usize,
    pub relative_backward_residual: f64,
}

#[derive(Clone)]
pub struct VwapPanelFitReport {
    pub fitted_x: Vec<f64>,
    pub model_quotes: Vec<f64>,
    pub residuals: Vec<f64>,
    pub quote_jacobian: Vec<Vec<f64>>,
    pub cash_jacobian: Vec<Vec<f64>>,
    pub singular_values: Vec<f64>,
    pub effective_rank: usize,
    pub condition_number: f64,
    pub active_bounds: Vec<bool>,
    pub branch_status: Vec<DeliveryDerivativeStatus>,
    pub unavailable_lanes: Vec<Vec<bool>>,
    pub objective: f64,
    pub converged: bool,
    pub iterations: usize,
    pub primal_rollbacks: usize,
    pub transport_steps: usize,
    pub quote_risk: VwapPanelQuoteRisk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VwapPanelBasisWedge {
    ImmediateExchangeOptionality,
    VwapResetConvexity,
    ShareholderApproval,
    IssuerCallCap,
    DeliveryLagFrozenSegregation,
    LiquidityOas,
}

pub struct VwapPanelBasisAttribution {
    pub row_index: usize,
    pub dirty_stage_values: [f64; 7],
    pub wedge_names: [VwapPanelBasisWedge; 6],
    pub dirty_wedges: [EbRollingPanelTwofold; 6],
    pub dirty_excess_over_floor: EbRollingPanelTwofold,
    pub debt_equivalent_oas: [f64; 7],
    pub oas_wedges: [EbRollingPanelTwofold; 6],
    pub price_identity_residual: f64,
    pub spread_identity_residual: f64,
}

pub struct VwapPanelBasisReport {
    pub calibration: VwapPanelFitReport,
    pub rows: Vec<VwapPanelBasisAttribution>,
}

fn invalid(message: impl Into<String>) -> CcbError {
    CcbError::InvalidInput(message.into())
}

fn validate_row_binding(row: &VwapPanelRow<'_>) -> Result<(), CcbError> {
    if let VwapPanelInstrument::Reset { problem, prepared } = row.instrument {
        validate_cb_vwap_rolling_reset_binding(problem, prepared)?;
    }
    if let Some(reference) = row.oas_reference {
        validate_cb_vwap_rolling_reset_binding(reference.problem, reference.prepared)?;
    }
    Ok(())
}

fn chart_coordinate(chart: VwapPanelChart, z: f64) -> Result<(f64, f64), CcbError> {
    if !z.is_finite() {
        return Err(invalid("nonfinite VWAP panel chart coordinate"));
    }
    let (x, dx) = match chart {
        VwapPanelChart::Identity => (z, 1.0),
        VwapPanelChart::LogAbove { floor } => {
            if !floor.is_finite() {
                return Err(invalid("nonfinite VWAP panel chart floor"));
            }
            let e = z.exp();
            (floor + e, e)
        }
        VwapPanelChart::LogitBetween { lower, upper } => {
            if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                return Err(invalid("invalid VWAP panel logit chart"));
            }
            let s = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            };
            let width = upper - lower;
            (lower + width * s, width * s * (1.0 - s))
        }
    };
    if !x.is_finite() || !dx.is_finite() || dx <= 0.0 {
        return Err(invalid("VWAP panel chart overflow"));
    }
    Ok((x, dx))
}

fn chart_at(config: &VwapPanelFitConfig, index: usize) -> VwapPanelChart {
    config
        .charts
        .get(index)
        .copied()
        .unwrap_or(VwapPanelChart::Identity)
}

fn parameter_directions(
    parameter: VwapPanelParameter,
) -> Vec<(CbVwapRollingResetRiskParameter, f64)> {
    match parameter {
        VwapPanelParameter::Vwap(p) => vec![(p, 1.0)],
        // The marked-intensity VWAP engine is driven through its rolling
        // delivery risk channel.  A common coordinate is the exact affine
        // direction (common, -issuer, -underlying) and is expanded by the
        // underlying PIDE adapter.
        VwapPanelParameter::FixedMarginalCommon { pillar } => vec![(
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::HazardPillar(pillar),
            )),
            1.0,
        )],
    }
}

fn anchor_parameter_directions(
    parameter: VwapPanelParameter,
) -> Vec<(EbTwoNameRiskParameter, f64)> {
    match parameter {
        VwapPanelParameter::FixedMarginalCommon { pillar } => vec![
            (EbTwoNameRiskParameter::CommonIntensityPillar(pillar), 1.0),
            (EbTwoNameRiskParameter::IssuerIntensityPillar(pillar), -1.0),
            (
                EbTwoNameRiskParameter::UnderlyingIntensityPillar(pillar),
                -1.0,
            ),
        ],
        VwapPanelParameter::Vwap(p) => match p {
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::FlatVolatility,
            )) => vec![(EbTwoNameRiskParameter::FlatVolatility, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::ParallelRate,
            )) => vec![(EbTwoNameRiskParameter::ParallelRate, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::ParallelBorrow,
            )) => vec![(EbTwoNameRiskParameter::Carry, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::JumpIntensity,
            )) => vec![(EbTwoNameRiskParameter::JumpIntensity, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::MertonMean,
            )) => vec![(EbTwoNameRiskParameter::MertonMean, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::MertonStdDev,
            )) => vec![(EbTwoNameRiskParameter::MertonStdDev, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::KouUpProbability,
            )) => vec![(EbTwoNameRiskParameter::KouUpProbability, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::KouUpDecay,
            )) => vec![(EbTwoNameRiskParameter::KouUpDecay, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::KouDownDecay,
            )) => vec![(EbTwoNameRiskParameter::KouDownDecay, 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::HazardPillar(k),
            )) => vec![(EbTwoNameRiskParameter::CommonIntensityPillar(k), 1.0)],
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot) => {
                vec![(EbTwoNameRiskParameter::Spot, 1.0)]
            }
            _ => Vec::new(),
        },
    }
}

fn canonical_loadings(loadings: &[VwapPanelLoading]) -> Result<Vec<VwapPanelLoading>, CcbError> {
    let mut groups: Vec<(usize, VwapPanelParameter, Vec<f64>)> = Vec::new();
    for l in loadings {
        if !l.coefficient.is_finite() {
            return Err(CcbError::NonFiniteResult);
        }
        if let Some(g) = groups
            .iter_mut()
            .find(|g| g.0 == l.column && g.1 == l.parameter)
        {
            g.2.push(l.coefficient);
        } else {
            groups.push((l.column, l.parameter, vec![l.coefficient]));
        }
    }
    groups.sort_by_key(|g| (format!("{:?}", g.1), g.0));
    groups
        .into_iter()
        .map(|(column, parameter, values)| {
            Ok(VwapPanelLoading {
                column,
                parameter,
                coefficient: bond_halt_queue_panel::stable_sum(values)
                    .map_err(|e| invalid(e.to_string()))?,
            })
        })
        .collect::<Result<Vec<_>, CcbError>>()
        .map(|v| v.into_iter().filter(|l| l.coefficient != 0.0).collect())
}
fn coordinate_for(config: &VwapPanelFitConfig, j: usize, z: f64) -> Result<(f64, f64), CcbError> {
    let (lo, hi) = config.solver.physical_bounds[j];
    if lo == hi {
        Ok((lo, 1.0))
    } else {
        chart_coordinate(chart_at(config, j), z)
    }
}
fn quote_data(row: &VwapPanelRow<'_>) -> (f64, f64, f64) {
    row.quote.data()
}

fn check_quote(row: &VwapPanelRow<'_>) -> Result<(), CcbError> {
    let (target, weight, scale) = quote_data(row);
    if !target.is_finite()
        || !weight.is_finite()
        || weight < 0.0
        || !scale.is_finite()
        || scale <= 0.0
    {
        return Err(invalid("invalid VWAP panel quote"));
    }
    if let VwapPanelQuote::Bond { quote, .. } = row.quote {
        validate_joint_quote(&quote, &CbCalibrationObjective::default())
            .map_err(|e| invalid(e.to_string()))?;
        if quote.convention == QuoteConvention::Yield {
            return Err(invalid("VWAP panel yield quotes are unsupported"));
        }
        if let (Some(bid), Some(ask)) = (quote.bid, quote.ask)
            && (bid > ask || target < bid || target > ask)
        {
            return Err(invalid("VWAP panel target is outside bid/ask"));
        }
        if quote.stale || quote.limit_hit {
            return Err(invalid("stale/limit-hit VWAP panel quote"));
        }
    }
    Ok(())
}

pub fn prepare_vwap_reset_panel<'a>(
    rows: &'a [VwapPanelRow<'a>],
    config: &'a VwapPanelFitConfig,
) -> Result<PreparedVwapResetPanel<'a>, CcbError> {
    prepare_vwap_reset_panel_with_work(rows, config, &mut [0, 0])
}

pub fn prepare_vwap_reset_panel_with_work<'a>(
    rows: &'a [VwapPanelRow<'a>],
    config: &'a VwapPanelFitConfig,
    work: &mut [u64; 2],
) -> Result<PreparedVwapResetPanel<'a>, CcbError> {
    with_pide_work(
        work,
        [u64::MAX; 2],
        config.max_total_work as u64,
        "VWAP panel admission work",
        || prepare_vwap_reset_panel_inner(rows, config),
    )
}
fn prepare_vwap_reset_panel_inner<'a>(
    rows: &'a [VwapPanelRow<'a>],
    config: &'a VwapPanelFitConfig,
) -> Result<PreparedVwapResetPanel<'a>, CcbError> {
    let n = config.solver.initial_z.len();
    if rows.is_empty()
        || config.max_rows == 0
        || rows.len() > config.max_rows
        || n > 32
        || config.solver.physical_bounds.len() != n
        || config.solver.scales_x.len() != n
        || config.solver.prior_center_x.len() != n
        || config.solver.prior_precision_x.len() != n
        || config.charts.len() > n
        || config.max_total_work == 0
        || !config.quote_tolerance.is_finite()
        || config.quote_tolerance <= 0.0
        || !config.max_condition.is_finite()
        || config.max_condition <= 0.0
        || !config.inverse_backward_tolerance.is_finite()
        || config.inverse_backward_tolerance <= 0.0
    {
        return Err(invalid("invalid VWAP panel dimensions/budget"));
    }
    if config.solver.max_iterations == 0
        || config.solver.max_iterations > 10_000
        || !config.solver.gradient_tolerance.is_finite()
        || config.solver.gradient_tolerance <= 0.0
        || !config.solver.step_tolerance.is_finite()
        || config.solver.step_tolerance <= 0.0
        || !config.solver.rank_tolerance.is_finite()
        || config.solver.rank_tolerance <= 0.0
        || config.solver.rank_tolerance >= 1.0
        || !config.solver.initial_damping.is_finite()
        || config.solver.initial_damping <= 0.0
        || config
            .solver
            .huber_delta
            .is_some_and(|d| !d.is_finite() || d <= 0.0)
    {
        return Err(invalid("invalid VWAP panel solver controls"));
    }
    for (j, &(lo, hi)) in config.solver.physical_bounds.iter().enumerate() {
        if !lo.is_finite()
            || !hi.is_finite()
            || lo > hi
            || !config.solver.initial_z[j].is_finite()
            || !config.solver.scales_x[j].is_finite()
            || config.solver.scales_x[j] <= 0.0
            || !config.solver.prior_center_x[j].is_finite()
            || !config.solver.prior_precision_x[j].is_finite()
            || config.solver.prior_precision_x[j] < 0.0
        {
            return Err(invalid("invalid VWAP panel bound/scale/prior"));
        }
        coordinate_for(config, j, config.solver.initial_z[j])?;
    }
    let mut ids = std::collections::BTreeSet::new();
    for row in rows {
        let loadings = canonical_loadings(row.loadings)?;
        let row = &VwapPanelRow {
            loadings: &loadings,
            ..*row
        };
        validate_row_binding(row)?;
        if row.row_id.is_empty() || !ids.insert(row.row_id.to_owned()) {
            return Err(invalid("VWAP panel row ids must be unique and nonempty"));
        }
        check_quote(row)?;
        if matches!(row.quote, VwapPanelQuote::Bond { quote, .. } if quote.convention == QuoteConvention::Oas)
            && row.oas_reference.is_none()
        {
            return Err(invalid(
                "VWAP panel OAS quote requires an immutable reference",
            ));
        }
        if matches!(row.quote, VwapPanelQuote::Bond { quote, .. } if quote.convention == QuoteConvention::Oas)
            && matches!(row.instrument, VwapPanelInstrument::Anchor { .. })
        {
            return Err(invalid("anchor Bond/OAS quotes are unsupported"));
        }
        if matches!(row.quote, VwapPanelQuote::Bond { .. })
            && matches!(row.instrument, VwapPanelInstrument::Anchor { .. })
        {
            return Err(invalid("anchor Bond quotes are unsupported"));
        }
        if let Some(reference) = row.oas_reference {
            let (lo, hi) = reference.bracket;
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(invalid("invalid VWAP panel OAS bracket"));
            }
            price_cb_vwap_rolling_reset_with_tangents(
                reference.problem,
                reference.prepared,
                &CbVwapRollingResetTangentRequest { parameters: &[] },
            )?;
        }
        for loading in row.loadings {
            if loading.column >= n || !loading.coefficient.is_finite() {
                return Err(invalid("VWAP panel loading outside coordinates"));
            }
            if matches!(row.instrument, VwapPanelInstrument::Anchor { .. })
                && anchor_parameter_directions(loading.parameter).is_empty()
            {
                return Err(invalid("unsupported anchor loading"));
            }
            if let VwapPanelParameter::FixedMarginalCommon { .. } = loading.parameter
                && matches!(row.instrument, VwapPanelInstrument::Reset { .. })
            {
                return Err(invalid(
                    "fixed-marginal VWAP coordinates require a marked anchor model",
                ));
            }
        }
        match row.instrument {
            VwapPanelInstrument::Reset { problem, prepared } => {
                price_cb_vwap_rolling_reset_with_tangents(
                    problem,
                    prepared,
                    &CbVwapRollingResetTangentRequest { parameters: &[] },
                )?;
                if row.loadings.iter().any(|loading| {
                    matches!(
                        loading.parameter,
                        VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
                            CbRollingDeliveryRiskParameter::Market(
                                JumpRiskParameter::ParallelBorrow,
                            )
                        ))
                    )
                }) && problem.market.borrow_curve.is_none()
                {
                    return Err(invalid("carry loading requires a borrow curve"));
                }
            }
            VwapPanelInstrument::Anchor {
                market,
                model,
                numerics,
                ..
            } => {
                if row.loadings.iter().any(|loading| {
                    matches!(
                        loading.parameter,
                        VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
                            CbRollingDeliveryRiskParameter::Market(
                                JumpRiskParameter::ParallelBorrow,
                            )
                        ))
                    )
                }) && market.borrow_curve.is_none()
                {
                    return Err(invalid("carry loading requires a borrow curve"));
                }
                // Fixed-marginal common coordinates are affine in each marked
                // intensity.  An affine function reaches its minimum on a
                // box at a corner, so these three minima are an exact
                // feasibility check for every loaded pillar.
                let pillars = model
                    .intensities
                    .issuer_only
                    .len()
                    .min(model.intensities.underlying_only.len())
                    .min(model.intensities.common.len());
                for loading in row.loadings {
                    let pillar = match loading.parameter {
                        VwapPanelParameter::FixedMarginalCommon { pillar } => Some(pillar),
                        VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
                            CbRollingDeliveryRiskParameter::Market(
                                JumpRiskParameter::HazardPillar(pillar),
                            ),
                        )) => Some(pillar),
                        _ => None,
                    };
                    if pillar.is_some_and(|pillar| pillar >= pillars) {
                        return Err(invalid("anchor hazard pillar out of range"));
                    }
                }
                for pillar in 0..pillars {
                    let mut issuer = Vec::new();
                    let mut underlying = Vec::new();
                    let mut common = Vec::new();
                    for loading in row.loadings {
                        match loading.parameter {
                            VwapPanelParameter::FixedMarginalCommon { pillar: k }
                                if k == pillar =>
                            {
                                issuer.push((loading.column, -loading.coefficient));
                                underlying.push((loading.column, -loading.coefficient));
                                common.push((loading.column, loading.coefficient));
                            }
                            VwapPanelParameter::Vwap(CbVwapRollingResetRiskParameter::Rolling(
                                CbRollingDeliveryRiskParameter::Market(
                                    JumpRiskParameter::HazardPillar(k),
                                ),
                            )) if k == pillar => common.push((loading.column, loading.coefficient)),
                            _ => {}
                        }
                    }
                    if issuer.is_empty() && underlying.is_empty() && common.is_empty() {
                        continue;
                    }
                    let minimum = |base: f64, terms: &[(usize, f64)]| {
                        base + ordered_sum((0..n).map(|j| {
                            let a =
                                ordered_sum(terms.iter().filter(|(k, _)| *k == j).map(|(_, a)| *a));
                            let (lo, hi) = config.solver.physical_bounds[j];
                            (a * lo).min(a * hi)
                        }))
                    };
                    let issuer_min = minimum(model.intensities.issuer_only[pillar], &issuer);
                    let underlying_min =
                        minimum(model.intensities.underlying_only[pillar], &underlying);
                    let common_min = minimum(model.intensities.common[pillar], &common);
                    if !issuer_min.is_finite()
                        || !underlying_min.is_finite()
                        || !common_min.is_finite()
                        || issuer_min < 0.0
                        || underlying_min < 0.0
                        || common_min < 0.0
                    {
                        return Err(invalid("fixed-marginal hazard box is infeasible"));
                    }
                }
                let _ = price_eb_two_name_anchor_with_tangents(
                    market,
                    model,
                    match row.instrument {
                        VwapPanelInstrument::Anchor { anchor, .. } => anchor,
                        _ => unreachable!(),
                    },
                    numerics,
                    &EbTwoNameTangentRequest { parameters: &[] },
                )?;
            }
        }
    }
    let estimated = rows
        .len()
        .checked_mul(n.max(1))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| invalid("VWAP panel work overflow"))?;
    if estimated > config.max_total_work {
        return Err(CcbError::ResourceLimit("VWAP panel work budget".into()));
    }
    if !rows.iter().any(|r| r.quote.data().1 > 0.0) {
        return Err(invalid("no positive-weight quotes"));
    }
    Ok(PreparedVwapResetPanel { rows, config })
}

fn reported_work(work: [u64; 2]) -> Result<[usize; 2], CcbError> {
    Ok([
        usize::try_from(work[0])
            .map_err(|_| CcbError::ResourceLimit("VWAP panel rollback counter overflow".into()))?,
        usize::try_from(work[1])
            .map_err(|_| CcbError::ResourceLimit("VWAP panel transport counter overflow".into()))?,
    ])
}

fn status_for(status: DeliveryDerivativeStatus, unavailable: bool) -> DeliveryDerivativeStatus {
    if unavailable {
        merge_delivery_status(status, DeliveryDerivativeStatus::InterpolationKnot)
    } else {
        status
    }
}

fn shift_market_for_parameter(
    market: &mut ConvertibleMarketSnapshot,
    model: &mut EbTwoNameJumpModel,
    spreads: &mut DeliverySpreads,
    parameter: CbVwapRollingResetRiskParameter,
    shift: f64,
) -> Result<(), CcbError> {
    let CbVwapRollingResetRiskParameter::Rolling(rolling) = parameter else {
        return Ok(());
    };
    match rolling {
        CbRollingDeliveryRiskParameter::Spot => {
            market.spot += shift;
            if let Some(surface) = market.equity_surface.as_mut() {
                surface.spot = market.spot;
            }
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::FlatVolatility) => {
            market
                .equity_surface
                .as_mut()
                .ok_or_else(|| invalid("VWAP volatility loading requires a volatility surface"))?
                .flat_volatility += shift;
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelRate) => {
            for (time, discount) in market
                .discount_curve
                .times
                .iter()
                .zip(&mut market.discount_curve.discounts)
            {
                *discount *= (-shift * *time).exp();
            }
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::ParallelBorrow) => {
            let curve = market
                .borrow_curve
                .as_mut()
                .ok_or_else(|| invalid("carry loading requires a borrow curve"))?;
            for value in &mut curve.values {
                *value += shift;
            }
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::JumpIntensity) => {
            if let Some(jump) = model.nondefault_jumps.as_mut() {
                match jump {
                    CcbJumpModel::Merton { lambda, .. } | CcbJumpModel::Kou { lambda, .. } => {
                        *lambda += shift
                    }
                }
            } else {
                return Err(invalid("jump loading requires a jump law"));
            }
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::MertonMean) => {
            if let Some(CcbJumpModel::Merton { mu_j, .. }) = model.nondefault_jumps.as_mut() {
                *mu_j += shift;
            } else {
                return Err(invalid("Merton loading requires a Merton law"));
            }
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::MertonStdDev) => {
            if let Some(CcbJumpModel::Merton { sigma_j, .. }) = model.nondefault_jumps.as_mut() {
                *sigma_j += shift;
            } else {
                return Err(invalid("Merton loading requires a Merton law"));
            }
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::KouUpProbability) => {
            if let Some(CcbJumpModel::Kou { p_up, .. }) = model.nondefault_jumps.as_mut() {
                *p_up += shift;
            } else {
                return Err(invalid("Kou loading requires a Kou law"));
            }
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::KouUpDecay) => {
            if let Some(CcbJumpModel::Kou { eta_up, .. }) = model.nondefault_jumps.as_mut() {
                *eta_up += shift;
            } else {
                return Err(invalid("Kou loading requires a Kou law"));
            }
        }
        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::KouDownDecay) => {
            if let Some(CcbJumpModel::Kou { eta_down, .. }) = model.nondefault_jumps.as_mut() {
                *eta_down += shift;
            } else {
                return Err(invalid("Kou loading requires a Kou law"));
            }
        }
        CbRollingDeliveryRiskParameter::LiquidityOas => spreads.liquidity_oas += shift,
        CbRollingDeliveryRiskParameter::PendingBorrow => spreads.pending_borrow_shift += shift,
        CbRollingDeliveryRiskParameter::Market(_)
        | CbRollingDeliveryRiskParameter::PendingRecovery => {}
        CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(_) => {}
    }
    Ok(())
}

fn shifted_anchor_inputs(
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    coordinates: &[f64],
    loadings: &[VwapPanelLoading],
) -> Result<(ConvertibleMarketSnapshot, EbTwoNameJumpModel), CcbError> {
    let mut market = market.clone();
    let mut model = model.clone();
    let loadings = canonical_loadings(loadings)?;
    let mut shifts: Vec<(EbTwoNameRiskParameter, Vec<f64>)> = Vec::new();
    for loading in &loadings {
        let coordinate = *coordinates
            .get(loading.column)
            .ok_or_else(|| invalid("anchor column"))?;
        for (parameter, direction) in anchor_parameter_directions(loading.parameter) {
            let shift = loading.coefficient * coordinate * direction;
            if let Some(g) = shifts.iter_mut().find(|g| g.0 == parameter) {
                g.1.push(shift);
            } else {
                shifts.push((parameter, vec![shift]));
            }
        }
    }
    shifts.sort_by_key(|g| format!("{:?}", g.0));
    for (parameter, terms) in shifts {
        apply_anchor_parameter(
            &mut market,
            &mut model,
            parameter,
            bond_halt_queue_panel::stable_sum(terms).map_err(|e| invalid(e.to_string()))?,
        )?;
    }
    Ok((market, model))
}

fn apply_anchor_parameter(
    market: &mut ConvertibleMarketSnapshot,
    model: &mut EbTwoNameJumpModel,
    parameter: EbTwoNameRiskParameter,
    shift: f64,
) -> Result<(), CcbError> {
    match parameter {
        EbTwoNameRiskParameter::Spot => {
            market.spot += shift;
            if let Some(surface) = market.equity_surface.as_mut() {
                surface.spot = market.spot;
            }
        }
        EbTwoNameRiskParameter::FlatVolatility => {
            market
                .equity_surface
                .as_mut()
                .ok_or_else(|| invalid("anchor volatility surface is missing"))?
                .flat_volatility += shift;
        }
        EbTwoNameRiskParameter::ParallelRate => {
            for (time, discount) in market
                .discount_curve
                .times
                .iter()
                .zip(&mut market.discount_curve.discounts)
            {
                *discount *= (-shift * *time).exp();
            }
        }
        EbTwoNameRiskParameter::Carry => {
            let curve = market
                .borrow_curve
                .as_mut()
                .ok_or_else(|| invalid("anchor carry curve is missing"))?;
            for value in &mut curve.values {
                *value += shift;
            }
        }
        EbTwoNameRiskParameter::IssuerIntensityPillar(k) => {
            *model
                .intensities
                .issuer_only
                .get_mut(k)
                .ok_or_else(|| invalid("anchor issuer hazard pillar out of range"))? += shift;
        }
        EbTwoNameRiskParameter::UnderlyingIntensityPillar(k) => {
            *model
                .intensities
                .underlying_only
                .get_mut(k)
                .ok_or_else(|| invalid("anchor underlying hazard pillar out of range"))? += shift;
        }
        EbTwoNameRiskParameter::CommonIntensityPillar(k) => {
            *model
                .intensities
                .common
                .get_mut(k)
                .ok_or_else(|| invalid("anchor common hazard pillar out of range"))? += shift;
        }
        EbTwoNameRiskParameter::JumpIntensity
        | EbTwoNameRiskParameter::MertonMean
        | EbTwoNameRiskParameter::MertonStdDev
        | EbTwoNameRiskParameter::KouUpProbability
        | EbTwoNameRiskParameter::KouUpDecay
        | EbTwoNameRiskParameter::KouDownDecay => {
            shift_market_for_parameter(
                market,
                model,
                &mut DeliverySpreads::default(),
                CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                    match parameter {
                        EbTwoNameRiskParameter::JumpIntensity => JumpRiskParameter::JumpIntensity,
                        EbTwoNameRiskParameter::MertonMean => JumpRiskParameter::MertonMean,
                        EbTwoNameRiskParameter::MertonStdDev => JumpRiskParameter::MertonStdDev,
                        EbTwoNameRiskParameter::KouUpProbability => {
                            JumpRiskParameter::KouUpProbability
                        }
                        EbTwoNameRiskParameter::KouUpDecay => JumpRiskParameter::KouUpDecay,
                        EbTwoNameRiskParameter::KouDownDecay => JumpRiskParameter::KouDownDecay,
                        _ => unreachable!(),
                    },
                )),
                shift,
            )?;
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn shifted_reset_inputs<T>(
    problem: &CbVwapRollingResetProblem<'_>,
    coordinates: &[f64],
    loadings: &[VwapPanelLoading],
    evaluate: impl FnOnce(&CbVwapRollingResetProblem<'_>) -> Result<T, CcbError>,
) -> Result<T, CcbError> {
    use CbRollingDeliveryRiskParameter as R;
    use CbVwapRollingResetRiskParameter as P;

    let loadings = canonical_loadings(loadings)?;
    let loadings = &loadings;
    let mut shifts: Vec<(P, f64)> = Vec::new();
    let mut delivery_loadings = Vec::new();
    for loading in loadings {
        let coordinate = coordinates
            .get(loading.column)
            .ok_or_else(|| invalid("VWAP panel loading outside coordinates"))?;
        let shift = loading.coefficient * coordinate;
        if !shift.is_finite() {
            return Err(invalid("nonfinite VWAP panel loading shift"));
        }
        let VwapPanelParameter::Vwap(parameter) = loading.parameter else {
            return Err(invalid("fixed-marginal coordinates require an anchor"));
        };
        if let Some((_, total)) = shifts.iter_mut().find(|(p, _)| *p == parameter) {
            *total += shift;
        } else {
            shifts.push((parameter, shift));
        }
        let mapped = match parameter {
            P::Rolling(R::Market(p)) => {
                if problem.jumps.is_none()
                    && matches!(
                        p,
                        JumpRiskParameter::JumpIntensity
                            | JumpRiskParameter::MertonMean
                            | JumpRiskParameter::MertonStdDev
                            | JumpRiskParameter::KouUpProbability
                            | JumpRiskParameter::KouUpDecay
                            | JumpRiskParameter::KouDownDecay
                    )
                {
                    return Err(invalid("jump loading requires a jump law"));
                }
                Some(DeliveryFitParameter::Market(p))
            }
            P::Rolling(R::PendingRecovery) => Some(DeliveryFitParameter::PendingRecovery),
            P::Rolling(R::PendingBorrow) => Some(DeliveryFitParameter::DeliveryBorrow),
            P::Rolling(R::LiquidityOas) => Some(DeliveryFitParameter::LiquidityOas),
            _ => None,
        };
        if let Some(parameter) = mapped {
            delivery_loadings.push(DeliveryParameterLoading {
                column: loading.column,
                parameter,
                coefficient: loading.coefficient,
            });
        }
    }
    if shifts
        .iter()
        .any(|(p, _)| *p == P::Rolling(R::Market(JumpRiskParameter::ParallelBorrow)))
        && problem.market.borrow_curve.is_none()
    {
        return Err(invalid("carry loading requires a borrow curve"));
    }
    // Reuse the delivery panel's additive market/recovery coordinates.
    let (mut market, jumps, delivery, spreads) = delivery_trial_checked(
        &CbDeliveryPanelRow {
            contract: problem.contract,
            market: problem.market,
            jumps: problem.jumps,
            delivery: problem.delivery,
            clauses: problem.clauses,
            claim: DeliveryPanelClaim::LiveConvertible,
            quote: DeliveryFitQuote::CashPerPosition {
                target: 0.0,
                weight: 1.0,
                scale: 1.0,
            },
            spreads: problem.spreads,
            loadings: &delivery_loadings,
            oas_reference: None,
        },
        coordinates,
        false,
    )?;
    let mut contract = problem.contract.clone();
    let mut fixings = problem.fixings.to_vec();
    let mut sessions: Vec<_> = problem
        .fixings
        .iter()
        .map(|f| f.sessions.to_vec())
        .collect();
    let mut volumes: Vec<Vec<_>> = problem
        .fixings
        .iter()
        .map(|f| {
            f.sessions
                .iter()
                .map(|s| s.future_volume.to_vec())
                .collect()
        })
        .collect();
    for (parameter, shift) in shifts {
        if !shift.is_finite() {
            return Err(invalid("nonfinite VWAP panel aggregate shift"));
        }
        match parameter {
            P::InitialConversionPrice => {
                contract.spec.spec.conversion.initial_price += shift;
                if !contract.spec.spec.conversion.initial_price.is_finite()
                    || contract.spec.spec.conversion.initial_price <= 0.0
                {
                    return Err(invalid("invalid shifted initial conversion price"));
                }
                if is_nominal_ratio(problem.contract) {
                    contract.spec.spec.conversion.initial_ratio = contract.spec.spec.face_per_unit
                        / contract.spec.spec.conversion.initial_price;
                }
            }
            P::Rolling(R::Spot) => {
                market.spot += shift;
                if let Some(surface) = market.equity_surface.as_mut() {
                    surface.spot = market.spot;
                }
            }
            P::Rolling(R::OwnerThresholdMultiplier(slot)) => {
                use crate::resolve::{
                    ClauseOwner, clause_owner_for_trigger_slot, override_clause_owner_threshold,
                };
                let owner = clause_owner_for_trigger_slot(&contract, slot)
                    .map_err(|e| invalid(e.to_string()))?;
                let rule = match owner {
                    ClauseOwner::Call(i) => contract.spec.spec.issuer_calls[i].trigger,
                    ClauseOwner::Put(i) => contract.spec.spec.holder_puts[i].trigger,
                    ClauseOwner::Reset(i) => contract.spec.spec.resets[i].trigger,
                }
                .ok_or_else(|| invalid("owner threshold is not triggered"))?;
                let threshold = rule.threshold + shift;
                if !threshold.is_finite() || threshold <= 0.0 {
                    return Err(invalid("invalid shifted owner threshold"));
                }
                override_clause_owner_threshold(&mut contract, owner, threshold)
                    .map_err(|e| invalid(e.to_string()))?;
            }
            P::AuditedBps { fixing }
            | P::ContractualPriceFloor { fixing }
            | P::CandidateFraction { fixing }
            | P::ApprovalProbability { fixing } => {
                let fixing = fixings
                    .get_mut(fixing)
                    .ok_or_else(|| invalid("VWAP loading fixing index out of range"))?;
                match parameter {
                    P::AuditedBps { .. } => fixing.audited_bps += shift,
                    P::ContractualPriceFloor { .. } => fixing.contractual_price_floor += shift,
                    P::CandidateFraction { .. } => match &mut fixing.candidate {
                        CbVwapRollingResetCandidate::FractionOfCurrent { fraction } => {
                            *fraction += shift
                        }
                        _ => {
                            return Err(invalid(
                                "candidate loading requires a fraction of current price",
                            ));
                        }
                    },
                    P::ApprovalProbability { .. } => match &mut fixing.approval {
                        CbVwapRollingResetApproval::ExogenousProbability { probability } => {
                            *probability += shift
                        }
                        _ => {
                            return Err(invalid(
                                "approval loading requires an exogenous probability",
                            ));
                        }
                    },
                    _ => unreachable!(),
                }
                if !fixing.audited_bps.is_finite()
                    || !fixing.contractual_price_floor.is_finite()
                    || matches!(fixing.candidate, CbVwapRollingResetCandidate::FractionOfCurrent { fraction }
                        if !fraction.is_finite() || fraction <= 0.0)
                    || matches!(fixing.approval, CbVwapRollingResetApproval::ExogenousProbability { probability }
                        if !probability.is_finite() || !(0.0..=1.0).contains(&probability))
                {
                    return Err(invalid("shifted VWAP fixing leaves its financial domain"));
                }
            }
            P::RealizedTurnover { fixing, session } | P::RealizedVolume { fixing, session } => {
                let realized = sessions
                    .get_mut(fixing)
                    .and_then(|s| s.get_mut(session))
                    .ok_or_else(|| invalid("VWAP loading session index out of range"))?
                    .realized
                    .as_mut()
                    .ok_or_else(|| invalid("realized loading requires a historical session"))?;
                match parameter {
                    P::RealizedTurnover { .. } => realized.turnover_amount += shift,
                    _ => realized.traded_volume += shift,
                }
            }
            P::FutureVolumeScale { fixing, session } => {
                let original = problem
                    .fixings
                    .get(fixing)
                    .and_then(|f| f.sessions.get(session))
                    .ok_or_else(|| invalid("VWAP loading session index out of range"))?;
                if original.realized.is_some() || original.future_volume.is_empty() {
                    return Err(invalid(
                        "future-volume loading requires an unreleased session",
                    ));
                }
                if 1.0 + shift <= 0.0 {
                    return Err(invalid("future-volume scale must be positive"));
                }
                for slice in &mut volumes[fixing][session] {
                    slice.volume_rate *= 1.0 + shift;
                    if !slice.volume_rate.is_finite() {
                        return Err(invalid("nonfinite shifted future volume"));
                    }
                }
            }
            // These primitives were applied by delivery_trial above.
            P::Rolling(R::Market(_) | R::PendingRecovery | R::PendingBorrow | R::LiquidityOas) => {}
        }
    }
    shift_current_conversion(problem, &mut contract, market.spot);
    for ((fixing, sessions), volumes) in fixings.iter_mut().zip(&mut sessions).zip(&volumes) {
        for (session, slices) in sessions.iter_mut().zip(volumes) {
            if let Some(realized) = session.realized
                && (!realized.turnover_amount.is_finite()
                    || !realized.traded_volume.is_finite()
                    || realized.turnover_amount < 0.0
                    || realized.traded_volume < 0.0
                    || realized.traded_volume == 0.0 && realized.turnover_amount != 0.0)
            {
                return Err(invalid("invalid shifted realized VWAP session"));
            }
            session.future_volume = slices;
        }
        fixing.sessions = sessions;
    }
    evaluate(&CbVwapRollingResetProblem {
        contract: &contract,
        market: &market,
        jumps: problem.jumps.map(|_| jumps),
        delivery: &delivery,
        clauses: problem.clauses,
        spreads,
        future_sessions: problem.future_sessions,
        fixings: &fixings,
    })
}

fn shift_current_conversion(
    problem: &CbVwapRollingResetProblem<'_>,
    contract: &mut ResolvedConvertibleBond,
    spot: f64,
) {
    let old_current = problem.contract.state.conversion_price;
    let old_price = problem.contract.spec.spec.conversion.initial_price;
    let new_price = contract.spec.spec.conversion.initial_price;
    if old_price == new_price && spot == problem.market.spot {
        return;
    }
    let mut actions: Vec<_> = problem
        .contract
        .spec
        .spec
        .corporate_actions
        .iter()
        .filter(|action| action.date() <= contract.valuation_date)
        .collect();
    actions.sort_by(|a, b| {
        a.date()
            .cmp(&b.date())
            .then(a.canonical_rank().cmp(&b.canonical_rank()))
            .then(a.source_id().cmp(b.source_id()))
    });
    if actions.is_empty() {
        if (problem.contract.state.conversion_price - old_price).abs()
            <= 1e-12 * (1.0 + old_price.abs())
        {
            contract.state.conversion_price += new_price - old_price;
        }
    } else {
        let replay = |mut price, reference_spot| {
            let mut ratio = 1.0;
            for action in &actions {
                crate::state::apply_corporate_action_terms_with_spot(
                    &contract.spec,
                    &mut price,
                    &mut ratio,
                    action,
                    Some(reference_spot),
                );
            }
            price
        };
        contract.state.conversion_price +=
            replay(new_price, spot) - replay(old_price, problem.market.spot);
    }
    let multiplier_ratio = if is_nominal_ratio(problem.contract) {
        1.0
    } else {
        new_price / old_price
    };
    contract.state.conversion_ratio = problem.contract.state.conversion_ratio
        * (old_current / contract.state.conversion_price)
        * multiplier_ratio;
}

fn reset_report_for(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    request: &[CbVwapRollingResetRiskParameter],
) -> Result<CbVwapRollingResetReport, CcbError> {
    price_cb_vwap_rolling_reset_with_tangents(
        problem,
        prepared,
        &CbVwapRollingResetTangentRequest {
            parameters: request,
        },
    )
}

fn anchor_report_for(
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    anchor: EbTwoNameAnchor,
    numerics: &EbTwoNamePideConfig,
    request: &[EbTwoNameRiskParameter],
) -> Result<EbTwoNameDeliveryReport, CcbError> {
    price_eb_two_name_anchor_with_work(
        market,
        model,
        anchor,
        numerics,
        &EbTwoNameTangentRequest {
            parameters: request,
        },
    )
}

fn oas_value_and_slope(
    row: &VwapPanelRow<'_>,
    dirty: f64,
) -> Result<(f64, f64, DeliveryDerivativeStatus), CcbError> {
    validate_row_binding(row)?;
    let reference = row
        .oas_reference
        .ok_or_else(|| invalid("VWAP OAS reference is missing"))?;
    let (lo, hi) = reference.bracket;
    let reference_value = |z: f64| -> Result<f64, CcbError> {
        let mut problem = CbVwapRollingResetProblem {
            contract: reference.problem.contract,
            market: reference.problem.market,
            jumps: reference.problem.jumps,
            delivery: reference.problem.delivery,
            clauses: reference.problem.clauses,
            spreads: reference.problem.spreads,
            future_sessions: reference.problem.future_sessions,
            fixings: reference.problem.fixings,
        };
        problem.spreads.liquidity_oas += z;
        let report = reset_report_for(&problem, reference.prepared, &[])?;
        Ok(report.dirty_value - dirty)
    };
    let flo = reference_value(lo)?;
    let fhi = reference_value(hi)?;
    if !flo.is_finite()
        || !fhi.is_finite()
        || flo.signum() == fhi.signum() && flo != 0.0 && fhi != 0.0
    {
        return Err(invalid("VWAP OAS quote is outside its bracket"));
    }
    let root = if flo == 0.0 {
        lo
    } else if fhi == 0.0 {
        hi
    } else {
        brent_solve(
            |z| reference_value(z).unwrap_or(f64::NAN),
            lo,
            hi,
            1.0e-12,
            128,
        )
        .map_err(|_| invalid("VWAP OAS inversion failed"))?
    };
    // Only the converged root receives a tangent request.
    let mut problem = CbVwapRollingResetProblem {
        contract: reference.problem.contract,
        market: reference.problem.market,
        jumps: reference.problem.jumps,
        delivery: reference.problem.delivery,
        clauses: reference.problem.clauses,
        spreads: reference.problem.spreads,
        future_sessions: reference.problem.future_sessions,
        fixings: reference.problem.fixings,
    };
    problem.spreads.liquidity_oas += root;
    let lane =
        CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::LiquidityOas);
    let slope_report = reset_report_for(&problem, reference.prepared, &[lane])?;
    let slope = slope_report
        .sensitivities
        .first()
        .and_then(|s| s.dirty_value)
        .ok_or_else(|| invalid("VWAP OAS reference tangent unavailable"))?;
    if !slope.is_finite() || slope.abs() < 1.0e-14 {
        return Err(invalid("singular VWAP OAS reference"));
    }
    let status = slope_report
        .sensitivities
        .first()
        .map(|s| s.status)
        .unwrap_or(DeliveryDerivativeStatus::SmoothBranch);
    Ok((root, slope, status))
}

type VwapPanelRowEvaluation = (
    f64,
    f64,
    f64,
    Vec<f64>,
    Vec<f64>,
    DeliveryDerivativeStatus,
    Vec<bool>,
);

fn evaluate_row(
    row: &VwapPanelRow<'_>,
    coordinates: &[f64],
    n: usize,
) -> Result<VwapPanelRowEvaluation, CcbError> {
    validate_row_binding(row)?;
    let mut request = Vec::<CbVwapRollingResetRiskParameter>::new();
    for loading in row.loadings {
        for (parameter, _) in parameter_directions(loading.parameter) {
            if !request.contains(&parameter) {
                request.push(parameter);
            }
        }
    }
    let mut prices = vec![0.0; n];
    let mut cash_jac = vec![0.0; n];
    let mut unavailable_lanes = vec![false; n];
    let mut status = DeliveryDerivativeStatus::SmoothBranch;
    let (dirty, cash) = match row.instrument {
        VwapPanelInstrument::Reset { problem, prepared } => {
            let report = shifted_reset_inputs(problem, coordinates, row.loadings, |shifted| {
                reset_report_for(shifted, prepared, &request)
            })?;
            for loading in row.loadings {
                for (parameter, mut direction) in parameter_directions(loading.parameter) {
                    if matches!(
                        parameter,
                        CbVwapRollingResetRiskParameter::FutureVolumeScale { .. }
                    ) {
                        // The engine seeds a relative bump at the trial volume;
                        // panel coordinates scale the original volume instead.
                        let scale = 1.0
                            + row
                                .loadings
                                .iter()
                                .filter(|other| other.parameter == loading.parameter)
                                .map(|other| other.coefficient * coordinates[other.column])
                                .sum::<f64>();
                        direction /= scale;
                    }
                    if let Some(s) = report
                        .sensitivities
                        .iter()
                        .find(|s| s.parameter == parameter)
                    {
                        let unavailable = s.dirty_value.is_none() || s.cash_component.is_none();
                        unavailable_lanes[loading.column] |= unavailable;
                        status = merge_delivery_status(status, status_for(s.status, unavailable));
                        if let Some(value) = s.dirty_value {
                            prices[loading.column] += loading.coefficient * direction * value;
                        }
                        if let Some(value) = s.cash_component {
                            cash_jac[loading.column] += loading.coefficient * direction * value;
                        }
                    } else {
                        unavailable_lanes[loading.column] = true;
                    }
                }
            }
            (report.dirty_value, report.cash_component)
        }
        VwapPanelInstrument::Anchor {
            market,
            model,
            anchor,
            numerics,
        } => {
            let (market, model) = shifted_anchor_inputs(market, model, coordinates, row.loadings)?;
            let mut arisk = Vec::<EbTwoNameRiskParameter>::new();
            for loading in row.loadings {
                for (mapped, _) in anchor_parameter_directions(loading.parameter) {
                    if !arisk.contains(&mapped) {
                        arisk.push(mapped);
                    }
                }
            }
            let report = anchor_report_for(&market, &model, anchor, numerics, &arisk)?;
            for loading in row.loadings {
                for (mapped, direction) in anchor_parameter_directions(loading.parameter) {
                    if let Some(s) = report.sensitivities.iter().find(|s| s.parameter == mapped) {
                        let unavailable = s.price.is_none() || s.cash_component.is_none();
                        unavailable_lanes[loading.column] |= unavailable;
                        status = merge_delivery_status(status, status_for(s.status, unavailable));
                        if let Some(value) = s.price {
                            prices[loading.column] += loading.coefficient * direction * value;
                        }
                        if let Some(value) = s.cash_component {
                            cash_jac[loading.column] += loading.coefficient * direction * value;
                        }
                    } else {
                        unavailable_lanes[loading.column] = true;
                    }
                }
            }
            (report.dirty_value, report.cash_component)
        }
    };
    // The match above folds statuses while processing lanes; initialize from
    // the actual lane statuses rather than allowing row ordering to dominate.
    if row.loadings.is_empty() {
        status = DeliveryDerivativeStatus::SmoothBranch;
    }
    let (native, quote_slope) = match row.quote {
        VwapPanelQuote::CashPerPosition { .. } => (dirty, 1.0),
        VwapPanelQuote::Bond { quote, .. } => match quote.convention {
            QuoteConvention::DirtyPrice | QuoteConvention::CleanPrice => {
                let VwapPanelInstrument::Reset { problem, .. } = row.instrument else {
                    return Err(invalid("anchor Bond rows are unsupported"));
                };
                (
                    model_quote_value(problem.contract, dirty, quote.convention),
                    100.0 / problem.contract.spec.spec.face_per_unit,
                )
            }
            QuoteConvention::Oas => {
                let (oas, slope, oas_status) = oas_value_and_slope(row, dirty)?;
                status = merge_delivery_status(status, oas_status);
                for flag in &mut unavailable_lanes {
                    *flag |= oas_status != DeliveryDerivativeStatus::SmoothBranch;
                }
                (oas, 1.0 / slope)
            }
            QuoteConvention::Yield => {
                return Err(invalid("VWAP panel yield quotes are unsupported"));
            }
        },
    };
    for derivative in &mut prices {
        *derivative *= quote_slope;
    }
    Ok((
        native,
        dirty,
        cash,
        prices,
        cash_jac,
        status,
        unavailable_lanes,
    ))
}

pub fn evaluate_vwap_reset_panel(
    prepared: &PreparedVwapResetPanel<'_>,
    z: &[f64],
) -> Result<VwapPanelEvaluation, CcbError> {
    evaluate_vwap_reset_panel_with_work(prepared, z, &mut [0, 0])
}

fn evaluate_vwap_reset_panel_with_work(
    prepared: &PreparedVwapResetPanel<'_>,
    z: &[f64],
    work: &mut [u64; 2],
) -> Result<VwapPanelEvaluation, CcbError> {
    let initial_work = *work;
    let mut evaluation = with_pide_work(
        work,
        [u64::MAX; 2],
        prepared.config.max_total_work as u64,
        "VWAP panel work budget",
        || evaluate_vwap_reset_panel_inner(prepared, z),
    )?;
    evaluation.work = reported_work([work[0] - initial_work[0], work[1] - initial_work[1]])?;
    Ok(evaluation)
}

fn evaluate_vwap_reset_panel_inner(
    prepared: &PreparedVwapResetPanel<'_>,
    z: &[f64],
) -> Result<VwapPanelEvaluation, CcbError> {
    let n = prepared.config.solver.initial_z.len();
    if z.len() != n || z.iter().any(|value| !value.is_finite()) {
        return Err(invalid("VWAP panel coordinate shape"));
    }
    let mut x = Vec::with_capacity(n);
    let mut dx = Vec::with_capacity(n);
    for (j, value) in z.iter().copied().enumerate() {
        let (physical, derivative) = coordinate_for(prepared.config, j, value)?;
        let (lo, hi) = prepared.config.solver.physical_bounds[j];
        if physical < lo || physical > hi {
            return Err(invalid("VWAP panel coordinate outside physical bounds"));
        }
        x.push(physical);
        dx.push(derivative);
    }
    let mut out = VwapPanelEvaluation {
        native_quotes: Vec::with_capacity(prepared.rows.len()),
        dirty_cash_values: Vec::with_capacity(prepared.rows.len()),
        cash_components: Vec::with_capacity(prepared.rows.len()),
        quote_jacobian: Vec::with_capacity(prepared.rows.len()),
        cash_jacobian: Vec::with_capacity(prepared.rows.len()),
        residuals: Vec::with_capacity(prepared.rows.len()),
        branch_status: Vec::with_capacity(prepared.rows.len()),
        unavailable_lanes: Vec::with_capacity(prepared.rows.len()),
        objective: 0.0,
        work: [0, 0],
    };
    let mut losses = Vec::new();
    for row in prepared.rows {
        let loadings = canonical_loadings(row.loadings)?;
        let row = &VwapPanelRow {
            loadings: &loadings,
            ..*row
        };
        let (native, dirty, cash, mut jac, mut cash_jac, status, unavailable) =
            evaluate_row(row, &x, n)?;
        for j in 0..n {
            jac[j] *= dx[j];
            cash_jac[j] *= dx[j];
        }
        let (target, weight, scale) = quote_data(row);
        let residual = (native - target) / scale;
        let delta = prepared.config.solver.huber_delta.unwrap_or(f64::INFINITY);
        losses.push(weight * huber_loss(residual, delta));
        out.native_quotes.push(native);
        out.dirty_cash_values.push(dirty);
        out.cash_components.push(cash);
        out.quote_jacobian.push(jac);
        out.cash_jacobian.push(cash_jac);
        out.residuals.push(residual);
        out.branch_status.push(status);
        out.unavailable_lanes.push(unavailable);
    }
    for j in 0..n {
        losses.push(prior_loss(
            x[j],
            prepared.config.solver.prior_center_x[j],
            prepared.config.solver.prior_precision_x[j],
            prepared.config.solver.scales_x[j],
        ));
    }
    out.objective = ordered_sum(losses.into_iter());
    if !out.objective.is_finite() || out.quote_jacobian.iter().flatten().any(|v| !v.is_finite()) {
        return Err(CcbError::NonFiniteResult);
    }
    Ok(out)
}

fn free_columns(config: &VwapPanelFitConfig) -> Vec<usize> {
    config
        .solver
        .physical_bounds
        .iter()
        .enumerate()
        .filter_map(|(j, (lo, hi))| (lo < hi).then_some(j))
        .collect()
}

fn active_bounds(config: &VwapPanelFitConfig, x: &[f64]) -> Vec<bool> {
    config
        .solver
        .physical_bounds
        .iter()
        .zip(x)
        .map(|((lo, hi), x)| x == lo || x == hi)
        .collect()
}
fn inverse_chart(chart: VwapPanelChart, x: f64) -> Result<f64, CcbError> {
    let z = match chart {
        VwapPanelChart::Identity => x,
        VwapPanelChart::LogAbove { floor } if x > floor => (x - floor).ln(),
        VwapPanelChart::LogitBetween { lower, upper } if x > lower && x < upper => {
            (x - lower).ln() - (upper - x).ln()
        }
        _ => return Err(invalid("physical step outside chart domain")),
    };
    if !z.is_finite() {
        return Err(CcbError::NonFiniteResult);
    }
    Ok(z)
}

fn objective_gradient_inf(
    prepared: &PreparedVwapResetPanel<'_>,
    z: &[f64],
    evaluation: &VwapPanelEvaluation,
) -> Result<f64, CcbError> {
    let delta = prepared.config.solver.huber_delta.unwrap_or(f64::INFINITY);
    let mut projected = Vec::new();
    for j in free_columns(prepared.config) {
        let (x, dx) = coordinate_for(prepared.config, j, z[j])?;
        let c = &prepared.config.solver;
        let g = ordered_sum(
            prepared
                .rows
                .iter()
                .enumerate()
                .filter(|(_, r)| r.quote.data().1 > 0.0)
                .map(|(i, row)| {
                    let (_, weight, scale) = quote_data(row);
                    weight
                        * evaluation.residuals[i].clamp(-delta, delta)
                        * evaluation.quote_jacobian[i][j]
                        / dx
                        * c.scales_x[j]
                        / scale
                }),
        ) + c.prior_precision_x[j] * (x - c.prior_center_x[j]) / c.scales_x[j];
        if !g.is_finite() {
            return Err(CcbError::NonFiniteResult);
        }
        let (lo, hi) = c.physical_bounds[j];
        projected.push(if x == lo {
            g.min(0.0)
        } else if x == hi {
            g.max(0.0)
        } else {
            g
        });
    }
    Ok(projected.into_iter().map(f64::abs).fold(0.0, f64::max))
}

pub fn calibrate_vwap_reset_panel_joint(
    prepared: &PreparedVwapResetPanel<'_>,
) -> Result<VwapPanelFitReport, CcbError> {
    let config = prepared.config;
    let mut z = config.solver.initial_z.clone();
    let mut total_work = [0, 0];
    let mut evaluation = evaluate_vwap_reset_panel_with_work(prepared, &z, &mut total_work)?;
    let mut damping = config.solver.initial_damping;
    let mut converged = false;
    let mut iterations = 0usize;
    for iteration in 0..config.solver.max_iterations {
        iterations = iteration;
        if objective_gradient_inf(prepared, &z, &evaluation)? <= config.solver.gradient_tolerance {
            converged = true;
            break;
        }
        iterations = iteration + 1;
        let chart_state: Vec<(f64, f64)> = z
            .iter()
            .enumerate()
            .map(|(j, value)| coordinate_for(config, j, *value))
            .collect::<Result<_, _>>()?;
        let free = free_columns(config);
        let delta = config.solver.huber_delta.unwrap_or(f64::INFINITY);
        let mut matrix = Vec::with_capacity(evaluation.quote_jacobian.len() + free.len());
        let mut rhs = Vec::with_capacity(evaluation.quote_jacobian.len() + free.len());
        for i in 0..evaluation.quote_jacobian.len() {
            let (_, weight, scale) = quote_data(&prepared.rows[i]);
            let residual = evaluation.residuals[i];
            let robust = if residual.abs() > delta {
                delta / residual.abs()
            } else {
                1.0
            };
            matrix.push(
                free.iter()
                    .map(|&j| {
                        weight.max(0.0).sqrt() * robust.sqrt() * evaluation.quote_jacobian[i][j]
                            / scale
                    })
                    .collect(),
            );
            rhs.push(-weight.max(0.0).sqrt() * robust.sqrt() * residual);
        }
        for (k, &j) in free.iter().enumerate() {
            let mut row = vec![0.0; free.len()];
            row[k] = config.solver.prior_precision_x[j].sqrt() * chart_state[j].1
                / config.solver.scales_x[j];
            matrix.push(row);
            rhs.push(
                -config.solver.prior_precision_x[j].sqrt()
                    * (chart_state[j].0 - config.solver.prior_center_x[j])
                    / config.solver.scales_x[j],
            );
        }
        if matrix.iter().flatten().chain(&rhs).any(|v| !v.is_finite()) {
            return Err(CcbError::NonFiniteResult);
        }
        let h0_diag = (0..free.len())
            .map(|k| {
                let col_norm_sq = ordered_sum(matrix.iter().map(|row| row[k] * row[k]));
                if !col_norm_sq.is_finite() {
                    return Err(CcbError::NonFiniteResult);
                }
                Ok(if col_norm_sq == 0.0 { 1.0 } else { col_norm_sq })
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (k, h0) in h0_diag.iter().copied().enumerate() {
            let mut row = vec![0.0; free.len()];
            row[k] = (damping * h0).sqrt();
            if !row[k].is_finite() {
                return Err(CcbError::NonFiniteResult);
            }
            matrix.push(row);
            rhs.push(0.0);
        }
        if free.is_empty() {
            converged = true;
            break;
        }
        let step = DataSvd::checked(&matrix)?.solve(&rhs, config.solver.rank_tolerance);
        if step.iter().any(|v| !v.is_finite()) {
            return Err(CcbError::NonFiniteResult);
        }
        let mut trial = z.clone();
        let mut realized = 0.0_f64;
        for (k, &j) in free.iter().enumerate() {
            let (x, dx) = chart_state[j];
            let raw = x + dx * step[k];
            if !raw.is_finite() {
                return Err(CcbError::NonFiniteResult);
            }
            let (lo, hi) = config.solver.physical_bounds[j];
            let next = raw.clamp(lo, hi);
            realized = realized.max(((next - x) / config.solver.scales_x[j]).abs());
            trial[j] = inverse_chart(chart_at(config, j), next)?;
        }
        if !realized.is_finite() {
            return Err(CcbError::NonFiniteResult);
        }
        if realized <= config.solver.step_tolerance {
            break;
        }
        let candidate = match evaluate_vwap_reset_panel_with_work(prepared, &trial, &mut total_work)
        {
            Ok(value) => value,
            Err(CcbError::ResourceLimit(message)) => {
                return Err(CcbError::ResourceLimit(message));
            }
            Err(_) => {
                damping *= 10.0;
                if !damping.is_finite() {
                    return Err(CcbError::NonFiniteResult);
                }
                continue;
            }
        };
        if candidate.objective < evaluation.objective {
            z = trial;
            evaluation = candidate;
            damping = (damping * 0.25).max(1.0e-14);
            let grad_inf = objective_gradient_inf(prepared, &z, &evaluation)?;
            if grad_inf <= config.solver.gradient_tolerance {
                converged = true;
                break;
            }
        } else {
            damping *= 10.0;
            if !damping.is_finite() {
                return Err(CcbError::NonFiniteResult);
            }
        }
    }
    let x: Vec<f64> = z
        .iter()
        .enumerate()
        .map(|(j, value)| coordinate_for(config, j, *value).map(|(x, _)| x))
        .collect::<Result<_, _>>()?;
    let derivatives: Vec<f64> = z
        .iter()
        .enumerate()
        .map(|(j, value)| coordinate_for(config, j, *value).map(|(_, dx)| dx))
        .collect::<Result<_, _>>()?;
    let mut physical_quote_jacobian = evaluation.quote_jacobian.clone();
    let mut physical_cash_jacobian = evaluation.cash_jacobian.clone();
    for row in &mut physical_quote_jacobian {
        for (j, value) in row.iter_mut().enumerate() {
            *value /= derivatives[j];
        }
    }
    for row in &mut physical_cash_jacobian {
        for (j, value) in row.iter_mut().enumerate() {
            *value /= derivatives[j];
        }
    }
    let free = free_columns(config);
    let weighted: Vec<Vec<f64>> = physical_quote_jacobian
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let (_, weight, scale) = quote_data(&prepared.rows[i]);
            free.iter()
                .map(|&j| weight.max(0.0).sqrt() * row[j] / scale)
                .collect()
        })
        .collect();
    let svd = DataSvd::new(&weighted);
    let singular_values = svd.singular_values().to_vec();
    let effective_rank = svd.rank(config.solver.rank_tolerance);
    let condition_number = if free.is_empty() {
        1.0
    } else if effective_rank == free.len() {
        singular_values.first().copied().unwrap_or(1.0)
            / singular_values.last().copied().unwrap_or(1.0)
    } else {
        f64::INFINITY
    };
    let [primal_rollbacks, transport_steps] = reported_work(total_work)?;
    let mut report = VwapPanelFitReport {
        fitted_x: x.clone(),
        model_quotes: evaluation.native_quotes.clone(),
        residuals: evaluation.residuals.clone(),
        quote_jacobian: physical_quote_jacobian,
        cash_jacobian: physical_cash_jacobian,
        singular_values,
        effective_rank,
        condition_number,
        active_bounds: active_bounds(config, &x),
        branch_status: evaluation.branch_status.clone(),
        unavailable_lanes: evaluation.unavailable_lanes.clone(),
        objective: evaluation.objective,
        converged,
        iterations,
        primal_rollbacks,
        transport_steps,
        quote_risk: VwapPanelQuoteRisk {
            method: config.quote_risk_method,
            status: EbRollingPanelRiskStatus::Nonconverged,
            by_quote: None,
            singular_values: Vec::new(),
            effective_rank: 0,
            relative_backward_residual: f64::INFINITY,
        },
    };
    report.quote_risk = checked_vwap_reset_panel_quote_risk(prepared, &report)?;
    Ok(report)
}

pub fn checked_vwap_reset_panel_quote_risk(
    prepared: &PreparedVwapResetPanel<'_>,
    fit: &VwapPanelFitReport,
) -> Result<VwapPanelQuoteRisk, CcbError> {
    let n = prepared.config.solver.initial_z.len();
    let m = prepared.rows.len();
    let solver = &prepared.config.solver;
    if [
        solver.physical_bounds.len(),
        solver.scales_x.len(),
        solver.prior_center_x.len(),
        solver.prior_precision_x.len(),
    ]
    .iter()
    .any(|k| *k != n)
    {
        return Err(invalid("malformed prepared VWAP solver shape"));
    }

    if fit.fitted_x.len() != n
        || fit.model_quotes.len() != m
        || fit.residuals.len() != m
        || fit.branch_status.len() != m
        || fit.cash_jacobian.len() != m
        || fit.cash_jacobian.iter().any(|r| r.len() != n)
        || fit
            .cash_jacobian
            .iter()
            .flatten()
            .chain(&fit.fitted_x)
            .chain(&fit.model_quotes)
            .chain(&fit.residuals)
            .chain(&fit.singular_values)
            .any(|v| !v.is_finite())
        || !fit.objective.is_finite()
        || fit.unavailable_lanes.len() != m
        || fit.unavailable_lanes.iter().any(|r| r.len() != n)
    {
        return Err(invalid("malformed VWAP panel fit"));
    }
    let cfg = &prepared.config.solver;
    let coordinates = (0..n)
        .map(|j| BondHaltQueueCoordinate {
            id: j.to_string(),
            initial_x: fit.fitted_x[j],
            physical_bounds: cfg.physical_bounds[j],
            scale_x: cfg.scales_x[j],
            prior_center_x: cfg.prior_center_x[j],
            prior_precision: cfg.prior_precision_x[j],
            chart: VwapPanelChart::Identity,
        })
        .collect();
    let method = match prepared.config.quote_risk_method {
        VwapPanelRiskMethod::ExactSquareIft => BondHaltQueueRiskMethod::ExactSquareIft,
        VwapPanelRiskMethod::ScaledWeightedPseudoinverse => {
            BondHaltQueueRiskMethod::WeightedProjection
        }
        VwapPanelRiskMethod::FrozenWeightGaussNewton { ridge } => {
            BondHaltQueueRiskMethod::FrozenHuberGaussNewton { ridge }
        }
    };
    let unavailable = fit
        .unavailable_lanes
        .iter()
        .zip(&fit.branch_status)
        .map(|(r, s)| {
            r.iter()
                .map(|u| {
                    *u || (!r.iter().any(|u| *u) && *s != DeliveryDerivativeStatus::SmoothBranch)
                })
                .collect()
        })
        .collect();
    let risk = bond_halt_queue_panel::legacy_risk(
        bond_halt_queue_panel::LegacyRiskInput {
            coordinates,
            quotes: prepared.rows.iter().map(|r| r.quote.data()).collect(),
            values: &fit.model_quotes,
            jacobian: &fit.quote_jacobian,
            active: &fit.active_bounds,
            unavailable,
            converged: fit.converged,
            native_tolerance: prepared.config.quote_tolerance,
            gradient_tolerance: cfg.gradient_tolerance,
            huber_delta: cfg.huber_delta,
        },
        &BondHaltQueueRiskConfig {
            method,
            standardized_quote_tolerance: f64::MAX,
            singular_absolute_tolerance: 1e-12,
            singular_relative_tolerance: cfg.rank_tolerance,
            max_condition: prepared.config.max_condition,
            backward_tolerance: prepared.config.inverse_backward_tolerance,
        },
    )
    .map_err(|e| invalid(e.to_string()))?;
    let status = super::eb_rolling_panel::legacy_risk_status(&risk.availability);
    Ok(VwapPanelQuoteRisk {
        method: prepared.config.quote_risk_method,
        status,
        by_quote: risk.by_quote,
        effective_rank: if matches!(
            risk.availability,
            BondHaltQueueRiskAvailability::RankDeficient
        ) {
            0
        } else {
            risk.singular_values.len()
        },
        singular_values: risk.singular_values,
        relative_backward_residual: risk.scaled_backward_residual.unwrap_or(0.0),
    })
}

fn two_diff(a: f64, b: f64) -> EbRollingPanelTwofold {
    match bond_halt_queue_panel::checked_two_diff(a, b) {
        Ok(v) => EbRollingPanelTwofold { hi: v.hi, lo: v.lo },
        Err(_) => EbRollingPanelTwofold {
            hi: f64::NAN,
            lo: f64::NAN,
        },
    }
}

fn sum_twofolds(wedges: &[EbRollingPanelTwofold; 6]) -> EbRollingPanelTwofold {
    match bond_halt_queue_panel::expansion_sum(wedges.iter().flat_map(|v| [v.hi, v.lo])) {
        Ok(v) => EbRollingPanelTwofold { hi: v.hi, lo: v.lo },
        Err(_) => EbRollingPanelTwofold {
            hi: f64::NAN,
            lo: f64::NAN,
        },
    }
}

fn twofold_residual(total: EbRollingPanelTwofold, excess: EbRollingPanelTwofold) -> f64 {
    bond_halt_queue_panel::expansion_sum([total.hi, total.lo, -excess.hi, -excess.lo])
        .map_or(f64::NAN, |v| v.hi + v.lo)
}

fn stage_contract(base: &ResolvedConvertibleBond, stage: usize) -> ResolvedConvertibleBond {
    let mut contract = base.clone();
    if stage <= 3 {
        contract.spec.spec.issuer_calls.clear();
        contract.exercise_schedules.retain(|schedule| {
            !matches!(
                schedule.kind,
                crate::events::ExerciseScheduleKind::IssuerCall
            )
        });
        contract
            .event_book
            .events
            .retain(|event| !matches!(event.kind, crate::events::EventKind::IssuerCall { .. }));
    }
    if stage <= 1 {
        // Preserve one structural reset clause per prepared fixing, but drop
        // all economic reset terms.  The inactive stage fixings below then
        // provide a true no-reset vertex without invalidating the frozen
        // accumulator geometry.
        for reset in &mut contract.spec.spec.resets {
            reset.lower_bound = 1.0e-12;
            reset.upper_bound = None;
            reset.reset_price = 1.0;
            reset.trigger = None;
        }
        // The VWAP engine requires a reset clause for each fixing to preserve
        // the prepared accumulator topology.  Approval=false makes those
        // clauses economically inactive while the reset events themselves
        // are removed from the legal event stream.
        contract.event_book.events.retain(|event| {
            !matches!(
                event.kind,
                crate::events::EventKind::Reset { .. }
                    | crate::events::EventKind::MandatoryConversion
            )
        });
    }
    if stage == 0 {
        contract.spec.spec.holder_puts.clear();
        contract.exercise_schedules.retain(|schedule| {
            !matches!(
                schedule.kind,
                crate::events::ExerciseScheduleKind::HolderPut
            )
        });
        contract
            .event_book
            .events
            .retain(|event| !matches!(event.kind, crate::events::EventKind::HolderPut { .. }));
        contract.spec.spec.conversion.window_start = contract.spec.spec.maturity_date.add_days(1);
        contract.spec.spec.conversion.initial_ratio = 0.0;
        contract.spec.spec.conversion.mandatory_conversion_date = None;
        contract.state.conversion_ratio = 0.0;
        contract.conversion_available.fill(false);
    }
    if stage < 5 {
        contract.spec.spec.conversion.settlement_lag_days = 0;
        contract.spec.spec.conversion_settlement.settlement_lag_days = 0;
    }
    contract
}

fn stage_fixings<'a>(
    fixings: &'a [CbVwapRollingResetFixing<'a>],
    stage: usize,
) -> Vec<CbVwapRollingResetFixing<'a>> {
    fixings
        .iter()
        .map(|fixing| CbVwapRollingResetFixing {
            approval: match stage {
                0 | 1 => CbVwapRollingResetApproval::Deterministic { approved: false },
                2 => CbVwapRollingResetApproval::ExogenousProbability { probability: 1.0 },
                _ => fixing.approval,
            },
            ..*fixing
        })
        .collect()
}

fn debt_reference_value(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    z: f64,
    bracket: (f64, f64),
) -> Result<f64, CcbError> {
    let mut strip = Vec::new();
    for event in &contract.event_book.events {
        if event.date > contract.valuation_date
            && matches!(
                event.kind,
                crate::events::EventKind::Coupon | crate::events::EventKind::Redemption
            )
        {
            let time = (event.date - contract.valuation_date) as f64 / 365.0;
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
        .map(|(time, cash)| cash * market.discount_factor(*time) * (-z * time).exp())
        .sum::<f64>();
    if !value.is_finite() || !z.is_finite() || bracket.0 >= bracket.1 {
        return Err(invalid("invalid debt OAS reference"));
    }
    Ok(value)
}

pub fn attribute_vwap_reset_panel_basis(
    prepared: &PreparedVwapResetPanel<'_>,
    fit: &VwapPanelFitReport,
) -> Result<VwapPanelBasisReport, CcbError> {
    attribute_vwap_reset_panel_basis_with_bracket(prepared, fit, (-0.25, 1.50))
}

pub fn attribute_vwap_reset_panel_basis_with_bracket(
    prepared: &PreparedVwapResetPanel<'_>,
    fit: &VwapPanelFitReport,
    debt_oas_bracket: (f64, f64),
) -> Result<VwapPanelBasisReport, CcbError> {
    attribute_vwap_reset_panel_basis_stages(prepared, fit, debt_oas_bracket, None, &mut [0, 0])
}

/// Stage-specific geometry. The slice follows caller row order (including anchors).
pub fn attribute_vwap_reset_panel_basis_with_stage_numerics(
    prepared: &PreparedVwapResetPanel<'_>,
    fit: &VwapPanelFitReport,
    debt_oas_bracket: (f64, f64),
    numerics: &[crate::pide::CbVwapRollingResetNumerics],
    work: &mut [u64; 2],
) -> Result<VwapPanelBasisReport, CcbError> {
    if numerics.len() != prepared.rows.len() {
        return Err(invalid("basis stage numerics shape"));
    }
    attribute_vwap_reset_panel_basis_stages(prepared, fit, debt_oas_bracket, Some(numerics), work)
}
fn attribute_vwap_reset_panel_basis_stages(
    prepared: &PreparedVwapResetPanel<'_>,
    fit: &VwapPanelFitReport,
    debt_oas_bracket: (f64, f64),
    numerics: Option<&[crate::pide::CbVwapRollingResetNumerics]>,
    work: &mut [u64; 2],
) -> Result<VwapPanelBasisReport, CcbError> {
    with_pide_work(
        work,
        [u64::MAX; 2],
        prepared.config.max_total_work as u64,
        "VWAP panel basis work",
        || attribute_vwap_reset_panel_basis_inner(prepared, fit, debt_oas_bracket, numerics),
    )
}
fn attribute_vwap_reset_panel_basis_inner(
    prepared: &PreparedVwapResetPanel<'_>,
    fit: &VwapPanelFitReport,
    debt_oas_bracket: (f64, f64),
    numerics: Option<&[crate::pide::CbVwapRollingResetNumerics]>,
) -> Result<VwapPanelBasisReport, CcbError> {
    let (lo, hi) = debt_oas_bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(invalid("invalid debt OAS bracket"));
    }
    let names = [
        VwapPanelBasisWedge::ImmediateExchangeOptionality,
        VwapPanelBasisWedge::VwapResetConvexity,
        VwapPanelBasisWedge::ShareholderApproval,
        VwapPanelBasisWedge::IssuerCallCap,
        VwapPanelBasisWedge::DeliveryLagFrozenSegregation,
        VwapPanelBasisWedge::LiquidityOas,
    ];
    let mut rows = Vec::new();
    for (row_index, row) in prepared.rows.iter().enumerate() {
        validate_row_binding(row)?;
        let VwapPanelInstrument::Reset {
            problem,
            prepared: row_prepared,
        } = row.instrument
        else {
            continue;
        };
        let (stage_values, debt_equivalent_oas) =
            shifted_reset_inputs(problem, &fit.fitted_x, row.loadings, |base| {
                let mut stage_values = [0.0; 7];
                for (stage, value) in stage_values.iter_mut().enumerate() {
                    let contract = stage_contract(base.contract, stage);
                    let fixings = stage_fixings(base.fixings, stage);
                    let delivery = if stage < 5 {
                        let mut delivery = *base.delivery;
                        delivery.adjust_elected_shares_for_corporate_actions = false;
                        delivery
                    } else {
                        *base.delivery
                    };
                    let mut spreads = base.spreads;
                    if stage < 5 {
                        spreads.pending_borrow_shift = 0.0;
                    }
                    if stage < 6 {
                        spreads.liquidity_oas = 0.0;
                    }
                    let stage_problem = CbVwapRollingResetProblem {
                        contract: &contract,
                        market: base.market,
                        jumps: base.jumps,
                        delivery: &delivery,
                        clauses: problem.clauses,
                        spreads,
                        future_sessions: problem.future_sessions,
                        fixings: &fixings,
                    };
                    let stage_prepared;
                    let compatible = if let Some(numerics) = numerics {
                        stage_prepared = crate::pide::prepare_cb_vwap_rolling_reset(
                            &stage_problem,
                            &numerics[row_index],
                        )?;
                        &stage_prepared
                    } else {
                        validate_cb_vwap_rolling_reset_binding(&stage_problem, row_prepared)
                            .map_err(|_| {
                                CcbError::UnsupportedClause(
                                    "basis stage changes bound inputs; supply stage numerics"
                                        .into(),
                                )
                            })?;
                        row_prepared
                    };
                    validate_cb_vwap_rolling_reset_binding(&stage_problem, compatible)?;
                    let report = price_cb_vwap_rolling_reset_with_tangents(
                        &stage_problem,
                        compatible,
                        &CbVwapRollingResetTangentRequest { parameters: &[] },
                    )?;
                    *value = report.dirty_value;
                }
                let mut debt_equivalent_oas = [0.0; 7];
                for (k, stage) in stage_values.iter().copied().enumerate() {
                    let f_lo =
                        debt_reference_value(base.contract, base.market, lo, debt_oas_bracket)?
                            - stage;
                    let f_hi =
                        debt_reference_value(base.contract, base.market, hi, debt_oas_bracket)?
                            - stage;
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
                                debt_reference_value(
                                    base.contract,
                                    base.market,
                                    z,
                                    debt_oas_bracket,
                                )
                                .unwrap_or(f64::NAN)
                                    - stage
                            },
                            lo,
                            hi,
                            1.0e-13,
                            128,
                        )
                        .map_err(|_| invalid("debt-equivalent OAS inversion failed"))?
                    };
                }
                Ok((stage_values, debt_equivalent_oas))
            })?;
        let mut dirty_wedges = [EbRollingPanelTwofold::default(); 6];
        for k in 0..6 {
            dirty_wedges[k] = two_diff(stage_values[k + 1], stage_values[k]);
        }
        let mut oas_wedges = [EbRollingPanelTwofold::default(); 6];
        for k in 0..6 {
            oas_wedges[k] = two_diff(debt_equivalent_oas[k + 1], debt_equivalent_oas[k]);
        }
        let dirty_excess_over_floor = two_diff(stage_values[6], stage_values[0]);
        let price_identity_residual =
            twofold_residual(sum_twofolds(&dirty_wedges), dirty_excess_over_floor);
        let spread_identity_residual = twofold_residual(
            sum_twofolds(&oas_wedges),
            two_diff(debt_equivalent_oas[6], debt_equivalent_oas[0]),
        );
        if !price_identity_residual.is_finite()
            || !spread_identity_residual.is_finite()
            || price_identity_residual.abs() >= 1.0e-13
            || spread_identity_residual.abs() >= 1.0e-13
        {
            return Err(invalid("VWAP panel basis telescoping precision"));
        }
        rows.push(VwapPanelBasisAttribution {
            row_index,
            dirty_stage_values: stage_values,
            wedge_names: names,
            dirty_wedges,
            dirty_excess_over_floor,
            debt_equivalent_oas,
            oas_wedges,
            price_identity_residual,
            spread_identity_residual,
        });
    }
    Ok(VwapPanelBasisReport {
        calibration: fit.clone(),
        rows,
    })
}
