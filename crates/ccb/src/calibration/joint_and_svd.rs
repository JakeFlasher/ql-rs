use super::bond_halt_queue_panel;
use super::core_lm::{
    CalibrationQuote, CbCalibrationObjective, JointEvaluation, OasShiftMode, QuoteConvention,
    apply_oas_shift, assemble_normal_equations, calibration_base_volatility,
    calibration_pricing_request, contractual_quote, quote_with_slope, validate_joint_quote,
};
use super::delivery_panel::{DeliveryDerivativeStatus, delivery_fit_error};
use crate::afv::{
    AfvPdeConfig, price_afv_pde_with_ift_from_origin, price_afv_pde_with_solve_count,
};
use crate::analytics::parity_per_100;
use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
use crate::pide::{
    CcbJumpModel, JumpAfvPideConfig, JumpRiskParameter, PreparedJumpGeometry,
    price_prepared_jump_core,
};
use crate::resolve::ResolvedConvertibleBond;
use crate::risk::cash_to_per_100;
use crate::risk::{CbModel, try_price_cb};
use ql_ad::ScaledJetCoeff;
use serde::{Deserialize, Serialize};

/// One instrument/market observation; quote_scale is in the quote's native units.
#[derive(Clone, Copy, Debug)]
pub struct CbPanelObservationRow<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub quote: CalibrationQuote,
    pub quote_scale: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPanelCalibrationConfig {
    pub model: CbModel,
    pub prior_weight: f64,
    pub prior_oas_shift: f64,
    pub prior_vol_shift: f64,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub tolerance: f64,
}

impl Default for CbPanelCalibrationConfig {
    fn default() -> Self {
        Self {
            model: CbModel::default(),
            prior_weight: 0.0,
            prior_oas_shift: 0.0,
            prior_vol_shift: 0.0,
            huber_delta: None,
            max_iterations: 60,
            tolerance: 1e-9,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPanelCalibrationReport {
    pub oas_shift: f64,
    pub volatility_shift: f64,
    pub converged: bool,
    pub iterations: usize,
    pub data_jacobian_rank: usize,
    pub condition_number: f64,
    pub repriced_quotes: Vec<f64>,
    pub standardized_residuals: Vec<f64>,
    /// Derivatives with respect to native (not standardized) quote targets.
    pub quote_sensitivities_doas_dy: Vec<f64>,
    pub quote_sensitivities_dvol_dy: Vec<f64>,
    /// AFV-model primal solves, including fallback and residual-Hessian work.
    #[serde(default)]
    pub pde_solves: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CbCalibrationHessian {
    GaussNewton,
    /// Difference smooth residual Jacobians and assemble exact loss curvature.
    /// At a Huber kink use the saturated-side (zero) quote curvature.
    #[default]
    FiniteDifference,
}

/// Panel residual Jacobian. Automatic uses analytic AFV tangents where supported.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CbPanelJacobian {
    #[default]
    Automatic,
    FiniteDifference,
}

/// Fit shared credit-only OAS/hazard and additive volatility-level shifts.
/// Minimize sum(weight * Huber((model - target) / quote_scale)) plus
/// prior_weight / 2 * ||shift - prior||². Data rank excludes the prior.
pub fn calibrate_cb_panel_joint(
    rows: &[CbPanelObservationRow<'_>],
    config: &CbPanelCalibrationConfig,
) -> Result<CbPanelCalibrationReport, CbPricingError> {
    calibrate_cb_panel_joint_with_hessian(rows, config, CbCalibrationHessian::FiniteDifference)
}

// Implied-barrier activation currently has no differentiated IFT branch.
pub(super) fn analytic_afv_compatible(
    contract: &ResolvedConvertibleBond,
    config: &AfvPdeConfig,
) -> bool {
    contract.state.outstanding_principal > 0.0
        && contract.event_grid.times.last().is_some_and(|t| *t > 0.0)
        && (config.future_trigger_mode
            != crate::state::FutureTriggerMode::ImpliedBarrierApproximation
            || !contract.event_book.events.iter().any(|event| {
                matches!(
                    event.kind,
                    crate::events::EventKind::IssuerCall {
                        trigger: Some(_),
                        ..
                    } | crate::events::EventKind::HolderPut {
                        trigger: Some(_),
                        ..
                    } | crate::events::EventKind::Reset {
                        trigger: Some(_),
                        ..
                    }
                )
            }))
}

pub fn calibrate_cb_panel_joint_with_hessian(
    rows: &[CbPanelObservationRow<'_>],
    config: &CbPanelCalibrationConfig,
    hessian: CbCalibrationHessian,
) -> Result<CbPanelCalibrationReport, CbPricingError> {
    calibrate_cb_panel_joint_with_derivatives(rows, config, CbPanelJacobian::Automatic, hessian)
}

/// Select derivatives without changing the panel objective, quote units or solver.
pub fn calibrate_cb_panel_joint_with_derivatives(
    rows: &[CbPanelObservationRow<'_>],
    config: &CbPanelCalibrationConfig,
    jacobian: CbPanelJacobian,
    hessian: CbCalibrationHessian,
) -> Result<CbPanelCalibrationReport, CbPricingError> {
    if rows.is_empty()
        || !config.prior_weight.is_finite()
        || config.prior_weight < 0.0
        || !config.prior_oas_shift.is_finite()
        || !config.prior_vol_shift.is_finite()
        || config
            .huber_delta
            .is_some_and(|d| !d.is_finite() || d <= 0.0)
        || config.max_iterations == 0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "invalid panel calibration inputs".into(),
        ));
    }
    let mut lower = [f64::NEG_INFINITY; 2];
    for row in rows {
        validate_joint_quote(&row.quote, &CbCalibrationObjective::default())?;
        row.market.validate()?;
        let face = row.contract.spec.spec.face_per_unit;
        let parity = parity_per_100(row.contract.state.conversion_ratio, face, row.market.spot);
        if !face.is_finite() || face <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "face_per_unit must be finite and positive".into(),
            ));
        }
        if !parity.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        if !row.quote_scale.is_finite() || row.quote_scale <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "quote_scale must be finite and positive".into(),
            ));
        }
        let min_hazard = row.market.credit_curve.as_ref().map_or(0.0, |c| {
            c.hazard_rates.iter().copied().fold(f64::INFINITY, f64::min)
        });
        lower[0] = lower[0].max(-min_hazard);
        lower[1] = lower[1].max(-calibration_base_volatility(row.market)?);
    }
    let request = calibration_pricing_request(config.model);
    let mut weights = rows.iter().map(|r| r.quote.weight).collect::<Vec<_>>();
    let normalization = normalize_joint_weights(&mut weights, config.prior_weight)?;
    let analytic_config = match config.model {
        CbModel::AfvPde(afv)
            if jacobian == CbPanelJacobian::Automatic
                && rows
                    .iter()
                    .all(|row| analytic_afv_compatible(row.contract, &afv)) =>
        {
            Some(afv)
        }
        _ => None,
    };
    let pde_solves = std::cell::Cell::new(0usize);
    let evaluate = |p: [f64; 2]| -> Result<JointEvaluation, CbPricingError> {
        let mut values = Vec::with_capacity(rows.len());
        let mut residuals = Vec::with_capacity(rows.len());
        let mut jacobian = analytic_config.map(|_| Vec::with_capacity(rows.len()));
        let mut solved: Vec<(usize, f64, Option<[f64; 2]>)> = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            let market = apply_oas_shift(row.market, p[0], OasShiftMode::CreditOnly)
                .with_parallel_vol_shift(p[1])?;
            let previous = solved.iter().find(|(i, _, _)| {
                rows[*i].contract == row.contract && rows[*i].market == row.market
            });
            let (price, derivatives) = if let Some((_, price, derivatives)) = previous {
                (*price, *derivatives)
            } else {
                // Even OAS-only rows validate the contract/market pairing.
                let result = if let Some(afv) = analytic_config {
                    let (ift, _, count) = price_afv_pde_with_ift_from_origin(
                        row.contract,
                        &market,
                        row.market,
                        &afv,
                        &request.diagnostics,
                    )?;
                    pde_solves.set(pde_solves.get() + count);
                    (
                        ift.pde_result.total_price,
                        Some([ift.omicron_credit, ift.vega]),
                    )
                } else if let CbModel::AfvPde(afv) = config.model {
                    let (result, count) = price_afv_pde_with_solve_count(
                        row.contract,
                        &market,
                        &afv,
                        &request.diagnostics,
                    )?;
                    pde_solves.set(pde_solves.get() + count);
                    (result.total_price, None)
                } else {
                    (
                        try_price_cb(row.contract, &market, &request)?.model_price,
                        None,
                    )
                };
                solved.push((index, result.0, result.1));
                result
            };
            // Preserve report-level overflow checks even for native OAS rows.
            let face = row.contract.spec.spec.face_per_unit;
            let parity = parity_per_100(row.contract.state.conversion_ratio, face, market.spot);
            if !(cash_to_per_100(row.contract, price) - parity).is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            let (value, slope) = quote_with_slope(
                row.contract,
                &market,
                price,
                row.quote.convention,
                p[0],
                jacobian.is_some(),
            )?;
            if let (Some(jacobian), Some(derivatives)) = (&mut jacobian, derivatives) {
                let derivative = if row.quote.convention == QuoteConvention::Oas {
                    [row.quote_scale.recip(), 0.0]
                } else {
                    derivatives.map(|d| {
                        bond_halt_queue_panel::panel_jacobian(d, slope, 1.0, row.quote_scale)
                    })
                };
                jacobian.push(derivative);
            }
            values.push(value);
            residuals.push(standardized_difference(
                value,
                row.quote.target,
                row.quote_scale,
            ));
        }
        if jacobian.is_none()
            && rows
                .iter()
                .all(|row| row.quote.convention == QuoteConvention::Oas)
        {
            jacobian = Some(
                rows.iter()
                    .map(|row| [row.quote_scale.recip(), 0.0])
                    .collect(),
            );
        }
        joint_evaluation(values, residuals, &weights, config.huber_delta, jacobian)
    };
    let settings = JointFitSettings {
        bounds: [(lower[0], f64::INFINITY), (lower[1], f64::INFINITY)],
        prior: [config.prior_oas_shift, config.prior_vol_shift],
        prior_weight: config.prior_weight / normalization,
        max_iterations: config.max_iterations,
        tolerance: config.tolerance,
    };
    let fit = solve_joint_lm(&evaluate, settings.prior, &settings)?;
    let [quote_sensitivities_doas_dy, quote_sensitivities_dvol_dy] = joint_quote_sensitivities(
        &evaluate,
        &fit,
        &settings,
        hessian,
        &rows
            .iter()
            .map(|r| r.quote_scale.recip())
            .collect::<Vec<_>>(),
    )?;
    Ok(CbPanelCalibrationReport {
        oas_shift: fit.parameters[0],
        volatility_shift: fit.parameters[1],
        converged: fit.converged,
        iterations: fit.iterations,
        data_jacobian_rank: fit.rank,
        condition_number: fit.condition_number,
        repriced_quotes: fit.evaluation.model_prices,
        standardized_residuals: fit.evaluation.residuals,
        quote_sensitivities_doas_dy,
        quote_sensitivities_dvol_dy,
        pde_solves: pde_solves.get(),
    })
}

pub(super) struct JointFitSettings {
    pub(super) bounds: [(f64, f64); 2],
    pub(super) prior: [f64; 2],
    pub(super) prior_weight: f64,
    pub(super) max_iterations: usize,
    pub(super) tolerance: f64,
}

pub(super) struct JointFit {
    pub(super) parameters: [f64; 2],
    pub(super) evaluation: JointEvaluation,
    pub(super) jacobian: Vec<[f64; 2]>,
    pub(super) iterations: usize,
    pub(super) converged: bool,
    pub(super) rank: usize,
    pub(super) condition_number: f64,
}

// Sort scalar contributions, not observations: reports retain caller order,
// while every reduction and therefore every solver decision is order invariant.
pub(super) fn ordered_sum(values: impl Iterator<Item = f64>) -> f64 {
    bond_halt_queue_panel::stable_sum(values).unwrap_or(f64::NAN)
}

/// Ordered robust loss used by every joint calibration evaluator.  Keeping the
/// tail expression in one place is important: IRLS may use a saturated score,
/// but acceptance must compare the actual Huber objective rather than its
/// quadratic surrogate.
pub(crate) fn huber_loss(residual: f64, delta: f64) -> f64 {
    if residual.abs() <= delta {
        0.5 * residual * residual
    } else {
        delta * (residual.abs() - 0.5 * delta)
    }
}

pub(super) fn standardized_difference(value: f64, target: f64, scale: f64) -> f64 {
    let diff = value - target;
    if diff.is_finite() {
        diff / scale
    } else {
        value / scale - target / scale
    }
}

// A large residual or lane weight need not make the weighted objective large.
pub(super) fn weighted_huber_loss(r: f64, delta: f64, weight: f64, lane: f64) -> f64 {
    let w = weight * lane;
    let loss = huber_loss(r, delta);
    if w.is_normal() && loss.is_normal() {
        return w * loss;
    }
    let scale = ql_ad::ScaledJetCoeff::from_f64(weight) * lane;
    if r.abs() <= delta {
        (scale * 0.5 * r * r).to_f64()
    } else {
        (scale * delta * (r.abs() - 0.5 * delta)).to_f64()
    }
}

pub(crate) fn prior_loss(value: f64, center: f64, precision: f64, scale: f64) -> f64 {
    if precision == 0.0 {
        return 0.0;
    }
    let r = standardized_difference(value, center, scale);
    let loss = 0.5 * precision * r.powi(2);
    if loss.is_normal() {
        loss
    } else {
        weighted_huber_loss(r, f64::INFINITY, precision, 1.0)
    }
}

/// Commutative branch ordering.  A row may have several requested lanes and
/// the order in which the engine returns them must not decide the diagnostic.
pub(crate) fn merge_delivery_status(
    left: DeliveryDerivativeStatus,
    right: DeliveryDerivativeStatus,
) -> DeliveryDerivativeStatus {
    fn rank(status: DeliveryDerivativeStatus) -> u8 {
        match status {
            DeliveryDerivativeStatus::SmoothBranch => 0,
            DeliveryDerivativeStatus::InterpolationKnot => 1,
            DeliveryDerivativeStatus::ExerciseTie => 2,
            DeliveryDerivativeStatus::ParameterBoundary => 3,
            DeliveryDerivativeStatus::NumericalDomainBoundary => 4,
        }
    }
    if rank(right) > rank(left) {
        right
    } else {
        left
    }
}

// Scale all terms of the objective together. A common change in quotation
// weights must leave both the minimizer and the stationarity test invariant.
pub(super) fn normalize_joint_weights(
    weights: &mut [f64],
    prior: f64,
) -> Result<f64, CbPricingError> {
    let scale = weights.iter().copied().fold(prior, f64::max);
    if !scale.is_finite() || scale <= 0.0 || (prior > 0.0 && prior / scale == 0.0) {
        return Err(CbPricingError::NonFiniteResult);
    }
    for w in weights {
        *w /= scale;
        if !w.is_finite() || *w <= 0.0 {
            return Err(CbPricingError::NonFiniteResult);
        }
    }
    Ok(scale)
}

pub(super) fn joint_evaluation(
    model_prices: Vec<f64>,
    residuals: Vec<f64>,
    base_weights: &[f64],
    huber: Option<f64>,
    jacobian: Option<Vec<[f64; 2]>>,
) -> Result<JointEvaluation, CbPricingError> {
    let mut weights = Vec::with_capacity(residuals.len());
    let mut curvature_weights = Vec::with_capacity(residuals.len());
    let weighted_objective = ordered_sum(residuals.iter().zip(base_weights).map(|(&r, &w)| {
        let outside = huber.is_some_and(|d| r.abs() > d);
        weights.push(if outside {
            bond_halt_queue_panel::panel_jacobian(w, huber.unwrap_or(0.0), 1.0, r.abs())
        } else {
            w
        });
        // At the Huber kink use the saturated-side curvature (zero): the
        // ordinary two-sided IFT derivative is not defined there.
        let kink = huber.is_some_and(|d| r.abs() == d);
        curvature_weights.push(if outside || kink { 0.0 } else { w });
        weighted_huber_loss(r, huber.unwrap_or(f64::INFINITY), w, 1.0)
    }));
    if !weighted_objective.is_finite()
        || jacobian
            .as_ref()
            .is_some_and(|j| j.iter().flatten().any(|d| !d.is_finite()))
        || model_prices
            .iter()
            .chain(&residuals)
            .chain(&weights)
            .any(|v| !v.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(JointEvaluation {
        jacobian,
        model_prices,
        residuals,
        weights,
        curvature_weights,
        weighted_objective,
    })
}

fn joint_jacobian(
    evaluate: &impl Fn([f64; 2]) -> Result<JointEvaluation, CbPricingError>,
    p: [f64; 2],
    evaluation: &JointEvaluation,
    settings: &JointFitSettings,
) -> Result<Vec<[f64; 2]>, CbPricingError> {
    if let Some(jacobian) = &evaluation.jacobian {
        return Ok(jacobian.clone());
    }
    let mut jacobian = vec![[0.0; 2]; evaluation.residuals.len()];
    for k in 0..2 {
        let step = 1e-5 * (1.0 + p[k].abs());
        let mut up = p;
        let mut down = p;
        up[k] = (p[k] + step).min(settings.bounds[k].1);
        down[k] = (p[k] - step).max(settings.bounds[k].0);
        let high = evaluate(up)?;
        let low = evaluate(down)?;
        for (i, row) in jacobian.iter_mut().enumerate() {
            row[k] = (high.residuals[i] - low.residuals[i]) / (up[k] - down[k]);
        }
    }
    if jacobian.iter().flatten().any(|v| !v.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(jacobian)
}

/// Weighted Q-by-2 QR followed by a scaled 2-by-2 SVD. The small singular
/// value comes from det(R)/sigma_max, avoiding subtraction of Gram eigenvalues.
pub(super) fn jacobian_spectrum(jacobian: &[[f64; 2]], weights: &[f64]) -> (usize, f64) {
    let mut rows = jacobian
        .iter()
        .zip(weights)
        .map(|(r, w)| [r[0] * w.sqrt(), r[1] * w.sqrt()])
        .collect::<Vec<_>>();
    rows.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let scale = rows.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return (0, f64::INFINITY);
    }
    let (mut a, mut b, mut c) = (0.0_f64, 0.0_f64, 0.0_f64);
    for row in rows {
        let x = row[0] / scale;
        let y = row[1] / scale;
        let norm = a.hypot(x);
        let (cos, sin) = if norm > 0.0 {
            (a / norm, x / norm)
        } else {
            (1.0, 0.0)
        };
        let tail = -sin * b + cos * y;
        b = cos * b + sin * y;
        a = norm;
        c = c.hypot(tail);
    }
    let trace = a * a + b * b + c * c;
    let largest = (0.5 * (trace + (a * a + b * b - c * c).hypot(2.0 * b * c))).sqrt();
    let smallest = if largest > 0.0 {
        (a * c).abs() / largest
    } else {
        0.0
    };
    let rank = usize::from(largest > 0.0) + usize::from(smallest > 1e-7 * largest);
    let condition = if rank == 2 && smallest > 1e-14 * largest {
        largest / smallest
    } else {
        f64::INFINITY
    };
    (rank, condition)
}

pub(super) fn underidentified(rank: usize) -> CbPricingError {
    CbPricingError::InvalidRequest(format!(
        "underidentified joint calibration: data_jacobian_rank={rank}; require independent observations (e.g. CB + OAS) or a positive panel prior_weight"
    ))
}

fn joint_normal(
    e: &JointEvaluation,
    j: &[[f64; 2]],
    p: [f64; 2],
    s: &JointFitSettings,
) -> ([f64; 3], [f64; 2]) {
    let (a, b, c, g0, g1) = assemble_normal_equations(j, &e.weights, &e.residuals);
    (
        [a + s.prior_weight, b, c + s.prior_weight],
        [
            g0 + s.prior_weight * (p[0] - s.prior[0]),
            g1 + s.prior_weight * (p[1] - s.prior[1]),
        ],
    )
}

fn bound_active(p: [f64; 2], g: [f64; 2], s: &JointFitSettings) -> [bool; 2] {
    std::array::from_fn(|k| {
        (p[k] <= s.bounds[k].0 && g[k] >= 0.0) || (p[k] >= s.bounds[k].1 && g[k] <= 0.0)
    })
}

pub(super) fn solve_two(h: [f64; 3], rhs: [f64; 2], active: [bool; 2]) -> Option<[f64; 2]> {
    let [a, b, c] = h;
    let result = match active {
        [true, true] => [0.0, 0.0],
        [true, false] if c > 0.0 => [0.0, rhs[1] / c],
        [false, true] if a > 0.0 => [rhs[0] / a, 0.0],
        [false, false] => {
            if a <= 0.0 || c <= 0.0 {
                return None;
            }
            let ac = a * c;
            let det = ac - b * b;
            let x = c * rhs[0] - b * rhs[1];
            let y = a * rhs[1] - b * rhs[0];
            if det.is_normal() && det > 1e-8 * ac && x.is_normal() && y.is_normal() {
                [x / det, y / det]
            } else {
                let [a, b, c] = h.map(ScaledJetCoeff::from_f64);
                let det = a * c - b * b;
                if det.hi <= 0.0 {
                    return None;
                }
                [
                    ((c * rhs[0] - b * rhs[1]) / det).to_f64(),
                    ((a * rhs[1] - b * rhs[0]) / det).to_f64(),
                ]
            }
        }
        _ => return None,
    };
    result.iter().all(|v| v.is_finite()).then_some(result)
}

pub(super) fn solve_joint_lm(
    evaluate: &impl Fn([f64; 2]) -> Result<JointEvaluation, CbPricingError>,
    initial: [f64; 2],
    settings: &JointFitSettings,
) -> Result<JointFit, CbPricingError> {
    let clamp = |p: [f64; 2]| {
        // Materialize both coordinates: the pinned LLVM 23 release optimizer
        // otherwise loses a lane across the residual/Jacobian call sequence.
        std::hint::black_box(std::array::from_fn(|k| {
            p[k].clamp(settings.bounds[k].0, settings.bounds[k].1)
        }))
    };
    let objective = |e: &JointEvaluation, p: [f64; 2]| {
        e.weighted_objective
            + prior_loss(p[0], settings.prior[0], settings.prior_weight, 1.0)
            + prior_loss(p[1], settings.prior[1], settings.prior_weight, 1.0)
    };
    let mut p = clamp(initial);
    let mut evaluation = evaluate(p)?;
    let mut damping = 1e-3;
    let mut converged = false;
    let mut iterations = 0;
    for iteration in 0..settings.max_iterations {
        let jacobian = joint_jacobian(evaluate, p, &evaluation, settings)?;
        let (rank, _) = jacobian_spectrum(&jacobian, &evaluation.weights);
        if rank < 2 && settings.prior_weight == 0.0 {
            return Err(underidentified(rank));
        }
        let (h, g) = joint_normal(&evaluation, &jacobian, p, settings);
        let active = bound_active(p, g, settings);
        let gradient = (0..2)
            .map(|k| {
                if active[k] {
                    0.0
                } else {
                    g[k].abs() / h[2 * k].sqrt().max(1e-12)
                }
            })
            .fold(0.0, f64::max);
        if gradient <= settings.tolerance {
            converged = true;
            break;
        }
        // Huber's saturated score has zero local curvature. IRLS weights
        // overstate that curvature and can stall when opposite outliers cancel.
        let (a, b, c, _, _) = assemble_normal_equations(
            &jacobian,
            &evaluation.curvature_weights,
            &evaluation.residuals,
        );
        let curvature = [a + settings.prior_weight, b, c + settings.prior_weight];
        let damped = [
            curvature[0] + damping * h[0].max(1e-6),
            curvature[1],
            curvature[2] + damping * h[2].max(1e-6),
        ];
        iterations = iteration + 1;
        if let Some(step) = solve_two(damped, [-g[0], -g[1]], active) {
            let trial_p = clamp([p[0] + step[0], p[1] + step[1]]);
            let trial = evaluate(trial_p);
            if let Err(e @ CbPricingError::ResourceLimit(_)) = &trial {
                return Err(e.clone());
            }
            if let Ok(trial) = trial {
                let trial_objective = objective(&trial, trial_p);
                let current_objective = objective(&evaluation, p);
                let improves = if trial_objective == current_objective {
                    // A final Newton correction can improve stationarity even
                    // when the objective decrease is below one floating ULP.
                    let trial_j = joint_jacobian(evaluate, trial_p, &trial, settings)?;
                    let (trial_h, trial_g) = joint_normal(&trial, &trial_j, trial_p, settings);
                    let trial_active = bound_active(trial_p, trial_g, settings);
                    (0..2)
                        .map(|k| {
                            if trial_active[k] {
                                0.0
                            } else {
                                trial_g[k].abs() / trial_h[2 * k].sqrt().max(1e-12)
                            }
                        })
                        .fold(0.0, f64::max)
                        < gradient
                } else {
                    trial_objective < current_objective
                };
                if improves {
                    p = trial_p;
                    evaluation = trial;
                    damping = (damping * 0.2).max(1e-12);
                    continue;
                }
            }
        }
        damping *= 5.0;
        if damping > 1e12 {
            break;
        }
    }
    // Never return residuals from a different parameter pair or frozen anchor.
    let evaluation = evaluate(p)?;
    let jacobian = joint_jacobian(evaluate, p, &evaluation, settings)?;
    let (rank, condition_number) = jacobian_spectrum(&jacobian, &evaluation.weights);
    if rank < 2 && settings.prior_weight == 0.0 {
        return Err(underidentified(rank));
    }
    let (h, g) = joint_normal(&evaluation, &jacobian, p, settings);
    let active = bound_active(p, g, settings);
    converged |=
        (0..2).all(|k| active[k] || g[k].abs() <= settings.tolerance * h[2 * k].sqrt().max(1e-12));
    Ok(JointFit {
        parameters: p,
        evaluation,
        jacobian,
        iterations,
        converged,
        rank,
        condition_number,
    })
}

pub(super) fn joint_quote_sensitivities(
    evaluate: &impl Fn([f64; 2]) -> Result<JointEvaluation, CbPricingError>,
    fit: &JointFit,
    settings: &JointFitSettings,
    mode: CbCalibrationHessian,
    quote_scales_inverse: &[f64],
) -> Result<[Vec<f64>; 2], CbPricingError> {
    let p = fit.parameters;
    let e = &fit.evaluation;
    let j = &fit.jacobian;
    // Use the constrained branch at a bound, including zero-gradient fits.
    let active =
        std::array::from_fn(|k| p[k] <= settings.bounds[k].0 || p[k] >= settings.bounds[k].1);
    let (a, b, c, _, _) = assemble_normal_equations(j, &e.curvature_weights, &e.residuals);
    let mut h = [a + settings.prior_weight, b, c + settings.prior_weight];
    if mode == CbCalibrationHessian::FiniteDifference
        && e.residuals
            .iter()
            .any(|r| r.abs() > settings.tolerance.max(1e-7))
    {
        let mut columns = [[0.0; 2]; 2];
        for k in 0..2 {
            if active[k] {
                continue;
            }
            let step = 1e-4 * (1.0 + p[k].abs());
            let mut up = p;
            let mut down = p;
            up[k] = (p[k] + step).min(settings.bounds[k].1);
            down[k] = (p[k] - step).max(settings.bounds[k].0);
            let high = evaluate(up)?;
            let low = evaluate(down)?;
            let high_j = joint_jacobian(evaluate, up, &high, settings)?;
            let low_j = joint_jacobian(evaluate, down, &low, settings)?;
            for i in 0..2 {
                // Differentiate the smooth residual Jacobian, not the Huber
                // gradient: its stencil may cross a different loss regime.
                columns[k][i] = ordered_sum((0..j.len()).map(|row| {
                    e.weights[row] * e.residuals[row] * (high_j[row][i] - low_j[row][i])
                        / (up[k] - down[k])
                }));
            }
        }
        if !active[0] {
            h[0] += columns[0][0];
        }
        if !active[1] {
            h[2] += columns[1][1];
        }
        if !active[0] && !active[1] {
            h[1] += 0.5 * (columns[0][1] + columns[1][0]);
        }
    }
    let mut result = [Vec::with_capacity(j.len()), Vec::with_capacity(j.len())];
    for (i, row) in j.iter().enumerate() {
        let w = e.curvature_weights[i] * quote_scales_inverse[i];
        let sensitivity = solve_two(h, [w * row[0], w * row[1]], active).ok_or_else(|| {
            CbPricingError::Solver("singular calibration sensitivity Hessian".into())
        })?;
        result[0].push(sensitivity[0]);
        result[1].push(sensitivity[1]);
    }
    Ok(result)
}

/// Physical coordinates: flat volatility/recovery and jump-law levels; rate,
/// borrow and hazard coordinates are additive annual shifts of the row market.
#[derive(Clone, Copy, Debug)]
pub struct JumpOasReference {
    pub model: CcbJumpModel,
    pub shift_mode: OasShiftMode,
    pub bracket: (f64, f64),
}

#[derive(Clone, Debug)]
pub struct JumpAfvCalibrationConfig {
    pub initial_model: CcbJumpModel,
    pub parameters: Vec<JumpRiskParameter>,
    pub initial_values: Vec<f64>,
    pub bounds: Vec<(f64, f64)>,
    pub scales: Vec<f64>,
    pub prior_center: Vec<f64>,
    /// Diagonal precision in scaled physical coordinates; never adds data rank.
    pub prior_precision: Vec<f64>,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub objective_tolerance: f64,
    pub rank_tolerance: f64,
    pub initial_damping: f64,
    pub pide: JumpAfvPideConfig,
    pub validate_refinement: bool,
    pub oas_reference: Option<JumpOasReference>,
}
impl Default for JumpAfvCalibrationConfig {
    fn default() -> Self {
        Self {
            initial_model: CcbJumpModel::Merton {
                lambda: 0.1,
                mu_j: -0.1,
                sigma_j: 0.2,
            },
            parameters: vec![JumpRiskParameter::JumpIntensity],
            initial_values: vec![0.1],
            bounds: vec![(0.0, 2.0)],
            scales: vec![1.0],
            prior_center: vec![0.1],
            prior_precision: vec![0.0],
            huber_delta: None,
            max_iterations: 60,
            gradient_tolerance: 1e-8,
            objective_tolerance: 1e-12,
            rank_tolerance: 1e-8,
            initial_damping: 1e-3,
            pide: JumpAfvPideConfig::default(),
            validate_refinement: false,
            oas_reference: None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpCalibrationTermination {
    ProjectedGradient,
    IterationLimit,
    NoDescent,
}
#[derive(Clone, Debug)]
pub struct JumpAfvCalibrationReport {
    pub fitted_model: CcbJumpModel,
    pub parameters: Vec<JumpRiskParameter>,
    pub physical_values: Vec<f64>,
    pub repriced_quotes: Vec<f64>,
    pub standardized_residuals: Vec<f64>,
    pub cash_components: Vec<f64>,
    /// Native quote and cash derivatives, in caller row/parameter order.
    pub quote_jacobian: Vec<Vec<f64>>,
    pub cash_jacobian: Vec<Vec<f64>>,
    /// Adaptive public-map validation is separate from the prepared fit objective.
    pub adaptive_validation_prices: Vec<f64>,
    pub data_jacobian_rank: usize,
    pub condition_number: f64,
    pub active_bounds: Vec<bool>,
    pub prior_used: bool,
    pub active_set_kink: bool,
    pub termination: JumpCalibrationTermination,
    pub converged: bool,
    pub iterations: usize,
    pub weighted_objective: f64,
    pub primal_solves: usize,
    pub validation_solves: usize,
    pub refinement_price_changes: Vec<f64>,
}
fn jump_fit_invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}

pub(super) fn jump_fit_market(
    model: CcbJumpModel,
    market: &ConvertibleMarketSnapshot,
    parameters: &[JumpRiskParameter],
    values: &[f64],
) -> Result<(CcbJumpModel, ConvertibleMarketSnapshot), CbPricingError> {
    let mut model = model;
    let mut market = market.clone();
    for (&p, &x) in parameters.iter().zip(values) {
        match p {
            JumpRiskParameter::FlatVolatility => {
                market
                    .equity_surface
                    .as_mut()
                    .ok_or_else(|| jump_fit_invalid("missing calibration volatility"))?
                    .flat_volatility = x
            }
            JumpRiskParameter::ParallelRate => {
                for (&t, d) in market
                    .discount_curve
                    .times
                    .iter()
                    .zip(&mut market.discount_curve.discounts)
                {
                    *d *= (-x * t).exp();
                }
            }
            JumpRiskParameter::DiscountPillar(i) => {
                let t = *market
                    .discount_curve
                    .times
                    .get(i)
                    .ok_or_else(|| jump_fit_invalid("discount pillar out of range"))?;
                *market
                    .discount_curve
                    .discounts
                    .get_mut(i)
                    .ok_or_else(|| jump_fit_invalid("discount pillar out of range"))? *=
                    (-x * t).exp();
            }
            JumpRiskParameter::ParallelHazard => {
                if market
                    .credit_curve
                    .as_ref()
                    .is_some_and(|c| c.hazard_rates.iter().any(|h| h + x < 0.0))
                    || (market.credit_curve.is_none() && x < 0.0)
                {
                    return Err(jump_fit_invalid("negative calibration hazard"));
                }
                market = apply_oas_shift(&market, x, OasShiftMode::CreditOnly);
            }
            JumpRiskParameter::HazardPillar(i) => {
                let h = market
                    .credit_curve
                    .as_mut()
                    .and_then(|c| c.hazard_rates.get_mut(i))
                    .ok_or_else(|| jump_fit_invalid("hazard pillar out of range"))?;
                *h += x;
                if *h < 0.0 {
                    return Err(jump_fit_invalid("negative calibration hazard pillar"));
                }
            }
            JumpRiskParameter::ParallelBorrow => {
                if let Some(c) = &mut market.borrow_curve {
                    for y in &mut c.values {
                        *y += x;
                    }
                } else {
                    market.borrow_curve = Some(crate::market::CurveSnapshot {
                        times: vec![1.0],
                        values: vec![x],
                        extrapolation: crate::market::CurveExtrapolation::FlatForward,
                    });
                }
            }
            JumpRiskParameter::Recovery => market.credit_recovery = Some(x),
            JumpRiskParameter::JumpIntensity => match &mut model {
                CcbJumpModel::Merton { lambda, .. } | CcbJumpModel::Kou { lambda, .. } => {
                    *lambda = x
                }
            },
            JumpRiskParameter::MertonMean => match &mut model {
                CcbJumpModel::Merton { mu_j, .. } => *mu_j = x,
                _ => return Err(jump_fit_invalid("Merton coordinate on Kou law")),
            },
            JumpRiskParameter::MertonStdDev => match &mut model {
                CcbJumpModel::Merton { sigma_j, .. } => *sigma_j = x,
                _ => return Err(jump_fit_invalid("Merton coordinate on Kou law")),
            },
            JumpRiskParameter::KouUpProbability => match &mut model {
                CcbJumpModel::Kou { p_up, .. } => *p_up = x,
                _ => return Err(jump_fit_invalid("Kou coordinate on Merton law")),
            },
            JumpRiskParameter::KouUpDecay => match &mut model {
                CcbJumpModel::Kou { eta_up, .. } => *eta_up = x,
                _ => return Err(jump_fit_invalid("Kou coordinate on Merton law")),
            },
            JumpRiskParameter::KouDownDecay => match &mut model {
                CcbJumpModel::Kou { eta_down, .. } => *eta_down = x,
                _ => return Err(jump_fit_invalid("Kou coordinate on Merton law")),
            },
        }
    }
    market.validate_for_pricing()?;
    Ok((model, market))
}

/// Deterministic one-sided Jacobi SVD; never forms the normal matrix.
pub(crate) struct DataSvd {
    pub(super) singular: Vec<f64>,
    left: Vec<Vec<f64>>,
    right: Vec<Vec<f64>>,
}
impl DataSvd {
    pub(crate) fn new(rows: &[Vec<f64>]) -> Self {
        let n = rows.first().map_or(0, Vec::len);
        let scale = rows.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
        let mut columns: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                rows.iter()
                    .map(|r| if scale > 0.0 { r[j] / scale } else { 0.0 })
                    .collect()
            })
            .collect();
        let mut right: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..n).map(|i| f64::from(i == j)).collect())
            .collect();
        for _ in 0..128 {
            let mut changed = false;
            for p in 0..n {
                for q in p + 1..n {
                    let dot =
                        |a: &[f64], b: &[f64]| ordered_sum(a.iter().zip(b).map(|(x, y)| x * y));
                    let a = dot(&columns[p], &columns[p]);
                    let b = dot(&columns[q], &columns[q]);
                    let c = dot(&columns[p], &columns[q]);
                    if c.abs() <= 8.0 * f64::EPSILON * a.sqrt() * b.sqrt() || c == 0.0 {
                        continue;
                    }
                    let zeta = (b - a) / (2.0 * c);
                    let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                    let t = if zeta == 0.0 { 1.0 } else { t };
                    let cos = 1.0 / t.hypot(1.0);
                    let sin = cos * t;
                    for i in 0..rows.len() {
                        let (x, y) = (columns[p][i], columns[q][i]);
                        columns[p][i] = cos * x - sin * y;
                        columns[q][i] = sin * x + cos * y;
                    }
                    for i in 0..n {
                        let (x, y) = (right[p][i], right[q][i]);
                        right[p][i] = cos * x - sin * y;
                        right[q][i] = sin * x + cos * y;
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let norms: Vec<f64> = columns
            .iter()
            .map(|c| {
                let mut c = c.clone();
                c.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
                c.iter().fold(0.0_f64, |a, x| a.hypot(*x))
            })
            .collect();
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]).then(i.cmp(&j)));
        Self {
            singular: order.iter().map(|&j| norms[j] * scale).collect(),
            left: order
                .iter()
                .map(|&j| {
                    columns[j]
                        .iter()
                        .map(|x| if norms[j] > 0.0 { x / norms[j] } else { 0.0 })
                        .collect()
                })
                .collect(),
            right: order.iter().map(|&j| right[j].clone()).collect(),
        }
    }
    /// Check the computed factors, not merely the Jacobi sweep count.
    pub(crate) fn checked(rows: &[Vec<f64>]) -> Result<Self, CbPricingError> {
        let n = rows.first().map_or(0, Vec::len);
        if rows
            .iter()
            .any(|r| r.len() != n || r.iter().any(|v| !v.is_finite()))
        {
            return Err(delivery_fit_error("nonfinite or ragged SVD input"));
        }
        let mut svd = Self::new(rows);
        // Roundoff-level null columns do not define normalized left vectors.
        // Retain absolute tiny matrices: the threshold is relative to sigma_max.
        let noise = 8.0 * f64::EPSILON * svd.singular.first().copied().unwrap_or(0.0);
        for sigma in &mut svd.singular {
            if *sigma <= noise {
                *sigma = 0.0;
            }
        }
        if svd
            .singular
            .iter()
            .chain(svd.left.iter().flatten())
            .chain(svd.right.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        let scale = rows.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
        let tol = 512.0 * f64::EPSILON * (rows.len() + n).max(1) as f64;
        for j in 0..n {
            for k in 0..n {
                let v = ordered_sum(svd.right[j].iter().zip(&svd.right[k]).map(|(a, b)| a * b));
                if (v - f64::from(j == k)).abs() > tol {
                    return Err(delivery_fit_error("SVD orthogonality failure"));
                }
                if svd.singular[j] > 0.0 && svd.singular[k] > 0.0 {
                    let u = ordered_sum(svd.left[j].iter().zip(&svd.left[k]).map(|(a, b)| a * b));
                    if (u - f64::from(j == k)).abs() > tol {
                        return Err(delivery_fit_error("SVD did not converge"));
                    }
                }
            }
        }
        if scale > 0.0 {
            for (i, row) in rows.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    let reconstructed = ordered_sum(
                        (0..n)
                            .map(|k| svd.left[k][i] * (svd.singular[k] / scale) * svd.right[k][j]),
                    );
                    if !reconstructed.is_finite() || (reconstructed - value / scale).abs() > tol {
                        return Err(delivery_fit_error("SVD reconstruction failure"));
                    }
                }
            }
        }
        Ok(svd)
    }
    pub(crate) fn rank(&self, tolerance: f64) -> usize {
        let largest = self.singular.first().copied().unwrap_or(0.0);
        self.singular
            .iter()
            .filter(|s| **s > tolerance * largest && **s > 0.0)
            .count()
    }
    pub(crate) fn singular_values(&self) -> &[f64] {
        &self.singular
    }
    pub(super) fn condition(&self, tolerance: f64) -> f64 {
        if self.singular.is_empty() || self.rank(tolerance) < self.singular.len() {
            f64::INFINITY
        } else {
            self.singular[0] / self.singular[self.singular.len() - 1]
        }
    }
    pub(crate) fn solve(&self, rhs: &[f64], tolerance: f64) -> Vec<f64> {
        self.solve_projection(tolerance, |u| {
            ordered_sum(u.iter().zip(rhs).map(|(u, b)| u * b))
        })
    }

    /// The projection of a unit quote shock is a single row of U.
    pub(super) fn solve_unit(&self, row: usize, tolerance: f64) -> Vec<f64> {
        self.solve_projection(tolerance, |u| u[row])
    }

    fn solve_projection(&self, tolerance: f64, projection: impl Fn(&[f64]) -> f64) -> Vec<f64> {
        let mut x = vec![0.0; self.singular.len()];
        for j in 0..self.rank(tolerance) {
            let coefficient = projection(&self.left[j]) / self.singular[j];
            for (i, value) in x.iter_mut().enumerate() {
                *value += self.right[j][i] * coefficient;
            }
        }
        x
    }
}
fn jump_data_rank(rows: &[Vec<f64>], tolerance: f64) -> Result<(usize, f64), CbPricingError> {
    let svd = DataSvd::checked(rows)?;
    Ok((svd.rank(tolerance), svd.condition(tolerance)))
}
fn jump_linear_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() < 1e-20 {
            return None;
        }
        a.swap(p, k);
        b.swap(p, k);
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            for j in k..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (b[i] - (i + 1..n).map(|j| a[i][j] * x[j]).sum::<f64>()) / a[i][i];
    }
    x.iter().all(|x| x.is_finite()).then_some(x)
}

struct JumpFitEvaluation {
    quotes: Vec<f64>,
    residuals: Vec<f64>,
    cash: Vec<f64>,
    jacobian: Vec<Vec<f64>>,
    cash_jacobian: Vec<Vec<f64>>,
    data: Vec<Vec<f64>>,
    weights: Vec<f64>,
    objective: f64,
    kink: bool,
}
fn jump_fit_evaluate(
    rows: &[CbPanelObservationRow<'_>],
    config: &JumpAfvCalibrationConfig,
    geometry: &[PreparedJumpGeometry],
    x: &[f64],
    solves: &mut usize,
) -> Result<JumpFitEvaluation, CbPricingError> {
    let mut e = JumpFitEvaluation {
        quotes: vec![],
        residuals: vec![],
        cash: vec![],
        jacobian: vec![],
        cash_jacobian: vec![],
        data: vec![],
        weights: vec![],
        objective: 0.0,
        kink: false,
    };
    let mut losses = Vec::new();
    // One prepared price and one reference inversion per distinct instrument
    // and market, even for repeats with different targets or quote units.
    struct Priced<'a> {
        row: &'a CbPanelObservationRow<'a>,
        result: crate::pide::PreparedJumpResult,
        oas: Option<(f64, f64)>,
    }
    let mut prices: Vec<Priced<'_>> = Vec::new();
    for (row, grid) in rows.iter().zip(geometry) {
        let j = if let Some(j) = prices
            .iter()
            .position(|old| old.row.contract == row.contract && old.row.market == row.market)
        {
            j
        } else {
            let (law, market) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, x)?;
            let result = price_prepared_jump_core(
                row.contract,
                &market,
                law,
                &config.pide,
                &config.parameters,
                grid,
            )?;
            *solves += result.solves;
            prices.push(Priced {
                row,
                result,
                oas: None,
            });
            prices.len() - 1
        };
        let entry = &mut prices[j];
        let r = &entry.result;
        let (q, slope) = if row.quote.convention == QuoteConvention::Oas {
            if let Some(value) = entry.oas {
                value
            } else {
                let value = jump_oas_quote(row, config, r.price, solves)?;
                entry.oas = Some(value);
                value
            }
        } else {
            contractual_quote(row.contract, r.price, row.quote.convention)?
        };
        let residual = standardized_difference(q, row.quote.target, row.quote_scale);
        let d = config.huber_delta.unwrap_or(f64::INFINITY);
        let robust = if residual.abs() > d {
            d / residual.abs()
        } else {
            1.0
        };
        losses.push(weighted_huber_loss(residual, d, row.quote.weight, 1.0));
        e.quotes.push(q);
        e.residuals.push(residual);
        e.cash.push(r.cash);
        e.kink |= r.kink;
        e.data.push(
            r.jacobian
                .iter()
                .zip(&config.scales)
                .map(|(v, s)| {
                    bond_halt_queue_panel::panel_jacobian(
                        row.quote.weight.sqrt(),
                        v * slope,
                        *s,
                        row.quote_scale,
                    )
                })
                .collect(),
        );
        e.jacobian
            .push(r.jacobian.iter().map(|v| v * slope).collect());
        e.cash_jacobian.push(r.cash_jacobian.clone());
        e.weights.push(robust);
    }
    for j in 0..x.len() {
        losses.push(prior_loss(
            x[j],
            config.prior_center[j],
            config.prior_precision[j],
            config.scales[j],
        ));
    }
    e.objective = ordered_sum(losses.into_iter());
    if !e.objective.is_finite()
        || e.residuals
            .iter()
            .chain(&e.quotes)
            .chain(&e.cash)
            .chain(e.data.iter().flatten())
            .chain(e.jacobian.iter().flatten())
            .chain(e.cash_jacobian.iter().flatten())
            .any(|x| !x.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(e)
}

// OAS is an inverse quote against an explicit, fixed reference law, never
// an alias for the fitted hazard coordinate. Reference inversions are counted.
fn jump_oas_quote(
    row: &CbPanelObservationRow<'_>,
    config: &JumpAfvCalibrationConfig,
    target: f64,
    solves: &mut usize,
) -> Result<(f64, f64), CbPricingError> {
    let reference = config.oas_reference.ok_or_else(|| {
        CbPricingError::UnsupportedClause(
            "native jump OAS quotes require a fixed reference model and shift convention".into(),
        )
    })?;
    let (lo, hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(jump_fit_invalid("invalid OAS reference bracket"));
    }
    let parameter = match reference.shift_mode {
        OasShiftMode::CreditOnly => JumpRiskParameter::ParallelHazard,
        OasShiftMode::ParallelRatesAndCredit => JumpRiskParameter::ParallelRate,
    };
    let geometry = PreparedJumpGeometry::new(
        reference.model,
        reference.model,
        calibration_base_volatility(row.market)?,
        &config.pide,
    )?;
    let mut trials = Vec::new();
    let mut eval = |shift| {
        if let Some(&(_, pair)) = trials.iter().find(|(z, _)| *z == shift) {
            return Ok(pair);
        }
        let (_, m) = jump_fit_market(reference.model, row.market, &[parameter], &[shift])?;
        let p = price_prepared_jump_core(
            row.contract,
            &m,
            reference.model,
            &config.pide,
            &[parameter],
            &geometry,
        )?;
        *solves += p.solves;
        let pair = (p.price - target, p.jacobian[0]);
        trials.push((shift, pair));
        Ok::<_, CbPricingError>(pair)
    };
    // Each price already carries its analytic slope. Latch the first pricing
    // error because NewtonSafe takes an infallible callback.
    let mut failure = None;
    let root = ql_math::newton_safe_solve(
        |z| {
            if failure.is_some() {
                return (f64::NAN, f64::NAN);
            }
            eval(z).unwrap_or_else(|e| {
                failure = Some(e);
                (f64::NAN, f64::NAN)
            })
        },
        lo,
        hi,
        1e-13,
        128,
    );
    if let Some(e) = failure {
        return Err(e);
    }
    let root = root.map_err(|e| CbPricingError::Solver(e.to_string()))?;
    let (_, slope) = eval(root)?;
    if !slope.is_finite() || slope.abs() < 1e-14 {
        return Err(CbPricingError::Solver(
            "singular native OAS reference slope".into(),
        ));
    }
    Ok((root, 1.0 / slope))
}

pub fn calibrate_jump_afv_pide(
    row: &CbPanelObservationRow<'_>,
    config: &JumpAfvCalibrationConfig,
) -> Result<JumpAfvCalibrationReport, CbPricingError> {
    calibrate_cb_jump_panel_joint(std::slice::from_ref(row), config)
}

pub fn calibrate_cb_jump_panel_joint(
    rows: &[CbPanelObservationRow<'_>],
    config: &JumpAfvCalibrationConfig,
) -> Result<JumpAfvCalibrationReport, CbPricingError> {
    if config.pide.risk.include_greeks
        && (!config.pide.risk.theta_days.is_finite()
            || config.pide.risk.theta_days <= 0.0
            || config.pide.risk.theta_days.fract() != 0.0
            || config.pide.risk.theta_days > i32::MAX as f64)
    {
        return Err(jump_fit_invalid(
            "final jump theta requires positive integral calendar days",
        ));
    }
    let n = config.parameters.len();
    if rows.is_empty()
        || n == 0
        || n > 32
        || [
            config.initial_values.len(),
            config.bounds.len(),
            config.scales.len(),
            config.prior_center.len(),
            config.prior_precision.len(),
        ]
        .iter()
        .any(|m| *m != n)
        || config.max_iterations == 0
        || config.rank_tolerance >= 1.0
        || ![
            config.gradient_tolerance,
            config.objective_tolerance,
            config.rank_tolerance,
            config.initial_damping,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.0)
        || config
            .huber_delta
            .is_some_and(|d| !d.is_finite() || d <= 0.0)
    {
        return Err(jump_fit_invalid(
            "invalid jump calibration dimensions or controls",
        ));
    }
    for j in 0..n {
        let (lo, hi) = config.bounds[j];
        let x = config.initial_values[j];
        if config.parameters[..j].contains(&config.parameters[j])
            || ![
                lo,
                hi,
                x,
                config.scales[j],
                config.prior_center[j],
                config.prior_precision[j],
            ]
            .iter()
            .all(|x| x.is_finite())
            || lo >= hi
            || x < lo
            || x > hi
            || config.scales[j] <= 0.0
            || config.prior_precision[j] < 0.0
        {
            return Err(jump_fit_invalid(
                "invalid or duplicate jump calibration coordinate",
            ));
        }
    }
    if config
        .parameters
        .contains(&JumpRiskParameter::ParallelHazard)
        && rows[0].market.credit_curve.as_ref().is_some_and(|c| {
            (0..c.hazard_rates.len()).all(|j| {
                config
                    .parameters
                    .contains(&JumpRiskParameter::HazardPillar(j))
            })
        })
    {
        return Err(jump_fit_invalid(
            "parallel hazard aliases the complete free hazard-pillar basis",
        ));
    }
    let low: Vec<_> = config.bounds.iter().map(|b| b.0).collect();
    let high: Vec<_> = config.bounds.iter().map(|b| b.1).collect();
    let mut geometry = Vec::new();
    for row in rows {
        validate_joint_quote(&row.quote, &CbCalibrationObjective::default())?;
        row.market.validate_for_pricing()?;
        if !row.quote_scale.is_finite() || row.quote_scale <= 0.0 {
            return Err(jump_fit_invalid("quote scale must be finite and positive"));
        }
        if config
            .parameters
            .iter()
            .any(|p| matches!(p, JumpRiskParameter::HazardPillar(_)))
            && row.market.credit_curve.as_ref().map(|c| &c.pillar_times)
                != rows[0]
                    .market
                    .credit_curve
                    .as_ref()
                    .map(|c| &c.pillar_times)
        {
            return Err(jump_fit_invalid(
                "hazard pillars require a common knot schema",
            ));
        }
        if config
            .parameters
            .iter()
            .any(|p| matches!(p, JumpRiskParameter::DiscountPillar(_)))
            && row.market.discount_curve.times != rows[0].market.discount_curve.times
        {
            return Err(jump_fit_invalid(
                "discount pillars require a common knot schema",
            ));
        }
        let (lo, _) = jump_fit_market(config.initial_model, row.market, &config.parameters, &low)?;
        let (hi, m) = jump_fit_market(config.initial_model, row.market, &config.parameters, &high)?;
        geometry.push(PreparedJumpGeometry::new(
            lo,
            hi,
            calibration_base_volatility(&m)?,
            &config.pide,
        )?);
    }
    let prior = config.prior_precision.iter().any(|p| *p > 0.0);
    let mut solves = 0;
    let mut x = config.initial_values.clone();
    let mut e = jump_fit_evaluate(rows, config, &geometry, &x, &mut solves)?;
    let mut damping = config.initial_damping;
    let mut termination = JumpCalibrationTermination::IterationLimit;
    let mut iterations = 0;
    for iteration in 0..config.max_iterations {
        iterations = iteration + 1;
        let (rank, _) = jump_data_rank(&e.data, config.rank_tolerance)?;
        if rank < n {
            let mut augmented = e.data.clone();
            for j in 0..n {
                let mut row = vec![0.0; n];
                row[j] = config.prior_precision[j].sqrt();
                augmented.push(row);
            }
            if !prior || jump_data_rank(&augmented, config.rank_tolerance)?.0 < n {
                return Err(CbPricingError::Solver(format!(
                    "jump data Jacobian rank {rank} < {n}; the prior must identify every remaining direction"
                )));
            }
        }
        let mut g = vec![0.0; n];
        let mut h = vec![vec![0.0; n]; n];
        for j in 0..n {
            g[j] = ordered_sum((0..rows.len()).map(|i| {
                e.weights[i] * e.data[i][j] * e.residuals[i] * rows[i].quote.weight.sqrt()
            })) + config.prior_precision[j] * (x[j] - config.prior_center[j])
                / config.scales[j];
            for k in 0..n {
                h[j][k] = ordered_sum(
                    (0..rows.len()).map(|i| e.weights[i] * e.data[i][j] * e.data[i][k]),
                );
            }
            h[j][j] += config.prior_precision[j];
        }
        if g.iter().chain(h.iter().flatten()).any(|v| !v.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        let active: Vec<_> = (0..n)
            .map(|j| {
                (x[j] <= config.bounds[j].0 && g[j] > 0.0)
                    || (x[j] >= config.bounds[j].1 && g[j] < 0.0)
            })
            .collect();
        let pg = (0..n)
            .filter(|&j| !active[j])
            .map(|j| g[j].abs())
            .fold(0.0, f64::max);
        if pg <= config.gradient_tolerance {
            termination = JumpCalibrationTermination::ProjectedGradient;
            break;
        }
        let mut accepted = false;
        for _ in 0..30 {
            let mut matrix = h.clone();
            let mut rhs: Vec<_> = g.iter().map(|g| -g).collect();
            for j in 0..n {
                matrix[j][j] += damping;
                if active[j] {
                    for k in 0..n {
                        matrix[j][k] = 0.0;
                        matrix[k][j] = 0.0;
                    }
                    matrix[j][j] = 1.0;
                    rhs[j] = 0.0;
                }
            }
            let Some(step) = jump_linear_solve(matrix, rhs) else {
                damping *= 10.0;
                continue;
            };
            let trial: Vec<_> = (0..n)
                .map(|j| {
                    (x[j] + step[j] * config.scales[j])
                        .clamp(config.bounds[j].0, config.bounds[j].1)
                })
                .collect();
            let candidate = jump_fit_evaluate(rows, config, &geometry, &trial, &mut solves)?;
            if candidate.objective < e.objective
                && e.objective - candidate.objective > config.objective_tolerance * f64::EPSILON
            {
                x = trial;
                e = candidate;
                damping = (damping * 0.3).max(1e-14);
                accepted = true;
                break;
            }
            damping *= 10.0;
        }
        if !accepted {
            termination = JumpCalibrationTermination::NoDescent;
            break;
        }
    }
    let (rank, condition) = jump_data_rank(&e.data, config.rank_tolerance)?;
    if rank < n && !prior {
        return Err(CbPricingError::Solver(
            "rank-deficient final jump fit".into(),
        ));
    }
    let mut validation_solves = 0;
    let mut changes = Vec::new();
    if config.validate_refinement {
        let mut fine = config.pide;
        let refine = |n: usize, skip| {
            n.checked_mul(2)
                .and_then(|k| k.checked_sub(skip))
                .ok_or_else(|| jump_fit_invalid("jump refinement overflow"))
        };
        fine.afv.spot_nodes = refine(fine.afv.spot_nodes, 1)?;
        fine.afv.time_steps = refine(fine.afv.time_steps, 0)?;
        fine.jump_nodes = refine(fine.jump_nodes, 1)?;
        for (i, row) in rows.iter().enumerate() {
            let (law, m) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, &x)?;
            let (lo, _) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, &low)?;
            let (hi, upper) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, &high)?;
            let g = PreparedJumpGeometry::new(lo, hi, calibration_base_volatility(&upper)?, &fine)?;
            let r = price_prepared_jump_core(row.contract, &m, law, &fine, &config.parameters, &g)?;
            let base = price_prepared_jump_core(
                row.contract,
                &m,
                law,
                &config.pide,
                &config.parameters,
                &geometry[i],
            )?;
            validation_solves += r.solves + base.solves;
            changes.push(r.price - base.price);
        }
    }
    let mut adaptive_validation_prices = Vec::new();
    if config.pide.diagnostics.include_convergence || config.pide.risk.include_greeks {
        for row in rows {
            let (model, market) =
                jump_fit_market(config.initial_model, row.market, &config.parameters, &x)?;
            let result = crate::pide::price_jump_diffusion_afv_pide_with_tangents(
                row.contract,
                &market,
                model,
                &config.pide,
                &crate::pide::JumpTangentRequest {
                    parameters: &config.parameters,
                    include_spatial_greeks: config.pide.risk.include_greeks,
                    theta_days: config
                        .pide
                        .risk
                        .include_greeks
                        .then_some(config.pide.risk.theta_days as u32),
                },
            )?;
            validation_solves += result.primal_rollbacks;
            adaptive_validation_prices.push(result.valuation.valuation.model_price);
        }
    }
    let fitted_model =
        jump_fit_market(config.initial_model, rows[0].market, &config.parameters, &x)?.0;
    Ok(JumpAfvCalibrationReport {
        fitted_model,
        parameters: config.parameters.clone(),
        active_bounds: (0..n)
            .map(|j| x[j] == config.bounds[j].0 || x[j] == config.bounds[j].1)
            .collect(),
        physical_values: x,
        repriced_quotes: e.quotes,
        standardized_residuals: e.residuals,
        cash_components: e.cash,
        quote_jacobian: e.jacobian,
        cash_jacobian: e.cash_jacobian,
        adaptive_validation_prices,
        data_jacobian_rank: rank,
        condition_number: condition,
        prior_used: prior,
        active_set_kink: e.kink,
        termination,
        converged: termination == JumpCalibrationTermination::ProjectedGradient,
        iterations,
        weighted_objective: e.objective,
        primal_solves: solves + validation_solves,
        validation_solves,
        refinement_price_changes: changes,
    })
}

impl DataSvd {
    /// Derivative of the fixed-rank minimum-norm least-squares solution. The
    /// residual and nullspace terms matter for moving regression designs.
    pub(crate) fn differentiate(
        &self,
        rows: &[Vec<f64>],
        rhs: &[f64],
        drows: &[Vec<f64>],
        drhs: &[f64],
        tolerance: f64,
    ) -> Vec<f64> {
        let c = self.solve(rhs, tolerance);
        let rank = self.rank(tolerance);
        let n = c.len();
        let residual: Vec<_> = rows
            .iter()
            .zip(rhs)
            .map(|(b, y)| y - b.iter().zip(&c).map(|(x, c)| x * c).sum::<f64>())
            .collect();
        let dy: Vec<_> = drows
            .iter()
            .zip(drhs)
            .map(|(b, y)| y - b.iter().zip(&c).map(|(x, c)| x * c).sum::<f64>())
            .collect();
        let mut dc = self.solve(&dy, tolerance);
        let g: Vec<f64> = (0..n)
            .map(|j| drows.iter().zip(&residual).map(|(b, r)| b[j] * r).sum())
            .collect();
        let mut dual = vec![0.0; rows.len()];
        for k in 0..rank {
            let vg = self.right[k]
                .iter()
                .zip(&g)
                .map(|(v, g)| v * g)
                .sum::<f64>()
                / self.singular[k].powi(2);
            let vc = self.right[k]
                .iter()
                .zip(&c)
                .map(|(v, c)| v * c)
                .sum::<f64>()
                / self.singular[k];
            for j in 0..n {
                dc[j] += self.right[k][j] * vg;
            }
            for (u, l) in dual.iter_mut().zip(&self.left[k]) {
                *u += l * vc;
            }
        }
        let null: Vec<f64> = (0..n)
            .map(|j| drows.iter().zip(&dual).map(|(b, u)| b[j] * u).sum())
            .collect();
        for right in self.right.iter().skip(rank) {
            let v = right.iter().zip(&null).map(|(v, n)| v * n).sum::<f64>();
            for j in 0..n {
                dc[j] += right[j] * v;
            }
        }
        dc
    }
}

impl DataSvd {
    pub(crate) fn rank_changes(&self, drows: &[Vec<f64>], tolerance: f64) -> bool {
        let rank = self.rank(tolerance);
        let scale = drows.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
        if scale == 0.0 {
            return false;
        }
        for v in &self.right[rank..] {
            let mut image: Vec<f64> = drows
                .iter()
                .map(|r| r.iter().zip(v).map(|(x, v)| x * v).sum())
                .collect();
            for u in &self.left[..rank] {
                let projection = image.iter().zip(u).map(|(a, b)| a * b).sum::<f64>();
                for (a, b) in image.iter_mut().zip(u) {
                    *a -= projection * b;
                }
            }
            if image.iter().fold(0.0_f64, |a, b| a.hypot(*b))
                > 1e-8 * scale * (drows.len() as f64).sqrt()
            {
                return true;
            }
        }
        false
    }
}
