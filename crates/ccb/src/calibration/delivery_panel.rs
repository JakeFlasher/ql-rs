use super::core_lm::{
    CalibrationQuote, CbCalibrationObjective, QuoteConvention, model_quote_value,
    validate_joint_quote,
};
use super::hybrid_ah_panel::CbHybridDeliveryCalibrationConfig;
use super::joint_and_svd::{
    DataSvd, JumpCalibrationTermination, huber_loss, ordered_sum, prior_loss,
};
use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
pub use crate::pide::DeliverySpreads;
use crate::pide::{
    CcbJumpModel, ConversionDeliveryPolicy, DeliveryClauseConfig, DeliveryDirection,
    JumpAfvPideConfig, JumpRiskParameter, PendingDefaultSettlement, PreparedJumpGeometry,
    ResolvedConversionDelivery, prepared_delivery_value,
};
use crate::resolve::ResolvedConvertibleBond;
use ql_credit::SurvivalProbabilityCurve;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryFitParameter {
    Market(JumpRiskParameter),
    PendingRecovery,
    DeliveryBorrow,
    LiquidityOas,
}
impl DeliveryFitParameter {
    fn direction(self) -> DeliveryDirection {
        match self {
            Self::Market(p) => DeliveryDirection::Market(p),
            Self::PendingRecovery => DeliveryDirection::PendingRecovery,
            Self::DeliveryBorrow => DeliveryDirection::PendingBorrowShift,
            Self::LiquidityOas => DeliveryDirection::LiquidityOas,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct DeliveryParameterLoading {
    pub column: usize,
    pub parameter: DeliveryFitParameter,
    pub coefficient: f64,
}
#[derive(Clone, Copy, Debug)]
pub enum DeliveryPanelClaim<'a> {
    LiveConvertible,
    FrozenDelivery(&'a ResolvedConversionDelivery),
}
#[derive(Clone, Copy, Debug)]
pub enum DeliveryFitQuote {
    Bond {
        quote: CalibrationQuote,
        scale: f64,
    },
    CashPerPosition {
        target: f64,
        weight: f64,
        scale: f64,
    },
}
impl DeliveryFitQuote {
    pub(super) fn data(self) -> (f64, f64, f64) {
        match self {
            Self::Bond { quote, scale } => (quote.target, quote.weight, scale),
            Self::CashPerPosition {
                target,
                weight,
                scale,
            } => (target, weight, scale),
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct DeliveryOasReference<'a> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub jumps: Option<CcbJumpModel>,
    pub spreads: DeliverySpreads,
    pub bracket: (f64, f64),
}
#[derive(Clone, Copy, Debug)]
pub struct CbDeliveryPanelRow<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub jumps: Option<CcbJumpModel>,
    pub delivery: &'a ConversionDeliveryPolicy,
    pub clauses: &'a DeliveryClauseConfig,
    pub claim: DeliveryPanelClaim<'a>,
    pub quote: DeliveryFitQuote,
    pub spreads: DeliverySpreads,
    pub loadings: &'a [DeliveryParameterLoading],
    pub oas_reference: Option<DeliveryOasReference<'a>>,
}
#[derive(Clone, Debug)]
pub struct CbDeliveryCalibrationConfig {
    pub initial_shifts: Vec<f64>,
    pub bounds: Vec<(f64, f64)>,
    pub scales: Vec<f64>,
    pub prior_center: Vec<f64>,
    pub prior_precision: Vec<f64>,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub rank_tolerance: f64,
    pub initial_damping: f64,
    pub pide: JumpAfvPideConfig,
    pub validate_refinement: bool,
}
impl Default for CbDeliveryCalibrationConfig {
    fn default() -> Self {
        Self {
            initial_shifts: vec![0.0],
            bounds: vec![(-0.2, 0.5)],
            scales: vec![1.0],
            prior_center: vec![0.0],
            prior_precision: vec![0.0],
            huber_delta: None,
            max_iterations: 60,
            gradient_tolerance: 1e-8,
            step_tolerance: 1e-12,
            rank_tolerance: 1e-8,
            initial_damping: 1e-3,
            pide: JumpAfvPideConfig::default(),
            validate_refinement: false,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryDerivativeStatus {
    SmoothBranch,
    ExerciseTie,
    InterpolationKnot,
    ParameterBoundary,
    NumericalDomainBoundary,
}
#[derive(Clone, Debug)]
pub struct CbDeliveryCalibrationReport {
    pub fitted_shifts: Vec<f64>,
    pub model_quotes: Vec<f64>,
    pub standardized_residuals: Vec<f64>,
    pub cash_components: Vec<f64>,
    pub quote_jacobian: Vec<Vec<f64>>,
    pub cash_jacobian: Vec<Vec<f64>>,
    pub data_singular_values: Vec<f64>,
    pub effective_rank: usize,
    pub identifiable: bool,
    pub condition_number: f64,
    pub active_bounds: Vec<bool>,
    pub prior_used: bool,
    pub branch_status: Vec<DeliveryDerivativeStatus>,
    pub projected_gradient_inf_norm: f64,
    pub weighted_objective: f64,
    pub termination: JumpCalibrationTermination,
    pub converged: bool,
    pub iterations: usize,
    pub primal_rollbacks: usize,
    pub transport_steps: usize,
    pub validation_rollbacks: usize,
    pub refinement_quote_changes: Vec<f64>,
}
/// Classical square-fit IFT in the same weighted/scaled coordinates as rank.
pub(super) fn delivery_quote_inverse(
    fit: &CbDeliveryCalibrationReport,
    quotes: &[DeliveryFitQuote],
    cfg: &CbHybridDeliveryCalibrationConfig,
    exact_tolerance: f64,
) -> Option<Vec<Vec<f64>>> {
    let n = cfg.scales.len();
    let free_count = cfg
        .bounds
        .iter()
        .filter(|(lower, upper)| lower < upper)
        .count();
    if n == 0
        || quotes.len() != n
        || free_count != n
        || !fit.converged
        || !fit.identifiable
        || fit.prior_used
        || cfg.huber_delta.is_some()
        || fit.active_bounds.iter().any(|b| *b)
        || fit
            .branch_status
            .iter()
            .any(|s| *s != DeliveryDerivativeStatus::SmoothBranch)
        || fit
            .model_quotes
            .iter()
            .zip(quotes)
            .any(|(v, q)| (v - q.data().0).abs() > exact_tolerance)
        || fit
            .standardized_residuals
            .iter()
            .any(|r| !r.is_finite() || r.abs() > 1e-8)
    {
        return None;
    }
    let weights: Vec<_> = quotes
        .iter()
        .map(|q| q.data().1.sqrt() / q.data().2)
        .collect();
    let a: Vec<Vec<_>> = fit
        .quote_jacobian
        .iter()
        .zip(&weights)
        .map(|(row, w)| {
            row.iter()
                .zip(&cfg.scales)
                .map(|(j, d)| w * j * d)
                .collect()
        })
        .collect();
    if a.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let svd = DataSvd::new(&a);
    if svd.rank(cfg.rank_tolerance) != n {
        return None;
    }
    let mut inverse = vec![];
    for k in 0..n {
        let mut rhs = vec![0.0; n];
        rhs[k] = weights[k];
        let mut y = svd.solve(&rhs, cfg.rank_tolerance);
        // Residual correction retains the scaled factorization and improves
        // quote-risk accuracy for moderately conditioned exact fits.
        for _ in 0..2 {
            let residual: Vec<_> = a
                .iter()
                .zip(&rhs)
                .map(|(row, b)| b - ordered_sum(row.iter().zip(&y).map(|(a, y)| a * y)))
                .collect();
            let correction = svd.solve(&residual, cfg.rank_tolerance);
            for (v, d) in y.iter_mut().zip(correction) {
                *v += d;
            }
        }
        let residual = a
            .iter()
            .zip(&rhs)
            .map(|(row, b)| (ordered_sum(row.iter().zip(&y).map(|(a, y)| a * y)) - b).abs())
            .fold(0.0, f64::max)
            / weights[k].abs().max(1.0);
        let g: Vec<_> = y.iter().zip(&cfg.scales).map(|(y, d)| y * d).collect();
        if residual > 1e-11 || !residual.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return None;
        }
        inverse.push(g);
    }
    Some(inverse)
}

pub(super) fn delivery_fit_error(s: &str) -> CbPricingError {
    CbPricingError::InvalidInput(s.into())
}
pub(super) fn zero_jump() -> CcbJumpModel {
    CcbJumpModel::Merton {
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    }
}

// Aggregate every primitive before validating: cancelling pillar/parallel shifts
// must not depend on loading order.
pub(super) fn delivery_trial(
    row: &CbDeliveryPanelRow<'_>,
    x: &[f64],
) -> Result<
    (
        ConvertibleMarketSnapshot,
        CcbJumpModel,
        ConversionDeliveryPolicy,
        DeliverySpreads,
    ),
    CbPricingError,
> {
    delivery_trial_checked(row, x, true)
}
pub(super) fn delivery_trial_checked(
    row: &CbDeliveryPanelRow<'_>,
    x: &[f64],
    validate: bool,
) -> Result<
    (
        ConvertibleMarketSnapshot,
        CcbJumpModel,
        ConversionDeliveryPolicy,
        DeliverySpreads,
    ),
    CbPricingError,
> {
    let mut m = row.market.clone();
    let mut law = row.jumps.unwrap_or_else(zero_jump);
    let mut policy = *row.delivery;
    let mut spreads = row.spreads;
    let mut shifts: Vec<(DeliveryFitParameter, f64)> = Vec::new();
    for l in row.loadings {
        let value = l.coefficient * x[l.column];
        if let Some((_, sum)) = shifts.iter_mut().find(|(p, _)| *p == l.parameter) {
            *sum += value;
        } else {
            shifts.push((l.parameter, value));
        }
    }
    if shifts.iter().any(|(p, _)| {
        matches!(
            p,
            DeliveryFitParameter::Market(JumpRiskParameter::ParallelHazard)
        )
    }) && m.credit_curve.is_none()
    {
        m.credit_curve = Some(
            SurvivalProbabilityCurve::try_new(m.valuation_date, vec![1.0], vec![0.0])
                .map_err(|e| delivery_fit_error(&format!("invalid hazard curve: {e}")))?,
        );
    }
    for (p, v) in shifts {
        match p {
            DeliveryFitParameter::LiquidityOas => spreads.liquidity_oas += v,
            DeliveryFitParameter::DeliveryBorrow => spreads.pending_borrow_shift += v,
            DeliveryFitParameter::PendingRecovery => match &mut policy.default_settlement {
                PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => *r += v,
                _ => {
                    return Err(delivery_fit_error(
                        "pending recovery loading requires cash recovery",
                    ));
                }
            },
            DeliveryFitParameter::Market(p) => match p {
                JumpRiskParameter::FlatVolatility => {
                    m.equity_surface
                        .as_mut()
                        .ok_or_else(|| delivery_fit_error("missing volatility"))?
                        .flat_volatility += v
                }
                JumpRiskParameter::ParallelRate => {
                    for (t, d) in m
                        .discount_curve
                        .times
                        .iter()
                        .zip(&mut m.discount_curve.discounts)
                    {
                        *d *= (-v * t).exp();
                    }
                }
                JumpRiskParameter::DiscountPillar(i) => {
                    let t = *m
                        .discount_curve
                        .times
                        .get(i)
                        .ok_or_else(|| delivery_fit_error("discount pillar out of range"))?;
                    m.discount_curve.discounts[i] *= (-v * t).exp();
                }
                JumpRiskParameter::ParallelHazard => {
                    for h in &mut m.credit_curve.as_mut().unwrap().hazard_rates {
                        *h += v;
                    }
                }
                JumpRiskParameter::HazardPillar(i) => {
                    *m.credit_curve
                        .as_mut()
                        .and_then(|c| c.hazard_rates.get_mut(i))
                        .ok_or_else(|| delivery_fit_error("hazard pillar out of range"))? += v
                }
                JumpRiskParameter::ParallelBorrow => {
                    let c = m.borrow_curve.get_or_insert(crate::market::CurveSnapshot {
                        times: vec![1.0],
                        values: vec![0.0],
                        extrapolation: crate::market::CurveExtrapolation::FlatForward,
                    });
                    for b in &mut c.values {
                        *b += v;
                    }
                }
                JumpRiskParameter::Recovery => {
                    m.credit_recovery = Some(
                        m.credit_recovery
                            .unwrap_or(row.contract.spec.spec.default_terms.recovery_rate)
                            + v,
                    )
                }
                JumpRiskParameter::JumpIntensity => match &mut law {
                    CcbJumpModel::Merton { lambda, .. } | CcbJumpModel::Kou { lambda, .. } => {
                        *lambda += v
                    }
                },
                JumpRiskParameter::MertonMean => match &mut law {
                    CcbJumpModel::Merton { mu_j, .. } => *mu_j += v,
                    _ => return Err(delivery_fit_error("Merton loading on Kou law")),
                },
                JumpRiskParameter::MertonStdDev => match &mut law {
                    CcbJumpModel::Merton { sigma_j, .. } => *sigma_j += v,
                    _ => return Err(delivery_fit_error("Merton loading on Kou law")),
                },
                JumpRiskParameter::KouUpProbability => match &mut law {
                    CcbJumpModel::Kou { p_up, .. } => *p_up += v,
                    _ => return Err(delivery_fit_error("Kou loading on Merton law")),
                },
                JumpRiskParameter::KouUpDecay => match &mut law {
                    CcbJumpModel::Kou { eta_up, .. } => *eta_up += v,
                    _ => return Err(delivery_fit_error("Kou loading on Merton law")),
                },
                JumpRiskParameter::KouDownDecay => match &mut law {
                    CcbJumpModel::Kou { eta_down, .. } => *eta_down += v,
                    _ => return Err(delivery_fit_error("Kou loading on Merton law")),
                },
            },
        }
    }
    if validate {
        m.validate()?;
        if !spreads.liquidity_oas.is_finite()
            || !spreads.pending_borrow_shift.is_finite()
            || matches!(policy.default_settlement, PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) if !r.is_finite() || !(0.0..=1.0).contains(&r))
        {
            return Err(delivery_fit_error("delivery trial leaves financial domain"));
        }
    }
    Ok((m, law, policy, spreads))
}

pub(super) fn delivery_geometry(
    row: &CbDeliveryPanelRow<'_>,
    cfg: &CbDeliveryCalibrationConfig,
) -> Result<PreparedJumpGeometry, CbPricingError> {
    // Coordinate extrema include coupled loadings, with a common frozen support
    // for every live, notice and post-maturity pending rollback.
    let mut low = row.jumps.unwrap_or_else(zero_jump);
    let mut high = low;
    let mut sigma = row
        .market
        .equity_surface
        .ok_or_else(|| delivery_fit_error("missing volatility"))?
        .flat_volatility;
    let mut primitives = Vec::new();
    for l in row.loadings {
        if !primitives.contains(&l.parameter) {
            primitives.push(l.parameter);
        }
    }
    let mut physical = primitives.clone();
    if primitives.contains(&DeliveryFitParameter::Market(
        JumpRiskParameter::ParallelHazard,
    )) {
        let count = row
            .market
            .credit_curve
            .as_ref()
            .map_or(1, |c| c.hazard_rates.len());
        physical.extend(
            (0..count).map(|i| DeliveryFitParameter::Market(JumpRiskParameter::HazardPillar(i))),
        );
    }
    if primitives.contains(&DeliveryFitParameter::Market(
        JumpRiskParameter::ParallelRate,
    )) {
        physical.extend(
            (0..row.market.discount_curve.times.len())
                .map(|i| DeliveryFitParameter::Market(JumpRiskParameter::DiscountPillar(i))),
        );
    }
    for p in physical {
        // Check extrema of each physical input under the complete loading map,
        // including cancellation of parallel and pillar shifts.
        for upper in [false, true] {
            let point: Vec<_> = (0..cfg.bounds.len())
                .map(|j| {
                    let coefficient: f64 = row
                        .loadings
                        .iter()
                        .filter(|l| {
                            l.column == j
                                && (l.parameter == p
                                    || matches!(
                                        (p, l.parameter),
                                        (
                                            DeliveryFitParameter::Market(
                                                JumpRiskParameter::HazardPillar(_)
                                            ),
                                            DeliveryFitParameter::Market(
                                                JumpRiskParameter::ParallelHazard
                                            )
                                        ) | (
                                            DeliveryFitParameter::Market(
                                                JumpRiskParameter::DiscountPillar(_)
                                            ),
                                            DeliveryFitParameter::Market(
                                                JumpRiskParameter::ParallelRate
                                            )
                                        )
                                    ))
                        })
                        .map(|l| l.coefficient)
                        .sum();
                    if (coefficient >= 0.0) == upper {
                        cfg.bounds[j].1
                    } else {
                        cfg.bounds[j].0
                    }
                })
                .collect();
            delivery_trial(row, &point)?;
        }
    }
    for p in primitives {
        let mut min = vec![0.0; cfg.bounds.len()];
        let mut max = min.clone();
        for j in 0..min.len() {
            let coefficient: f64 = row
                .loadings
                .iter()
                .filter(|l| l.column == j && l.parameter == p)
                .map(|l| l.coefficient)
                .sum();
            min[j] = if coefficient >= 0.0 {
                cfg.bounds[j].0
            } else {
                cfg.bounds[j].1
            };
            max[j] = if coefficient >= 0.0 {
                cfg.bounds[j].1
            } else {
                cfg.bounds[j].0
            };
        }
        let only: Vec<_> = row
            .loadings
            .iter()
            .copied()
            .filter(|l| l.parameter == p)
            .collect();
        let restricted = CbDeliveryPanelRow {
            loadings: &only,
            ..*row
        };
        // Primitive extrema also validate physical domains and moment existence.
        let (lo_m, lo, _, _) = delivery_trial_checked(&restricted, &min, false)?;
        let (hi_m, hi, _, _) = delivery_trial_checked(&restricted, &max, false)?;
        if p == DeliveryFitParameter::Market(JumpRiskParameter::FlatVolatility) {
            sigma = hi_m
                .equity_surface
                .unwrap()
                .flat_volatility
                .max(lo_m.equity_surface.unwrap().flat_volatility);
        }
        match (&mut low, &mut high, lo, hi, p) {
            (
                CcbJumpModel::Merton {
                    lambda: l,
                    mu_j: m,
                    sigma_j: s,
                },
                CcbJumpModel::Merton {
                    lambda: h,
                    mu_j: n,
                    sigma_j: t,
                },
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
                DeliveryFitParameter::Market(p),
            ) => match p {
                JumpRiskParameter::JumpIntensity => {
                    *l = a;
                    *h = d;
                }
                JumpRiskParameter::MertonMean => {
                    *m = b;
                    *n = e;
                }
                JumpRiskParameter::MertonStdDev => {
                    *s = c;
                    *t = f;
                }
                _ => {}
            },
            (
                CcbJumpModel::Kou {
                    lambda: l,
                    p_up: p,
                    eta_up: u,
                    eta_down: d,
                },
                CcbJumpModel::Kou {
                    lambda: h,
                    p_up: q,
                    eta_up: v,
                    eta_down: e,
                },
                CcbJumpModel::Kou {
                    lambda: a,
                    p_up: b,
                    eta_up: c,
                    eta_down: f,
                },
                CcbJumpModel::Kou {
                    lambda: g,
                    p_up: i,
                    eta_up: j,
                    eta_down: k,
                },
                DeliveryFitParameter::Market(r),
            ) => match r {
                JumpRiskParameter::JumpIntensity => {
                    *l = a;
                    *h = g;
                }
                JumpRiskParameter::KouUpProbability => {
                    *p = b;
                    *q = i;
                }
                JumpRiskParameter::KouUpDecay => {
                    *u = c;
                    *v = j;
                }
                JumpRiskParameter::KouDownDecay => {
                    *d = f;
                    *e = k;
                }
                _ => {}
            },
            _ => {}
        }
    }
    PreparedJumpGeometry::new(low, high, sigma, &cfg.pide)
}

pub(super) fn delivery_native_quote(
    row: &CbDeliveryPanelRow<'_>,
    cfg: &CbDeliveryCalibrationConfig,
    price: f64,
    work: &mut [usize; 2],
) -> Result<(f64, f64), CbPricingError> {
    let DeliveryFitQuote::Bond { quote, .. } = row.quote else {
        return Ok((price, 1.0));
    };
    if quote.convention != QuoteConvention::Oas {
        let q = model_quote_value(row.contract, price, quote.convention);
        let slope = if quote.convention == QuoteConvention::Yield {
            let gross = 1.0 + q;
            let duration = ordered_sum(
                row.contract
                    .event_book
                    .events
                    .iter()
                    .filter(|e| {
                        e.date > row.contract.valuation_date
                            && matches!(
                                e.kind,
                                crate::events::EventKind::Coupon
                                    | crate::events::EventKind::Redemption
                            )
                    })
                    .map(|e| {
                        let t = (e.date - row.contract.valuation_date) as f64 / 365.0;
                        t * e.cash_amount * (-t * gross.ln()).exp()
                    }),
            );
            -gross / duration
        } else {
            100.0 / row.contract.spec.spec.face_per_unit
        };
        if !q.is_finite() || !slope.is_finite() {
            return Err(delivery_fit_error("undefined delivery native quote"));
        }
        return Ok((q, slope));
    }
    let reference = row
        .oas_reference
        .ok_or_else(|| delivery_fit_error("OAS quote needs immutable delivery reference"))?;
    let (mut lo, mut hi) = reference.bracket;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(delivery_fit_error("invalid delivery OAS bracket"));
    }
    let model = reference.jumps.unwrap_or_else(zero_jump);
    let sigma = reference
        .market
        .equity_surface
        .ok_or_else(|| delivery_fit_error("missing reference volatility"))?
        .flat_volatility;
    let geometry = PreparedJumpGeometry::new(model, model, sigma, &cfg.pide)?;
    let mut value_at = |z| {
        let r = prepared_delivery_value(
            row.contract,
            reference.market,
            reference.jumps,
            &cfg.pide,
            row.delivery,
            row.clauses,
            None,
            &[],
            DeliverySpreads {
                liquidity_oas: reference.spreads.liquidity_oas + z,
                ..reference.spreads
            },
            &geometry,
        )?;
        work[0] += r.rollbacks;
        work[1] += r.steps;
        Ok::<_, CbPricingError>(r.price - price)
    };
    let mut left = value_at(lo)?;
    let right = value_at(hi)?;
    if left * right > 0.0 {
        return Err(delivery_fit_error("delivery OAS root is not bracketed"));
    }
    for _ in 0..80 {
        let mid = (lo + hi) * 0.5;
        let f = value_at(mid)?;
        if f.abs() <= 1e-11 * (1.0 + price.abs()) || hi - lo <= 1e-13 {
            let r = prepared_delivery_value(
                row.contract,
                reference.market,
                reference.jumps,
                &cfg.pide,
                row.delivery,
                row.clauses,
                None,
                &[DeliveryDirection::LiquidityOas],
                DeliverySpreads {
                    liquidity_oas: reference.spreads.liquidity_oas + mid,
                    ..reference.spreads
                },
                &geometry,
            )?;
            work[0] += r.rollbacks;
            work[1] += r.steps;
            let slope = r.jacobian.first().copied().unwrap_or(f64::NAN);
            if !slope.is_finite() || slope.abs() < 1e-12 {
                return Err(delivery_fit_error("singular delivery OAS reference slope"));
            }
            return Ok((mid, 1.0 / slope));
        }
        if f.signum() == left.signum() {
            lo = mid;
            left = f;
        } else {
            hi = mid;
        }
    }
    Err(CbPricingError::Solver(
        "delivery OAS reference exhausted bracket iterations".into(),
    ))
}

pub(super) struct DeliveryEvaluation {
    pub(super) quotes: Vec<f64>,
    pub(super) residuals: Vec<f64>,
    pub(super) cash: Vec<f64>,
    pub(super) jac: Vec<Vec<f64>>,
    pub(super) cash_jac: Vec<Vec<f64>>,
    pub(super) data: Vec<Vec<f64>>,
    pub(super) robust: Vec<f64>,
    pub(super) status: Vec<DeliveryDerivativeStatus>,
    pub(super) objective: f64,
}
fn delivery_evaluate(
    rows: &[CbDeliveryPanelRow<'_>],
    cfg: &CbDeliveryCalibrationConfig,
    geometry: &[PreparedJumpGeometry],
    x: &[f64],
    work: &mut [usize; 2],
) -> Result<DeliveryEvaluation, CbPricingError> {
    let n = x.len();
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
    let mut losses = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let (m, law, policy, spreads) = delivery_trial(row, x)?;
        let mut parameters = Vec::new();
        for l in row.loadings {
            let p = l.parameter.direction();
            if !parameters.contains(&p) {
                parameters.push(p);
            }
        }
        let claim = match row.claim {
            DeliveryPanelClaim::LiveConvertible => None,
            DeliveryPanelClaim::FrozenDelivery(c) => Some(c),
        };
        let r = prepared_delivery_value(
            row.contract,
            &m,
            Some(law),
            &cfg.pide,
            &policy,
            row.clauses,
            claim,
            &parameters,
            spreads,
            &geometry[i],
        )?;
        work[0] += r.rollbacks;
        work[1] += r.steps;
        let (quote, slope) = delivery_native_quote(row, cfg, r.price, work)?;
        let (target, weight, scale) = row.quote.data();
        let residual = (quote - target) / scale;
        let mut jac = vec![0.0; n];
        let mut cash_jac = jac.clone();
        for l in row.loadings {
            let k = parameters
                .iter()
                .position(|p| *p == l.parameter.direction())
                .unwrap();
            jac[l.column] += slope * r.jacobian[k] * l.coefficient;
            cash_jac[l.column] += r.cash_jacobian[k] * l.coefficient;
        }
        let delta = cfg.huber_delta.unwrap_or(f64::INFINITY);
        let robust = if residual.abs() > delta {
            delta / residual.abs()
        } else {
            1.0
        };
        losses.push(weight * huber_loss(residual, delta));
        e.data.push(
            jac.iter()
                .zip(&cfg.scales)
                .map(|(j, a)| weight.sqrt() * j * a / scale)
                .collect(),
        );
        e.quotes.push(quote);
        e.residuals.push(residual);
        e.cash.push(r.cash);
        e.jac.push(jac);
        e.cash_jac.push(cash_jac);
        e.robust.push(robust);
        e.status.push(r.status);
    }
    losses.extend((0..n).map(|j| {
        prior_loss(
            x[j],
            cfg.prior_center[j],
            cfg.prior_precision[j],
            cfg.scales[j],
        )
    }));
    e.objective = ordered_sum(losses.into_iter());
    if !e.objective.is_finite() || e.data.iter().flatten().any(|x| !x.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(e)
}

pub fn calibrate_cb_delivery_clause_panel_joint(
    rows: &[CbDeliveryPanelRow<'_>],
    cfg: &CbDeliveryCalibrationConfig,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    let n = cfg.initial_shifts.len();
    validate_delivery_fit_config(&rows.iter().map(|r| r.quote).collect::<Vec<_>>(), cfg)?;
    for row in rows {
        let (target, weight, scale) = row.quote.data();
        if !target.is_finite()
            || !weight.is_finite()
            || weight < 0.0
            || !scale.is_finite()
            || scale <= 0.0
            || row
                .loadings
                .iter()
                .any(|l| l.column >= n || !l.coefficient.is_finite())
            || matches!(
                (row.claim, row.quote),
                (
                    DeliveryPanelClaim::FrozenDelivery(_),
                    DeliveryFitQuote::Bond { .. }
                )
            )
        {
            return Err(delivery_fit_error(
                "invalid delivery row, loading or quote units",
            ));
        }
        if let DeliveryFitQuote::Bond { quote, .. } = row.quote {
            validate_joint_quote(&quote, &CbCalibrationObjective::default())?;
        }
    }
    if !rows.iter().any(|r| r.quote.data().1 > 0.0) {
        return Err(delivery_fit_error("empty delivery data information"));
    }
    let geometry = rows
        .iter()
        .map(|r| delivery_geometry(r, cfg))
        .collect::<Result<Vec<_>, _>>()?;
    let quotes: Vec<_> = rows.iter().map(|r| r.quote).collect();
    bounded_delivery_fit(&quotes, cfg, |x, refine, work| {
        if !refine {
            return delivery_evaluate(rows, cfg, &geometry, x, work);
        }
        let mut fine = cfg.clone();
        fine.validate_refinement = false;
        fine.pide.afv.spot_nodes = cfg
            .pide
            .afv
            .spot_nodes
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| delivery_fit_error("refinement overflow"))?;
        fine.pide.afv.time_steps = cfg
            .pide
            .afv
            .time_steps
            .checked_mul(2)
            .ok_or_else(|| delivery_fit_error("refinement overflow"))?;
        let fine_geometry = rows
            .iter()
            .map(|r| delivery_geometry(r, &fine))
            .collect::<Result<Vec<_>, _>>()?;
        delivery_evaluate(rows, &fine, &fine_geometry, x, work)
    })
}

fn validate_delivery_evaluation(
    e: &DeliveryEvaluation,
    m: usize,
    n: usize,
) -> Result<(), CbPricingError> {
    if [
        e.quotes.len(),
        e.residuals.len(),
        e.cash.len(),
        e.jac.len(),
        e.cash_jac.len(),
        e.data.len(),
        e.robust.len(),
        e.status.len(),
    ]
    .iter()
    .any(|k| *k != m)
        || e.jac
            .iter()
            .chain(&e.cash_jac)
            .chain(&e.data)
            .any(|r| r.len() != n)
    {
        return Err(delivery_fit_error("delivery evaluation shape"));
    }
    if !e.objective.is_finite()
        || e.quotes
            .iter()
            .chain(&e.residuals)
            .chain(&e.cash)
            .chain(&e.robust)
            .chain(e.jac.iter().flatten())
            .chain(e.cash_jac.iter().flatten())
            .chain(e.data.iter().flatten())
            .any(|v| !v.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(())
}

pub(super) fn validate_delivery_fit_config(
    quotes: &[DeliveryFitQuote],
    cfg: &CbDeliveryCalibrationConfig,
) -> Result<(), CbPricingError> {
    let n = cfg.initial_shifts.len();
    for quote in quotes {
        let (target, weight, scale) = quote.data();
        if !target.is_finite()
            || !weight.is_finite()
            || weight < 0.0
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(delivery_fit_error("invalid delivery quote"));
        }
        if let DeliveryFitQuote::Bond { quote, .. } = quote {
            validate_joint_quote(quote, &CbCalibrationObjective::default())?;
        }
    }
    if !quotes.iter().any(|q| q.data().1 > 0.0) {
        return Err(delivery_fit_error("no positive-weight quote"));
    }
    if quotes.is_empty()
        || n > 32
        || [
            cfg.bounds.len(),
            cfg.scales.len(),
            cfg.prior_center.len(),
            cfg.prior_precision.len(),
        ]
        .iter()
        .any(|k| *k != n)
        || cfg.max_iterations == 0
        || cfg.max_iterations > 10_000
        || [
            cfg.gradient_tolerance,
            cfg.step_tolerance,
            cfg.rank_tolerance,
            cfg.initial_damping,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
        || cfg.rank_tolerance >= 1.0
        || cfg.huber_delta.is_some_and(|x| !x.is_finite() || x <= 0.0)
        || (0..n).any(|j| {
            let (lo, hi) = cfg.bounds[j];
            !lo.is_finite()
                || !hi.is_finite()
                || lo > hi
                || !cfg.initial_shifts[j].is_finite()
                || cfg.initial_shifts[j] < lo
                || cfg.initial_shifts[j] > hi
                || !cfg.scales[j].is_finite()
                || cfg.scales[j] <= 0.0
                || !cfg.prior_center[j].is_finite()
                || !cfg.prior_precision[j].is_finite()
                || cfg.prior_precision[j] < 0.0
        })
    {
        return Err(delivery_fit_error(
            "invalid delivery calibration dimensions/bounds/tolerances",
        ));
    }
    Ok(())
}

pub(super) fn bounded_delivery_fit(
    quotes: &[DeliveryFitQuote],
    cfg: &CbDeliveryCalibrationConfig,
    evaluate: impl FnMut(&[f64], bool, &mut [usize; 2]) -> Result<DeliveryEvaluation, CbPricingError>,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    bounded_delivery_fit_charted(quotes, cfg, evaluate, |x| {
        Ok((x.to_vec(), vec![1.0; x.len()]))
    })
}

pub(super) fn bounded_delivery_fit_charted(
    quotes: &[DeliveryFitQuote],
    cfg: &CbDeliveryCalibrationConfig,
    mut evaluate: impl FnMut(
        &[f64],
        bool,
        &mut [usize; 2],
    ) -> Result<DeliveryEvaluation, CbPricingError>,
    chart: impl Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), CbPricingError>,
) -> Result<CbDeliveryCalibrationReport, CbPricingError> {
    validate_delivery_fit_config(quotes, cfg)?;
    let n = cfg.initial_shifts.len();
    let free: Vec<_> = (0..n)
        .filter(|&j| cfg.bounds[j].0 < cfg.bounds[j].1)
        .collect();
    let mut work = [0, 0];
    let mut x = cfg.initial_shifts.clone();
    let mut e = evaluate(&x, false, &mut work)?;
    validate_delivery_evaluation(&e, quotes.len(), n)?;
    let mut damping = cfg.initial_damping;
    let mut iterations = 0;
    let mut termination = JumpCalibrationTermination::IterationLimit;
    let mut pg = f64::INFINITY;
    for iteration in 0..=cfg.max_iterations {
        let (physical, derivative) = chart(&x)?;
        let data: Vec<Vec<_>> = e
            .data
            .iter()
            .map(|r| free.iter().map(|&j| r[j]).collect())
            .collect();
        let mut information = data.clone();
        for (k, &j) in free.iter().enumerate() {
            let mut row = vec![0.0; free.len()];
            row[k] = cfg.prior_precision[j].sqrt() * derivative[j];
            information.push(row);
        }
        if DataSvd::checked(&information)?.rank(cfg.rank_tolerance) < free.len() {
            return Err(delivery_fit_error(
                "unidentified delivery panel: independent quotes or nullspace prior precision required",
            ));
        }
        let mut gradient = vec![0.0; n];
        for j in 0..n {
            gradient[j] =
                ordered_sum((0..quotes.len()).map(|i| {
                    e.data[i][j] * quotes[i].data().1.sqrt() * e.robust[i] * e.residuals[i]
                })) + cfg.prior_precision[j] * (physical[j] - cfg.prior_center[j]) * derivative[j]
                    / cfg.scales[j];
        }
        if gradient.iter().any(|v| !v.is_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        let active: Vec<_> = (0..n)
            .map(|j| {
                (x[j] <= cfg.bounds[j].0 && gradient[j] >= 0.0)
                    || (x[j] >= cfg.bounds[j].1 && gradient[j] <= 0.0)
                    || cfg.bounds[j].0 == cfg.bounds[j].1
            })
            .collect();
        pg = (0..n)
            .filter(|&j| !active[j])
            .map(|j| gradient[j].abs())
            .fold(0.0, f64::max);
        if pg <= cfg.gradient_tolerance {
            termination = JumpCalibrationTermination::ProjectedGradient;
            break;
        }
        if iteration == cfg.max_iterations {
            break;
        }
        iterations = iteration + 1;
        let moving: Vec<_> = (0..n).filter(|&j| !active[j]).collect();
        let mut accepted = false;
        for _ in 0..16 {
            let mut a: Vec<Vec<_>> = e
                .data
                .iter()
                .zip(&e.robust)
                .map(|(r, w)| moving.iter().map(|&j| r[j] * w.sqrt()).collect())
                .collect();
            let mut rhs: Vec<_> = (0..quotes.len())
                .map(|i| -quotes[i].data().1.sqrt() * e.robust[i].sqrt() * e.residuals[i])
                .collect();
            for (k, &j) in moving.iter().enumerate() {
                let mut row = vec![0.0; moving.len()];
                row[k] = cfg.prior_precision[j].sqrt() * derivative[j];
                a.push(row);
                rhs.push(
                    -cfg.prior_precision[j].sqrt() * (physical[j] - cfg.prior_center[j])
                        / cfg.scales[j],
                );
                let mut row = vec![0.0; moving.len()];
                row[k] = damping.sqrt();
                a.push(row);
                rhs.push(0.0);
            }
            let step = DataSvd::checked(&a)?.solve(&rhs, 1e-14);
            let mut trial = x.clone();
            for (k, &j) in moving.iter().enumerate() {
                trial[j] = (x[j] + cfg.scales[j] * step[k]).clamp(cfg.bounds[j].0, cfg.bounds[j].1);
            }
            let step_size = (0..n)
                .map(|j| ((trial[j] - x[j]) / cfg.scales[j]).abs())
                .fold(0.0, f64::max);
            if trial == x || step_size <= cfg.step_tolerance {
                break;
            }
            let candidate = evaluate(&trial, false, &mut work)?;
            validate_delivery_evaluation(&candidate, quotes.len(), n)?;
            if candidate.objective < e.objective {
                x = trial;
                e = candidate;
                damping = (damping * 0.25).max(1e-14);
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
    let data: Vec<Vec<_>> = e
        .data
        .iter()
        .map(|r| free.iter().map(|&j| r[j]).collect())
        .collect();
    let svd = DataSvd::checked(&data)?;
    let rank = svd.rank(cfg.rank_tolerance);
    let active_bounds: Vec<_> = (0..n)
        .map(|j| {
            cfg.bounds[j].0 < cfg.bounds[j].1
                && (x[j] <= cfg.bounds[j].0 || x[j] >= cfg.bounds[j].1)
        })
        .collect();
    let mut validation_work = [0, 0];
    let mut refinement_quote_changes = vec![];
    if cfg.validate_refinement {
        let before = work;
        let result = evaluate(&x, true, &mut work)?;
        validate_delivery_evaluation(&result, quotes.len(), n)?;
        validation_work = [work[0] - before[0], work[1] - before[1]];
        refinement_quote_changes = result
            .quotes
            .iter()
            .zip(&e.quotes)
            .map(|(a, b)| a - b)
            .collect();
    }
    Ok(CbDeliveryCalibrationReport {
        fitted_shifts: x,
        model_quotes: e.quotes,
        standardized_residuals: e.residuals,
        cash_components: e.cash,
        quote_jacobian: e.jac,
        cash_jacobian: e.cash_jac,
        data_singular_values: svd.singular.clone(),
        effective_rank: rank,
        identifiable: rank == free.len(),
        condition_number: svd.condition(cfg.rank_tolerance),
        active_bounds,
        prior_used: cfg.prior_precision.iter().any(|p| *p > 0.0),
        branch_status: e.status,
        projected_gradient_inf_norm: pg,
        weighted_objective: e.objective,
        termination,
        converged: termination == JumpCalibrationTermination::ProjectedGradient,
        iterations,
        primal_rollbacks: work[0],
        transport_steps: work[1],
        validation_rollbacks: validation_work[0],
        refinement_quote_changes,
    })
}

#[derive(Clone, Debug)]
pub struct CbDeliveryOasBorrowConfig {
    pub initial: [f64; 2],
    pub bounds: [(f64, f64); 2],
    pub fixed: [Option<f64>; 2],
    pub scales: [f64; 2],
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub quote_tolerance: f64,
    pub rank_tolerance: f64,
    pub pide: JumpAfvPideConfig,
}
impl Default for CbDeliveryOasBorrowConfig {
    fn default() -> Self {
        Self {
            initial: [0.0; 2],
            bounds: [(-0.2, 0.5); 2],
            fixed: [None; 2],
            scales: [1.0; 2],
            max_iterations: 60,
            gradient_tolerance: 1e-8,
            quote_tolerance: 1e-7,
            rank_tolerance: 1e-8,
            pide: JumpAfvPideConfig::default(),
        }
    }
}
#[derive(Clone, Debug)]
pub struct CbDeliveryOasBorrowReport {
    pub liquidity_oas: f64,
    pub implied_delivery_borrow: f64,
    pub residuals: Vec<f64>,
    pub effective_rank: usize,
    pub data_singular_values: Vec<f64>,
    pub identifiable: bool,
    pub condition_number: f64,
    /// Exact local inverse only for a square, interior, exact fit. No robust/GN IFT claim.
    pub quote_sensitivities: Option<Vec<[f64; 2]>>,
    pub active_bounds: [bool; 2],
    pub branch_status: Vec<DeliveryDerivativeStatus>,
    pub converged: bool,
    pub iterations: usize,
    pub primal_rollbacks: usize,
}

/// Additive checked controls for the OAS/borrow inverse.  The legacy config
/// remains unchanged so downstream struct literals continue to compile.
#[derive(Clone, Debug)]
pub struct CheckedCbDeliveryOasBorrowConfig {
    pub base: CbDeliveryOasBorrowConfig,
    pub max_condition: f64,
    pub singular_absolute_tolerance: f64,
    pub singular_relative_tolerance: f64,
    pub inverse_backward_tolerance: f64,
}

pub type CbDeliveryOasBorrowCheckedConfig = CheckedCbDeliveryOasBorrowConfig;

impl Default for CheckedCbDeliveryOasBorrowConfig {
    fn default() -> Self {
        Self {
            base: CbDeliveryOasBorrowConfig::default(),
            max_condition: 1.0e10,
            singular_absolute_tolerance: 1.0e-12,
            singular_relative_tolerance: 1.0e-10,
            inverse_backward_tolerance: 1.0e-9,
        }
    }
}

/// Checked sibling of [`solve_cb_delivery_oas_and_implied_borrow`].  Fit
/// diagnostics are always returned; only the published inverse is withheld
/// when the scaled SVD/backward-residual gates fail.
pub fn checked_solve_cb_delivery_oas_and_implied_borrow(
    rows: &[CbDeliveryPanelRow<'_>],
    config: &CheckedCbDeliveryOasBorrowConfig,
) -> Result<CbDeliveryOasBorrowReport, CbPricingError> {
    if !config.max_condition.is_finite()
        || config.max_condition <= 0.0
        || !config.singular_absolute_tolerance.is_finite()
        || config.singular_absolute_tolerance < 0.0
        || !config.singular_relative_tolerance.is_finite()
        || config.singular_relative_tolerance < 0.0
        || !config.inverse_backward_tolerance.is_finite()
        || config.inverse_backward_tolerance <= 0.0
    {
        return Err(delivery_fit_error("invalid checked OAS/borrow tolerances"));
    }
    let (mut report, quote_jacobian) =
        solve_cb_delivery_oas_and_implied_borrow_with_jacobian(rows, &config.base)?;
    let free: Vec<_> = (0..2).filter(|&j| config.base.fixed[j].is_none()).collect();
    if free.is_empty() || rows.len() != free.len() || !report.converged || !report.identifiable {
        report.quote_sensitivities = None;
        return Ok(report);
    }
    let sigma_max = report.data_singular_values.first().copied().unwrap_or(0.0);
    let sigma_min = report.data_singular_values.last().copied().unwrap_or(0.0);
    let rank = report.effective_rank;
    let condition = if sigma_min > 0.0 {
        sigma_max / sigma_min
    } else {
        f64::INFINITY
    };
    let gate = rank == free.len()
        && sigma_min
            >= config.singular_absolute_tolerance + config.singular_relative_tolerance * sigma_max
        && condition.is_finite()
        && condition <= config.max_condition;
    let backward_residual = report
        .quote_sensitivities
        .as_ref()
        .and_then(|inverse| {
            if inverse.len() != free.len()
                || inverse
                    .iter()
                    .any(|row| row.iter().any(|value| !value.is_finite()))
                || quote_jacobian.len() != free.len()
                || quote_jacobian.iter().any(|row| row.len() != 2)
            {
                return None;
            }
            let jacobian: Vec<Vec<f64>> = quote_jacobian
                .iter()
                .map(|row| free.iter().map(|&j| row[j]).collect())
                .collect();
            if jacobian
                .iter()
                .any(|row| row.iter().any(|value| !value.is_finite()))
            {
                return None;
            }
            // The public sensitivities are stored one row per quote, with
            // parameter coordinates in each row.  Transpose that view to
            // obtain the conventional parameter-by-quote inverse R.
            let inverse_matrix: Vec<Vec<f64>> = (0..free.len())
                .map(|parameter| {
                    (0..free.len())
                        .map(|quote| inverse[quote][free[parameter]])
                        .collect()
                })
                .collect();
            let norm_inf = |matrix: &[Vec<f64>]| {
                matrix
                    .iter()
                    .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
                    .fold(0.0_f64, f64::max)
            };
            let norm_j = norm_inf(&jacobian);
            let norm_r = norm_inf(&inverse_matrix);
            let denom = 1.0_f64.max(norm_j * norm_r);
            if !norm_j.is_finite() || !norm_r.is_finite() || !denom.is_finite() {
                return None;
            }
            let mut left = 0.0_f64;
            let mut right = 0.0_f64;
            for i in 0..free.len() {
                let left_row = (0..free.len())
                    .map(|j| {
                        let product = (0..free.len())
                            .map(|k| jacobian[i][k] * inverse_matrix[k][j])
                            .sum::<f64>();
                        (product - f64::from(i == j)).abs()
                    })
                    .sum::<f64>();
                let right_row = (0..free.len())
                    .map(|j| {
                        let product = (0..free.len())
                            .map(|k| inverse_matrix[i][k] * jacobian[k][j])
                            .sum::<f64>();
                        (product - f64::from(i == j)).abs()
                    })
                    .sum::<f64>();
                if !left_row.is_finite() || !right_row.is_finite() {
                    return None;
                }
                left = left.max(left_row);
                right = right.max(right_row);
            }
            Some(left.max(right) / denom)
        })
        .unwrap_or(f64::INFINITY);
    if !gate
        || !backward_residual.is_finite()
        || backward_residual > config.inverse_backward_tolerance
    {
        report.quote_sensitivities = None;
        return Ok(report);
    }
    report.condition_number = condition;
    report.effective_rank = rank;
    Ok(report)
}

pub fn solve_cb_delivery_oas_and_implied_borrow_checked(
    rows: &[CbDeliveryPanelRow<'_>],
    config: &CheckedCbDeliveryOasBorrowConfig,
) -> Result<CbDeliveryOasBorrowReport, CbPricingError> {
    checked_solve_cb_delivery_oas_and_implied_borrow(rows, config)
}

pub fn solve_cb_delivery_oas_and_implied_borrow(
    rows: &[CbDeliveryPanelRow<'_>],
    config: &CbDeliveryOasBorrowConfig,
) -> Result<CbDeliveryOasBorrowReport, CbPricingError> {
    solve_cb_delivery_oas_and_implied_borrow_with_jacobian(rows, config).map(|(report, _)| report)
}

fn solve_cb_delivery_oas_and_implied_borrow_with_jacobian(
    rows: &[CbDeliveryPanelRow<'_>],
    config: &CbDeliveryOasBorrowConfig,
) -> Result<(CbDeliveryOasBorrowReport, Vec<Vec<f64>>), CbPricingError> {
    if !config.quote_tolerance.is_finite()
        || config.quote_tolerance <= 0.0
        || rows.iter().flat_map(|r| r.loadings).any(|l| {
            !matches!(
                (l.column, l.parameter),
                (0, DeliveryFitParameter::LiquidityOas) | (1, DeliveryFitParameter::DeliveryBorrow)
            )
        })
    {
        return Err(delivery_fit_error(
            "OAS/borrow solver accepts only declared spread columns",
        ));
    }
    let mut cfg = CbDeliveryCalibrationConfig {
        initial_shifts: config.initial.to_vec(),
        bounds: config.bounds.to_vec(),
        scales: config.scales.to_vec(),
        prior_center: vec![0.0; 2],
        prior_precision: vec![0.0; 2],
        max_iterations: config.max_iterations,
        gradient_tolerance: config.gradient_tolerance,
        rank_tolerance: config.rank_tolerance,
        pide: config.pide,
        ..Default::default()
    };
    for j in 0..2 {
        if let Some(x) = config.fixed[j] {
            if !x.is_finite() || x < config.bounds[j].0 || x > config.bounds[j].1 {
                return Err(delivery_fit_error("fixed spread outside bounds"));
            }
            cfg.bounds[j] = (x, x);
            cfg.initial_shifts[j] = x;
        }
    }
    let fit = calibrate_cb_delivery_clause_panel_joint(rows, &cfg)?;
    let free: Vec<_> = (0..2).filter(|&j| config.fixed[j].is_none()).collect();
    let interior = free.iter().all(|&j| !fit.active_bounds[j]);
    let exact = fit
        .standardized_residuals
        .iter()
        .all(|r| r.abs() <= config.quote_tolerance);
    let smooth = fit
        .branch_status
        .iter()
        .all(|s| *s == DeliveryDerivativeStatus::SmoothBranch);
    let quote_sensitivities = if exact
        && interior
        && smooth
        && fit.identifiable
        && rows.len() == free.len()
        && !free.is_empty()
    {
        let matrix: Vec<Vec<_>> = fit
            .quote_jacobian
            .iter()
            .map(|r| free.iter().map(|&j| r[j]).collect())
            .collect();
        let svd = DataSvd::new(&matrix);
        let singular = svd.singular_values();
        let sigma_max = singular.first().copied().unwrap_or(0.0);
        let sigma_min = singular.last().copied().unwrap_or(0.0);
        let condition = if sigma_min > 0.0 {
            sigma_max / sigma_min
        } else {
            f64::INFINITY
        };
        (svd.rank(config.rank_tolerance) == free.len()
            && sigma_min.is_finite()
            && sigma_max.is_finite()
            && condition.is_finite()
            && condition <= 1.0e12)
            .then(|| {
                (0..rows.len())
                    .map(|i| {
                        let mut rhs = vec![0.0; rows.len()];
                        rhs[i] = 1.0;
                        let x = svd.solve(&rhs, config.rank_tolerance);
                        let mut result = [0.0; 2];
                        for (k, &j) in free.iter().enumerate() {
                            result[j] = x[k];
                        }
                        result
                    })
                    .collect::<Vec<_>>()
            })
    } else {
        None
    };
    let report = CbDeliveryOasBorrowReport {
        liquidity_oas: fit.fitted_shifts[0],
        implied_delivery_borrow: fit.fitted_shifts[1],
        residuals: fit.standardized_residuals,
        effective_rank: fit.effective_rank,
        data_singular_values: fit.data_singular_values,
        identifiable: fit.identifiable,
        condition_number: fit.condition_number,
        quote_sensitivities,
        active_bounds: [fit.active_bounds[0], fit.active_bounds[1]],
        branch_status: fit.branch_status,
        converged: fit.converged && exact,
        iterations: fit.iterations,
        primal_rollbacks: fit.primal_rollbacks,
    };
    Ok((report, fit.quote_jacobian))
}
