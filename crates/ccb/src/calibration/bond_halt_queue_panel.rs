//! Checked cross-sectional calibration through an object-safe, metered quote evaluator.

use crate::calibration::VwapPanelChart;
use crate::errors::CcbError;
use crate::pide::{
    CbVwapRollingResetProblem, CbVwapRollingResetRiskParameter, PreparedW15LimitVwap,
};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BondHaltQueuePanelError {
    #[error("invalid panel input: {0}")]
    InvalidInput(String),
    #[error("invalid panel shape: {0}")]
    Shape(String),
    #[error("unsupported evaluator capability: {0}")]
    Unsupported(String),
    #[error("nonfinite or unrepresentable panel arithmetic")]
    NonFinite,
    #[error("unavailable derivative for row {row}, column {column}: {reason:?}")]
    DerivativeUnavailable {
        row: String,
        column: usize,
        reason: BondHaltQueueUnavailable,
    },
    #[error("panel work limit exceeded")]
    WorkLimit,
    #[error("checked factorization failed: {0}")]
    Factorization(String),
    #[error("pricing failed: {0}")]
    Pricing(#[from] CcbError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BondHaltQueueQuoteKind {
    DirtyCash,
    DirtyPer100,
    CleanPer100,
    OasDecimal,
    CashParityBasis,
    RelativeParityPremium,
    OptionIv,
    BorrowRate,
    RepoRate,
    FillFraction,
    ExecutionCash,
    HaltProbability,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueRow {
    pub id: String,
    pub observation_id: String,
    pub kind: BondHaltQueueQuoteKind,
    pub target: f64,
    pub scale: f64,
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueCoordinate {
    pub id: String,
    pub initial_x: f64,
    pub physical_bounds: (f64, f64),
    pub scale_x: f64,
    pub prior_center_x: f64,
    pub prior_precision: f64,
    pub chart: VwapPanelChart,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueFitConfig {
    pub coordinates: Vec<BondHaltQueueCoordinate>,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub max_trials_per_iteration: usize,
    pub initial_damping: f64,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub rank_relative_tolerance: f64,
    pub validate_refinement: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondHaltQueueStage {
    DebtFloor,
    Conversion,
    DeliveryBorrow,
    VwapReset,
    StockRegimes,
    BondHaltQueue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondHaltQueueFidelity {
    Fit,
    Refined,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BondHaltQueueUnavailable {
    Unsupported,
    ExerciseTie,
    ResetTie,
    TickBoundary,
    IntegerEntitlement,
    QueueExhaustion,
    HaltOrPhaseBoundary,
    InterpolationKnot,
    NumericalSupport,
    SingularQuoteTransform,
}

#[derive(Clone, Debug)]
pub enum BondHaltQueueTangent {
    Smooth(f64),
    OneSided { left: f64, right: f64 },
    Unavailable(BondHaltQueueUnavailable),
}

pub struct BondHaltQueueEvaluationRequest<'a> {
    pub row: &'a BondHaltQueueRow,
    pub physical_x: &'a [f64],
    pub columns: &'a [usize],
    pub stage: BondHaltQueueStage,
    pub fidelity: BondHaltQueueFidelity,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueRowJet {
    pub native_quote: f64,
    pub quote_derivatives: Vec<BondHaltQueueTangent>,
    pub dirty_cash: Option<f64>,
    pub cash_component: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct BondHaltQueueWorkLimits {
    pub max_calls: u64,
    pub max_backend_work: u64,
    pub max_total: u64,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueWork {
    limits: BondHaltQueueWorkLimits,
    used: [u64; 2],
    reserved_backend_work: u64,
    exhausted: bool,
}

impl BondHaltQueueWork {
    pub fn new(limits: BondHaltQueueWorkLimits) -> Self {
        Self {
            limits,
            used: [0, 0],
            reserved_backend_work: 0,
            exhausted: false,
        }
    }
    pub fn used(&self) -> [u64; 2] {
        self.used
    }
    pub fn reserved_backend_work(&self) -> u64 {
        self.reserved_backend_work
    }
    pub fn charge(&mut self, calls: u64, backend_work: u64) -> Result<(), BondHaltQueuePanelError> {
        let next = self.used[0]
            .checked_add(calls)
            .zip(self.used[1].checked_add(backend_work));
        let Some((a, b)) = next else {
            self.exhausted = true;
            return Err(BondHaltQueuePanelError::WorkLimit);
        };
        if self.exhausted
            || a > self.limits.max_calls
            || b > self.limits.max_backend_work
            || a.checked_add(b).is_none_or(|n| n > self.limits.max_total)
        {
            self.exhausted = true;
            return Err(BondHaltQueuePanelError::WorkLimit);
        }
        self.used = [a, b];
        Ok(())
    }
    pub fn reserve_backend_work(&mut self, work: u64) -> Result<(), BondHaltQueuePanelError> {
        let Some(next) = self.reserved_backend_work.checked_add(work) else {
            self.exhausted = true;
            return Err(BondHaltQueuePanelError::WorkLimit);
        };
        self.charge(0, work)?;
        self.reserved_backend_work = next;
        Ok(())
    }
}

pub trait BondHaltQueueQuoteEvaluator {
    fn validate(
        &self,
        row: &BondHaltQueueRow,
        domain: &[BondHaltQueueCoordinate],
    ) -> Result<(), BondHaltQueuePanelError>;
    fn evaluate(
        &self,
        request: &BondHaltQueueEvaluationRequest<'_>,
        work: &mut BondHaltQueueWork,
    ) -> Result<BondHaltQueueRowJet, BondHaltQueuePanelError>;
}

pub struct PreparedBondHaltQueuePanel<'a> {
    rows: Vec<BondHaltQueueRow>,
    config: BondHaltQueueFitConfig,
    canonical_to_caller: Vec<usize>,
    evaluator: &'a dyn BondHaltQueueQuoteEvaluator,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondHaltQueueTermination {
    ProjectedStationarity,
    AllPinned,
    IterationLimit,
    Stagnation,
    NoDescent,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueEvaluation {
    pub row_ids: Vec<String>,
    pub physical_x: Vec<f64>,
    pub rows: Vec<BondHaltQueueRowJet>,
    pub standardized_residuals: Vec<f64>,
    pub objective: f64,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueFitReport {
    pub evaluation: BondHaltQueueEvaluation,
    pub active_bounds: Vec<bool>,
    pub free_columns: Vec<usize>,
    pub projected_gradient_inf: f64,
    pub data_singular_values: Vec<f64>,
    pub data_rank: usize,
    pub augmented_rank: usize,
    pub iterations: usize,
    pub trial_evaluations: usize,
    pub termination: BondHaltQueueTermination,
    pub refinement_quote_changes: Option<Vec<f64>>,
}

#[derive(Clone, Copy, Debug)]
pub enum BondHaltQueueRiskMethod {
    ExactSquareIft,
    WeightedProjection,
    FrozenHuberGaussNewton { ridge: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct BondHaltQueueRiskConfig {
    pub method: BondHaltQueueRiskMethod,
    pub standardized_quote_tolerance: f64,
    pub singular_absolute_tolerance: f64,
    pub singular_relative_tolerance: f64,
    pub max_condition: f64,
    pub backward_tolerance: f64,
}

#[derive(Clone, Debug)]
pub enum BondHaltQueueRiskAvailability {
    Available,
    NoFreeCoordinates,
    Nonconverged,
    Nonexact,
    ActiveSetBoundary,
    Nonsmooth,
    RankDeficient,
    IllConditioned,
    ExcessiveBackwardError,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueQuoteRisk {
    pub method: BondHaltQueueRiskMethod,
    pub availability: BondHaltQueueRiskAvailability,
    pub by_quote: Option<Vec<Vec<f64>>>,
    pub singular_values: Vec<f64>,
    pub condition: Option<f64>,
    /// Spectrum of the frozen Huber data matrix, excluding prior and ridge.
    pub robust_effective_singular_values: Vec<f64>,
    pub robust_effective_condition: Option<f64>,
    pub scaled_backward_residual: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BondHaltQueueTwofold {
    pub hi: f64,
    pub lo: f64,
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueDebtStrip {
    pub times: Vec<f64>,
    pub discounted_promised_cash: Vec<f64>,
    pub bracket: (f64, f64),
    pub root_tolerance: f64,
}

#[derive(Clone, Debug)]
pub enum BondHaltQueueSpreadBasis {
    Available {
        stages: [f64; 6],
        components: [BondHaltQueueTwofold; 6],
    },
    Unavailable {
        stage: usize,
        reason: String,
    },
}

#[derive(Clone, Debug)]
pub struct BondHaltQueueBasis {
    pub row_id: String,
    pub stages: [f64; 6],
    pub components: [BondHaltQueueTwofold; 6],
    pub closure_residual: BondHaltQueueTwofold,
    pub spread_basis: Option<BondHaltQueueSpreadBasis>,
}

#[derive(Clone, Copy)]
pub struct BondHaltQueueW15Loading {
    pub column: usize,
    pub primitive: CbVwapRollingResetRiskParameter,
    pub coefficient: f64,
}

#[derive(Clone, Copy)]
pub struct BondHaltQueueW15View<'a> {
    pub problem: &'a CbVwapRollingResetProblem<'a>,
    pub prepared: &'a PreparedW15LimitVwap,
    pub loadings: &'a [BondHaltQueueW15Loading],
}

pub struct BondHaltQueueW15Row<'a> {
    pub row_id: &'a str,
    pub full: BondHaltQueueW15View<'a>,
    pub stage_views: [Option<BondHaltQueueW15View<'a>>; 6],
    pub oas_reference: Option<BondHaltQueueW15View<'a>>,
    pub oas_bracket: (f64, f64),
}

pub struct BondHaltQueueW15Evaluator<'a> {
    pub rows: &'a [BondHaltQueueW15Row<'a>],
}

pub type PrepareBondHaltQueuePanel =
    for<'a> fn(
        &[BondHaltQueueRow],
        &BondHaltQueueFitConfig,
        &'a dyn BondHaltQueueQuoteEvaluator,
    ) -> Result<PreparedBondHaltQueuePanel<'a>, BondHaltQueuePanelError>;
pub type EvaluateBondHaltQueuePanel =
    for<'a> fn(
        &PreparedBondHaltQueuePanel<'a>,
        &[f64],
        &mut BondHaltQueueWork,
    ) -> Result<BondHaltQueueEvaluation, BondHaltQueuePanelError>;
pub type CalibrateBondHaltQueuePanel =
    for<'a> fn(
        &PreparedBondHaltQueuePanel<'a>,
        &mut BondHaltQueueWork,
    ) -> Result<BondHaltQueueFitReport, BondHaltQueuePanelError>;
pub type CheckedBondHaltQueueQuoteRisk =
    for<'a> fn(
        &PreparedBondHaltQueuePanel<'a>,
        &BondHaltQueueFitReport,
        &BondHaltQueueRiskConfig,
    ) -> Result<BondHaltQueueQuoteRisk, BondHaltQueuePanelError>;
pub type AttributeBondHaltQueueBasis =
    for<'a> fn(
        &PreparedBondHaltQueuePanel<'a>,
        &BondHaltQueueFitReport,
        &str,
        Option<&BondHaltQueueDebtStrip>,
        &mut BondHaltQueueWork,
    ) -> Result<BondHaltQueueBasis, BondHaltQueuePanelError>;

use super::{DataSvd, huber_loss};
type Error = BondHaltQueuePanelError;

fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}
fn finite(x: f64) -> Result<f64, Error> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::NonFinite)
    }
}

/// Knuth TwoSum, with explicit finite-domain admission.
pub(super) fn checked_two_sum(a: f64, b: f64) -> Result<BondHaltQueueTwofold, Error> {
    finite(a)?;
    finite(b)?;
    let hi = finite(a + b)?;
    let bv = finite(hi - a)?;
    let av = finite(hi - bv)?;
    let lo = finite(finite(a - av)? + finite(b - bv)?)?;
    Ok(BondHaltQueueTwofold { hi, lo })
}
pub(super) fn checked_two_diff(a: f64, b: f64) -> Result<BondHaltQueueTwofold, Error> {
    finite(a)?;
    finite(b)?;
    let hi = finite(a - b)?;
    let bv = finite(a - hi)?;
    let av = finite(hi + bv)?;
    let lo = finite(finite(a - av)? + finite(bv - b)?)?;
    Ok(BondHaltQueueTwofold { hi, lo })
}

// Grow an expansion; never collapse a wedge's low word before cancellation.
pub(super) fn expansion_sum(
    values: impl IntoIterator<Item = f64>,
) -> Result<BondHaltQueueTwofold, Error> {
    let mut expansion = Vec::new();
    for mut q in values {
        finite(q)?;
        let mut next = Vec::with_capacity(expansion.len() + 1);
        for e in expansion {
            let s = checked_two_sum(q, e)?;
            if s.lo != 0.0 {
                next.push(s.lo);
            }
            q = s.hi;
        }
        next.push(q);
        expansion = next;
    }
    let hi = expansion.pop().unwrap_or(0.0);
    let mut lo = 0.0;
    for e in expansion {
        lo = finite(lo + e)?;
    }
    checked_two_sum(hi, lo)
}
pub(super) fn stable_sum(values: impl IntoIterator<Item = f64>) -> Result<f64, Error> {
    let mut v: Vec<_> = values.into_iter().collect();
    if v.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    v.sort_by(|a, b| a.abs().total_cmp(&b.abs()).then(a.total_cmp(b)));
    let s = expansion_sum(v)?;
    finite(s.hi + s.lo)
}
fn dot(a: &[f64], b: &[f64]) -> Result<f64, Error> {
    if a.len() != b.len() {
        return Err(Error::Shape("dot product".into()));
    }
    stable_sum(a.iter().zip(b).map(|(x, y)| x * y))
}
fn norm(v: &[f64]) -> Result<f64, Error> {
    v.iter()
        .try_fold(0.0_f64, |n, x| Ok(n.max(finite(*x)?.abs())))
}
fn svd(a: &[Vec<f64>]) -> Result<DataSvd, Error> {
    DataSvd::checked(a).map_err(|e| Error::Factorization(e.to_string()))
}
fn free_columns(config: &BondHaltQueueFitConfig) -> Vec<usize> {
    config
        .coordinates
        .iter()
        .enumerate()
        .filter_map(|(j, c)| (c.physical_bounds.0 < c.physical_bounds.1).then_some(j))
        .collect()
}
fn chart_check(c: &BondHaltQueueCoordinate, x: f64) -> Result<(), Error> {
    finite(x)?;
    if x < c.physical_bounds.0 || x > c.physical_bounds.1 {
        return Err(invalid("coordinate outside physical bounds"));
    }
    if c.physical_bounds.0 == c.physical_bounds.1 {
        return Ok(());
    }
    let (z, derivative) = match c.chart {
        VwapPanelChart::Identity => (x, 1.0),
        VwapPanelChart::LogAbove { floor } if floor.is_finite() && x > floor => {
            let d = finite(x - floor)?;
            (d.ln(), d)
        }
        VwapPanelChart::LogitBetween { lower, upper }
            if lower.is_finite() && upper.is_finite() && lower < x && x < upper =>
        {
            let a = finite(x - lower)?;
            let b = finite(upper - x)?;
            let span = finite(upper - lower)?;
            (a.ln() - b.ln(), (a / span) * b)
        }
        _ => return Err(invalid("coordinate outside nonsaturated chart domain")),
    };
    finite(z)?;
    if finite(derivative)? <= 0.0 {
        return Err(invalid("singular chart"));
    }
    Ok(())
}
fn quote_domain(kind: BondHaltQueueQuoteKind, x: f64) -> Result<(), Error> {
    finite(x)?;
    use BondHaltQueueQuoteKind::*;
    let valid = match kind {
        DirtyCash | DirtyPer100 | CleanPer100 => x > 0.0,
        OptionIv | ExecutionCash => x >= 0.0,
        FillFraction | HaltProbability => (0.0..=1.0).contains(&x),
        RelativeParityPremium => x >= -1.0,
        _ => true,
    };
    if valid {
        Ok(())
    } else {
        Err(invalid("quote outside financial domain"))
    }
}

pub fn prepare_bond_halt_queue_panel<'a>(
    rows: &[BondHaltQueueRow],
    config: &BondHaltQueueFitConfig,
    evaluator: &'a dyn BondHaltQueueQuoteEvaluator,
) -> Result<PreparedBondHaltQueuePanel<'a>, Error> {
    if rows.is_empty()
        || config.coordinates.len() > 32
        || config.max_iterations > 10_000
        || config.max_trials_per_iteration == 0
        || config.max_trials_per_iteration > 128
        || [
            config.initial_damping,
            config.gradient_tolerance,
            config.step_tolerance,
            config.rank_relative_tolerance,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
        || config.rank_relative_tolerance >= 1.0
        || config
            .huber_delta
            .is_some_and(|d| !d.is_finite() || d <= 0.0)
    {
        return Err(invalid("invalid solver controls"));
    }
    let mut ids = std::collections::BTreeSet::new();
    for c in &config.coordinates {
        if c.id.is_empty()
            || !ids.insert(&c.id)
            || !c.physical_bounds.0.is_finite()
            || !c.physical_bounds.1.is_finite()
            || c.physical_bounds.0 > c.physical_bounds.1
            || !c.scale_x.is_finite()
            || c.scale_x <= 0.0
            || !c.prior_center_x.is_finite()
            || !c.prior_precision.is_finite()
            || c.prior_precision < 0.0
        {
            return Err(invalid("invalid coordinate"));
        }
        for x in [c.initial_x, c.physical_bounds.0, c.physical_bounds.1] {
            chart_check(c, x)?;
        }
    }
    ids.clear();
    let mut observations = std::collections::BTreeSet::new();
    for r in rows {
        if r.id.is_empty()
            || !ids.insert(&r.id)
            || r.observation_id.is_empty()
            || !observations.insert(&r.observation_id)
            || !r.scale.is_finite()
            || r.scale <= 0.0
            || !r.weight.is_finite()
            || r.weight < 0.0
        {
            return Err(invalid("invalid or dependent quote rows"));
        }
        quote_domain(r.kind, r.target)?;
        evaluator.validate(r, &config.coordinates)?;
    }
    if !rows.iter().any(|r| r.weight > 0.0) {
        return Err(invalid("no positive-weight information"));
    }
    let mut order: Vec<_> = (0..rows.len()).collect();
    order.sort_by(|&i, &j| rows[i].id.cmp(&rows[j].id));
    Ok(PreparedBondHaltQueuePanel {
        rows: rows.to_vec(),
        config: config.clone(),
        canonical_to_caller: order,
        evaluator,
    })
}
fn check_jet(jet: &BondHaltQueueRowJet, n: usize) -> Result<(), Error> {
    finite(jet.native_quote)?;
    if jet.quote_derivatives.len() != n {
        return Err(Error::Shape("row derivative lanes".into()));
    }
    for t in &jet.quote_derivatives {
        match t {
            BondHaltQueueTangent::Smooth(x) => {
                finite(*x)?;
            }
            BondHaltQueueTangent::OneSided { left, right } => {
                finite(*left)?;
                finite(*right)?;
            }
            BondHaltQueueTangent::Unavailable(_) => {}
        }
    }
    for x in [jet.dirty_cash, jet.cash_component].into_iter().flatten() {
        finite(x)?;
    }
    Ok(())
}
fn evaluate_row(
    prepared: &PreparedBondHaltQueuePanel<'_>,
    request: &BondHaltQueueEvaluationRequest<'_>,
    work: &mut BondHaltQueueWork,
) -> Result<BondHaltQueueRowJet, Error> {
    work.charge(1, 0)?;
    let result = prepared.evaluator.evaluate(request, work);
    work.charge(0, 0)?; // A custom evaluator may have swallowed a budget failure.
    let jet = result?;
    check_jet(&jet, request.columns.len())?;
    quote_domain(request.row.kind, jet.native_quote)?;
    Ok(jet)
}
fn evaluate_at(
    prepared: &PreparedBondHaltQueuePanel<'_>,
    x: &[f64],
    fidelity: BondHaltQueueFidelity,
    work: &mut BondHaltQueueWork,
) -> Result<BondHaltQueueEvaluation, Error> {
    let n = prepared.config.coordinates.len();
    if x.len() != n {
        return Err(Error::Shape("physical coordinates".into()));
    }
    for (c, x) in prepared.config.coordinates.iter().zip(x) {
        chart_check(c, *x)?;
    }
    let free = free_columns(&prepared.config);
    let mut rows: Vec<Option<BondHaltQueueRowJet>> = vec![None; prepared.rows.len()];
    let mut residuals = vec![0.0; rows.len()];
    let mut losses = Vec::new();
    for &i in &prepared.canonical_to_caller {
        let row = &prepared.rows[i];
        let columns = if row.weight > 0.0 { &free[..] } else { &[] };
        let mut jet = evaluate_row(
            prepared,
            &BondHaltQueueEvaluationRequest {
                row,
                physical_x: x,
                columns,
                stage: BondHaltQueueStage::BondHaltQueue,
                fidelity,
            },
            work,
        )?;
        let mut lanes = vec![BondHaltQueueTangent::Smooth(0.0); n];
        for (&j, t) in columns.iter().zip(jet.quote_derivatives) {
            lanes[j] = t;
        }
        jet.quote_derivatives = lanes;
        residuals[i] = finite((jet.native_quote - row.target) / row.scale)?;
        if row.weight > 0.0 {
            losses.push(
                row.weight
                    * huber_loss(
                        residuals[i],
                        prepared.config.huber_delta.unwrap_or(f64::INFINITY),
                    ),
            );
        }
        rows[i] = Some(jet);
    }
    for (c, x) in prepared.config.coordinates.iter().zip(x) {
        if c.prior_precision > 0.0 {
            losses.push(0.5 * c.prior_precision * ((x - c.prior_center_x) / c.scale_x).powi(2));
        }
    }
    Ok(BondHaltQueueEvaluation {
        row_ids: prepared.rows.iter().map(|r| r.id.clone()).collect(),
        physical_x: x.to_vec(),
        rows: rows.into_iter().flatten().collect(),
        standardized_residuals: residuals,
        objective: stable_sum(losses)?,
    })
}
pub fn evaluate_bond_halt_queue_panel(
    prepared: &PreparedBondHaltQueuePanel<'_>,
    x: &[f64],
    work: &mut BondHaltQueueWork,
) -> Result<BondHaltQueueEvaluation, Error> {
    evaluate_at(prepared, x, BondHaltQueueFidelity::Fit, work)
}
fn smooth(e: &BondHaltQueueEvaluation, i: usize, j: usize) -> Result<f64, Error> {
    match &e.rows[i].quote_derivatives[j] {
        BondHaltQueueTangent::Smooth(x) => finite(*x),
        BondHaltQueueTangent::Unavailable(reason) => Err(Error::DerivativeUnavailable {
            row: e.row_ids[i].clone(),
            column: j,
            reason: reason.clone(),
        }),
        BondHaltQueueTangent::OneSided { .. } => Err(Error::DerivativeUnavailable {
            row: e.row_ids[i].clone(),
            column: j,
            reason: BondHaltQueueUnavailable::ExerciseTie,
        }),
    }
}
struct System {
    data: Vec<Vec<f64>>,
    augmented: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    gradient: Vec<f64>,
    projected: f64,
}
fn system(
    p: &PreparedBondHaltQueuePanel<'_>,
    e: &BondHaltQueueEvaluation,
) -> Result<System, Error> {
    let free = free_columns(&p.config);
    let mut data = Vec::new();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for &i in &p.canonical_to_caller {
        let row = &p.rows[i];
        if row.weight == 0.0 {
            continue;
        }
        let r = e.standardized_residuals[i];
        let alpha = p
            .config
            .huber_delta
            .map_or(1.0, |d| if r.abs() > d { d / r.abs() } else { 1.0 });
        let base: Vec<_> = free
            .iter()
            .map(|&j| {
                finite(
                    row.weight.sqrt() * smooth(e, i, j)? * p.config.coordinates[j].scale_x
                        / row.scale,
                )
            })
            .collect::<Result<_, _>>()?;
        a.push(base.iter().map(|x| x * alpha.sqrt()).collect());
        b.push(finite(-row.weight.sqrt() * alpha.sqrt() * r)?);
        data.push(base);
    }
    for (k, &j) in free.iter().enumerate() {
        let c = &p.config.coordinates[j];
        let mut row = vec![0.0; free.len()];
        row[k] = c.prior_precision.sqrt();
        a.push(row);
        b.push(finite(
            -c.prior_precision.sqrt() * ((e.physical_x[j] - c.prior_center_x) / c.scale_x),
        )?);
    }
    let gradient: Vec<_> = (0..free.len())
        .map(|k| stable_sum(a.iter().zip(&b).map(|(r, b)| -r[k] * b)))
        .collect::<Result<_, _>>()?;
    let projected: Vec<_> = free
        .iter()
        .enumerate()
        .map(|(k, &j)| {
            let x = e.physical_x[j];
            let (lo, hi) = p.config.coordinates[j].physical_bounds;
            if x == lo {
                gradient[k].min(0.0)
            } else if x == hi {
                gradient[k].max(0.0)
            } else {
                gradient[k]
            }
        })
        .collect();
    Ok(System {
        data,
        augmented: a,
        rhs: b,
        gradient,
        projected: norm(&projected)?,
    })
}
fn bounds(p: &PreparedBondHaltQueuePanel<'_>, x: &[f64]) -> Vec<bool> {
    p.config
        .coordinates
        .iter()
        .zip(x)
        .map(|(c, x)| *x == c.physical_bounds.0 || *x == c.physical_bounds.1)
        .collect()
}
pub fn calibrate_bond_halt_queue_panel_joint(
    p: &PreparedBondHaltQueuePanel<'_>,
    work: &mut BondHaltQueueWork,
) -> Result<BondHaltQueueFitReport, Error> {
    let free = free_columns(&p.config);
    let initial: Vec<_> = p.config.coordinates.iter().map(|c| c.initial_x).collect();
    let mut e = evaluate_bond_halt_queue_panel(p, &initial, work)?;
    let mut damping = p.config.initial_damping;
    let mut iterations = 0;
    let mut trials = 0;
    let mut termination = BondHaltQueueTermination::IterationLimit;
    loop {
        let sys = system(p, &e)?;
        if free.is_empty() {
            termination = BondHaltQueueTermination::AllPinned;
            break;
        }
        if sys.projected <= p.config.gradient_tolerance {
            termination = BondHaltQueueTermination::ProjectedStationarity;
            break;
        }
        if iterations == p.config.max_iterations {
            break;
        }
        iterations += 1;
        let h: Vec<_> = (0..free.len())
            .map(|k| {
                stable_sum(sys.augmented.iter().map(|r| r[k] * r[k]))
                    .map(|v| if v == 0.0 { 1.0 } else { v })
            })
            .collect::<Result<_, _>>()?;
        let mut accepted = false;
        for _ in 0..p.config.max_trials_per_iteration {
            let mut a = sys.augmented.clone();
            let mut b = sys.rhs.clone();
            for (k, h) in h.iter().enumerate() {
                let mut r = vec![0.0; free.len()];
                r[k] = finite(damping * h)?.sqrt();
                a.push(r);
                b.push(0.0);
            }
            let step = svd(&a)?.solve(&b, p.config.rank_relative_tolerance);
            norm(&step)?;
            let mut trial = e.physical_x.clone();
            let mut realized = Vec::new();
            for (k, &j) in free.iter().enumerate() {
                let c = &p.config.coordinates[j];
                trial[j] = finite(trial[j] + finite(c.scale_x * step[k])?)?
                    .clamp(c.physical_bounds.0, c.physical_bounds.1);
                chart_check(c, trial[j])?;
                realized.push(finite((trial[j] - e.physical_x[j]) / c.scale_x)?);
            }
            if norm(&realized)? <= p.config.step_tolerance {
                termination = BondHaltQueueTermination::Stagnation;
                break;
            }
            let curvature = stable_sum(
                sys.augmented
                    .iter()
                    .map(|r| dot(r, &realized).map(|v| v * v))
                    .collect::<Result<Vec<_>, _>>()?,
            )?;
            let predicted = finite(-dot(&sys.gradient, &realized)? - 0.5 * curvature)?;
            if predicted <= 0.0 {
                damping = finite(damping * 10.0)?;
                continue;
            }
            trials += 1;
            let candidate = match evaluate_bond_halt_queue_panel(p, &trial, work) {
                Ok(v) => v,
                Err(Error::WorkLimit) => return Err(Error::WorkLimit),
                Err(e @ Error::Pricing(CcbError::ResourceLimit(_))) => return Err(e),
                Err(Error::InvalidInput(_) | Error::Pricing(_)) => {
                    damping = finite(damping * 10.0)?;
                    continue;
                }
                Err(e) => return Err(e),
            };
            let actual = finite(e.objective - candidate.objective)?;
            if actual > 0.0 {
                let gain = finite(actual / predicted)?;
                e = candidate;
                damping = finite(
                    damping
                        * if gain > 0.75 {
                            0.25
                        } else if gain < 0.25 {
                            2.0
                        } else {
                            1.0
                        },
                )?
                .max(f64::MIN_POSITIVE);
                accepted = true;
                break;
            }
            damping = finite(damping * 10.0)?;
        }
        if !accepted {
            if termination != BondHaltQueueTermination::Stagnation {
                termination = BondHaltQueueTermination::NoDescent;
            }
            break;
        }
    }
    let sys = system(p, &e)?;
    let data = svd(&sys.data)?;
    let augmented = svd(&sys.augmented)?;
    let refinement_quote_changes = if p.config.validate_refinement {
        let fine = evaluate_at(p, &e.physical_x, BondHaltQueueFidelity::Refined, work)?;
        Some(
            fine.rows
                .iter()
                .zip(&e.rows)
                .map(|(a, b)| finite(a.native_quote - b.native_quote))
                .collect::<Result<_, _>>()?,
        )
    } else {
        None
    };
    Ok(BondHaltQueueFitReport {
        active_bounds: bounds(p, &e.physical_x),
        free_columns: free,
        projected_gradient_inf: sys.projected,
        data_singular_values: data.singular_values().to_vec(),
        data_rank: data.rank(p.config.rank_relative_tolerance),
        augmented_rank: augmented.rank(p.config.rank_relative_tolerance),
        iterations,
        trial_evaluations: trials,
        termination,
        refinement_quote_changes,
        evaluation: e,
    })
}

fn validate_fit(
    p: &PreparedBondHaltQueuePanel<'_>,
    fit: &BondHaltQueueFitReport,
) -> Result<(), Error> {
    let m = p.rows.len();
    let n = p.config.coordinates.len();
    let e = &fit.evaluation;
    if e.row_ids != p.rows.iter().map(|r| r.id.clone()).collect::<Vec<_>>()
        || e.physical_x.len() != n
        || e.rows.len() != m
        || e.standardized_residuals.len() != m
        || fit.active_bounds.len() != n
        || fit.free_columns != free_columns(&p.config)
        || fit
            .refinement_quote_changes
            .as_ref()
            .is_some_and(|v| v.len() != m)
    {
        return Err(Error::Shape("fit does not match prepared panel".into()));
    }
    for (c, x) in p.config.coordinates.iter().zip(&e.physical_x) {
        chart_check(c, *x)?;
    }
    if fit.active_bounds != bounds(p, &e.physical_x) {
        return Err(Error::Shape("fit bound mask".into()));
    }
    for row in &e.rows {
        check_jet(row, n)?;
    }
    for x in e
        .standardized_residuals
        .iter()
        .chain(&fit.data_singular_values)
        .chain(fit.refinement_quote_changes.iter().flatten())
        .chain([&e.objective, &fit.projected_gradient_inf])
    {
        finite(*x)?;
    }
    for (i, row) in p.rows.iter().enumerate() {
        let r = finite((e.rows[i].native_quote - row.target) / row.scale)?;
        if r != e.standardized_residuals[i] {
            return Err(Error::Shape(
                "fit residuals disagree with native quotes".into(),
            ));
        }
    }
    Ok(())
}

/// Normwise free normal residual, scaled before any squared matrix norms.
pub(super) fn normal_error(
    a: &[Vec<f64>],
    u: &[f64],
    b: &[f64],
    diagonal: &[f64],
) -> Result<f64, Error> {
    if a.len() != b.len() || diagonal.len() != u.len() || a.iter().any(|r| r.len() != u.len()) {
        return Err(Error::Shape("normal residual".into()));
    }
    let am = norm(&a.iter().flatten().copied().collect::<Vec<_>>())?;
    let um = norm(u)?;
    let bm = norm(b)?;
    let pm = norm(diagonal)?;
    let logs = [
        if am > 0.0 && um > 0.0 {
            2.0 * am.ln() + um.ln()
        } else {
            f64::NEG_INFINITY
        },
        if am > 0.0 && bm > 0.0 {
            am.ln() + bm.ln()
        } else {
            f64::NEG_INFINITY
        },
        if pm > 0.0 && um > 0.0 {
            pm.ln() + um.ln()
        } else {
            f64::NEG_INFINITY
        },
    ];
    let l = logs.into_iter().fold(f64::NEG_INFINITY, f64::max);
    if l == f64::NEG_INFINITY {
        return Ok(0.0);
    }
    let factors = logs.map(|x| (x - l).exp());
    let an: Vec<Vec<_>> = a
        .iter()
        .map(|r| {
            r.iter()
                .map(|x| if am > 0.0 { *x / am } else { 0.0 })
                .collect()
        })
        .collect();
    let un: Vec<_> = u
        .iter()
        .map(|x| if um > 0.0 { *x / um } else { 0.0 })
        .collect();
    let bn: Vec<_> = b
        .iter()
        .map(|x| if bm > 0.0 { *x / bm } else { 0.0 })
        .collect();
    let au: Vec<_> = an.iter().map(|r| dot(r, &un)).collect::<Result<_, _>>()?;
    let atb: Vec<_> = (0..u.len())
        .map(|k| stable_sum(an.iter().zip(&bn).map(|(r, b)| r[k] * b)))
        .collect::<Result<_, _>>()?;
    let residual: Vec<_> = (0..u.len())
        .map(|k| {
            let aa = stable_sum(an.iter().zip(&au).map(|(r, v)| r[k] * v))?;
            finite(
                factors[0] * aa - factors[1] * atb[k]
                    + factors[2] * (if pm > 0.0 { diagonal[k] / pm } else { 0.0 }) * un[k],
            )
        })
        .collect::<Result<_, _>>()?;
    let ainf = norm(
        &an.iter()
            .map(|r| stable_sum(r.iter().map(|v| v.abs())))
            .collect::<Result<Vec<_>, _>>()?,
    )?;
    let atinf = norm(
        &(0..u.len())
            .map(|k| stable_sum(an.iter().map(|r| r[k].abs())))
            .collect::<Result<Vec<_>, _>>()?,
    )?;
    let denominator = finite(factors[0] * ainf * atinf + factors[1] * norm(&atb)? + factors[2])?;
    let numerator = norm(&residual)?;
    if denominator == 0.0 {
        if numerator == 0.0 {
            Ok(0.0)
        } else {
            Err(Error::NonFinite)
        }
    } else {
        finite(numerator / denominator)
    }
}
fn square_error(a: &[Vec<f64>], inv: &[Vec<f64>]) -> Result<f64, Error> {
    let n = a.len();
    let an = norm(
        &a.iter()
            .map(|r| stable_sum(r.iter().map(|x| x.abs())))
            .collect::<Result<Vec<_>, _>>()?,
    )?;
    let rn = norm(
        &(0..n)
            .map(|j| stable_sum(inv.iter().map(|r| r[j].abs())))
            .collect::<Result<Vec<_>, _>>()?,
    )?;
    let denominator = finite(an * rn + 1.0)?;
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let left = finite(dot(&a[i], &inv[j])? - f64::from(i == j))?;
            let right =
                finite(stable_sum((0..n).map(|k| inv[k][i] * a[k][j]))? - f64::from(i == j))?;
            worst = worst
                .max(left.abs() / denominator)
                .max(right.abs() / denominator);
        }
    }
    Ok(worst)
}

pub fn checked_bond_halt_queue_panel_quote_risk(
    p: &PreparedBondHaltQueuePanel<'_>,
    fit: &BondHaltQueueFitReport,
    config: &BondHaltQueueRiskConfig,
) -> Result<BondHaltQueueQuoteRisk, Error> {
    validate_fit(p, fit)?;
    if !config.standardized_quote_tolerance.is_finite()
        || config.standardized_quote_tolerance < 0.0
        || !config.singular_absolute_tolerance.is_finite()
        || config.singular_absolute_tolerance < 0.0
        || !config.singular_relative_tolerance.is_finite()
        || config.singular_relative_tolerance <= 0.0
        || config.singular_relative_tolerance >= 1.0
        || !config.max_condition.is_finite()
        || config.max_condition < 1.0
        || !config.backward_tolerance.is_finite()
        || config.backward_tolerance <= 0.0
    {
        return Err(invalid("invalid quote-risk controls"));
    }
    if let BondHaltQueueRiskMethod::FrozenHuberGaussNewton { ridge } = config.method
        && (!ridge.is_finite() || ridge < 0.0)
    {
        return Err(invalid("invalid ridge"));
    }
    use BondHaltQueueRiskAvailability as A;
    let mut out = BondHaltQueueQuoteRisk {
        method: config.method,
        availability: A::Available,
        by_quote: None,
        singular_values: Vec::new(),
        condition: None,
        robust_effective_singular_values: Vec::new(),
        robust_effective_condition: None,
        scaled_backward_residual: None,
    };
    let free = &fit.free_columns;
    if free.is_empty() {
        out.availability = A::NoFreeCoordinates;
        return Ok(out);
    }
    if fit.termination != BondHaltQueueTermination::ProjectedStationarity {
        out.availability = A::Nonconverged;
        return Ok(out);
    }
    let indices: Vec<_> = p
        .canonical_to_caller
        .iter()
        .copied()
        .filter(|&i| p.rows[i].weight > 0.0)
        .collect();
    if indices.iter().any(|&i| {
        fit.evaluation.standardized_residuals[i].abs() > config.standardized_quote_tolerance
    }) {
        out.availability = A::Nonexact;
        return Ok(out);
    }
    if free.iter().any(|&j| fit.active_bounds[j]) {
        out.availability = A::ActiveSetBoundary;
        return Ok(out);
    }
    if indices.iter().any(|&i| {
        free.iter().any(|&j| {
            !matches!(
                fit.evaluation.rows[i].quote_derivatives[j],
                BondHaltQueueTangent::Smooth(_)
            )
        }) || p
            .config
            .huber_delta
            .is_some_and(|d| fit.evaluation.standardized_residuals[i].abs() == d)
    }) {
        out.availability = A::Nonsmooth;
        return Ok(out);
    }
    let exact = matches!(config.method, BondHaltQueueRiskMethod::ExactSquareIft);
    if exact
        && (indices.len() != free.len()
            || free
                .iter()
                .any(|&j| p.config.coordinates[j].prior_precision != 0.0)
            || indices.iter().any(|&i| {
                p.config
                    .huber_delta
                    .is_some_and(|d| fit.evaluation.standardized_residuals[i].abs() >= d)
            }))
    {
        out.availability = A::Nonexact;
        return Ok(out);
    }
    let sys = system(p, &fit.evaluation)?;
    if sys.projected > p.config.gradient_tolerance {
        out.availability = A::Nonconverged;
        return Ok(out);
    }
    let base = svd(&sys.data)?;
    out.singular_values = base.singular_values().to_vec();
    let hi = out.singular_values[0];
    let lo = *out.singular_values.last().unwrap();
    if base.rank(config.singular_relative_tolerance) != free.len()
        || lo
            < finite(config.singular_absolute_tolerance + config.singular_relative_tolerance * hi)?
    {
        out.availability = A::RankDeficient;
        return Ok(out);
    }
    let condition = finite(hi / lo)?;
    out.condition = Some(condition);
    if condition > config.max_condition {
        out.availability = A::IllConditioned;
        return Ok(out);
    }
    let frozen = matches!(
        config.method,
        BondHaltQueueRiskMethod::FrozenHuberGaussNewton { .. }
    );
    let a = if frozen {
        sys.augmented[..indices.len()].to_vec()
    } else {
        sys.data
    };
    let effective = svd(&a)?;
    if frozen {
        out.robust_effective_singular_values = effective.singular_values().to_vec();
        let values = effective.singular_values();
        // The frozen-Huber publication matrix is the matrix actually inverted.
        // Gate its spectrum before adding ridge/prior rows; otherwise a saturated
        // quote pair can pass the well-conditioned A0 gate and publish huge risk.
        let Some(&hi_effective) = values.first() else {
            out.availability = A::RankDeficient;
            return Ok(out);
        };
        let Some(&lo_effective) = values.last() else {
            out.availability = A::RankDeficient;
            return Ok(out);
        };
        if values.iter().any(|v| !v.is_finite()) {
            out.availability = A::RankDeficient;
            return Ok(out);
        }
        let effective_condition = hi_effective / lo_effective;
        if !effective_condition.is_finite() {
            out.availability = A::IllConditioned;
            return Ok(out);
        }
        out.robust_effective_condition = Some(effective_condition);
        if effective.rank(config.singular_relative_tolerance) != free.len()
            || lo_effective
                < finite(
                    config.singular_absolute_tolerance
                        + config.singular_relative_tolerance * hi_effective,
                )?
        {
            out.availability = A::RankDeficient;
            return Ok(out);
        }
        if effective_condition > config.max_condition {
            out.availability = A::IllConditioned;
            return Ok(out);
        }
    }
    let ridge = match config.method {
        BondHaltQueueRiskMethod::FrozenHuberGaussNewton { ridge } => ridge,
        _ => 0.0,
    };
    let diagonal: Vec<_> = free
        .iter()
        .map(|&j| {
            if frozen {
                finite(p.config.coordinates[j].prior_precision + ridge)
            } else {
                Ok(0.0)
            }
        })
        .collect::<Result<_, _>>()?;
    let mut augmented = a.clone();
    for (k, d) in diagonal.iter().enumerate() {
        let mut r = vec![0.0; free.len()];
        r[k] = d.sqrt();
        augmented.push(r);
    }
    let factor = svd(&augmented)?;
    let mut risk = vec![vec![0.0; p.config.coordinates.len()]; p.rows.len()];
    let mut worst = 0.0_f64;
    for (k, &i) in indices.iter().enumerate() {
        let alpha = if frozen {
            p.config.huber_delta.map_or(1.0, |d| {
                if fit.evaluation.standardized_residuals[i].abs() > d {
                    d / fit.evaluation.standardized_residuals[i].abs()
                } else {
                    1.0
                }
            })
        } else {
            1.0
        };
        let mut rhs = vec![0.0; augmented.len()];
        rhs[k] = finite(p.rows[i].weight.sqrt() * alpha.sqrt() / p.rows[i].scale)?;
        let u = factor.solve(&rhs, config.singular_relative_tolerance);
        norm(&u)?;
        worst = worst.max(normal_error(&a, &u, &rhs[..indices.len()], &diagonal)?);
        for (k, &j) in free.iter().enumerate() {
            risk[i][j] = finite(p.config.coordinates[j].scale_x * u[k])?;
        }
    }
    if exact {
        let inv: Vec<_> = (0..free.len())
            .map(|k| {
                let mut b = vec![0.0; free.len()];
                b[k] = 1.0;
                base.solve(&b, config.singular_relative_tolerance)
            })
            .collect();
        worst = worst.max(square_error(&a, &inv)?);
    }
    out.scaled_backward_residual = Some(worst);
    if worst > config.backward_tolerance {
        out.availability = A::ExcessiveBackwardError;
    } else {
        out.by_quote = Some(risk);
    }
    Ok(out)
}
fn components(
    stages: &[f64; 6],
) -> Result<([BondHaltQueueTwofold; 6], BondHaltQueueTwofold), Error> {
    let mut c = [BondHaltQueueTwofold::default(); 6];
    c[0] = BondHaltQueueTwofold {
        hi: finite(stages[0])?,
        lo: 0.0,
    };
    for k in 1..6 {
        c[k] = checked_two_diff(stages[k], stages[k - 1])?;
    }
    let closure = expansion_sum(c.iter().flat_map(|v| [v.hi, v.lo]).chain([-stages[5]]))?;
    let scale = norm(stages)?.max(1.0);
    let error = finite(closure.hi + closure.lo)?;
    if error.abs() / scale > 128.0 * f64::EPSILON {
        return Err(Error::Factorization("basis closure failed".into()));
    }
    Ok((c, closure))
}
fn spread_strip(strip: &BondHaltQueueDebtStrip, target: f64) -> Result<f64, String> {
    if strip.times.is_empty()
        || strip.times.len() != strip.discounted_promised_cash.len()
        || strip.times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || strip
            .discounted_promised_cash
            .iter()
            .any(|c| !c.is_finite() || *c <= 0.0)
        || !strip.bracket.0.is_finite()
        || !strip.bracket.1.is_finite()
        || strip.bracket.0 >= strip.bracket.1
        || !strip.root_tolerance.is_finite()
        || strip.root_tolerance <= 0.0
        || target <= 0.0
    {
        return Err("invalid debt strip or nonpositive stage".into());
    }
    let value = |z: f64| {
        stable_sum(
            strip
                .times
                .iter()
                .zip(&strip.discounted_promised_cash)
                .map(|(t, c)| c * (-z * t).exp()),
        )
        .map_err(|e| e.to_string())
    };
    let (mut lo, mut hi) = strip.bracket;
    if value(lo)? < target || value(hi)? > target {
        return Err("stage outside fixed debt strip bracket".into());
    }
    for _ in 0..128 {
        let mid = 0.5 * lo + 0.5 * hi;
        let v = value(mid)?;
        if v == target || hi - lo <= strip.root_tolerance {
            return Ok(mid);
        }
        if v > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Err("debt strip root did not converge".into())
}
pub fn attribute_bond_halt_queue_panel_basis(
    p: &PreparedBondHaltQueuePanel<'_>,
    fit: &BondHaltQueueFitReport,
    row_id: &str,
    strip: Option<&BondHaltQueueDebtStrip>,
    work: &mut BondHaltQueueWork,
) -> Result<BondHaltQueueBasis, Error> {
    validate_fit(p, fit)?;
    let i = p
        .rows
        .iter()
        .position(|r| r.id == row_id)
        .ok_or_else(|| invalid("unknown basis row"))?;
    let mut stages = [0.0; 6];
    for (k, stage) in [
        BondHaltQueueStage::DebtFloor,
        BondHaltQueueStage::Conversion,
        BondHaltQueueStage::DeliveryBorrow,
        BondHaltQueueStage::VwapReset,
        BondHaltQueueStage::StockRegimes,
        BondHaltQueueStage::BondHaltQueue,
    ]
    .into_iter()
    .enumerate()
    {
        let jet = evaluate_row(
            p,
            &BondHaltQueueEvaluationRequest {
                row: &p.rows[i],
                physical_x: &fit.evaluation.physical_x,
                columns: &[],
                stage,
                fidelity: BondHaltQueueFidelity::Fit,
            },
            work,
        )?;
        stages[k] = jet
            .dirty_cash
            .ok_or_else(|| Error::Unsupported("basis requires a dirty cash value".into()))?;
    }
    let full = fit.evaluation.rows[i]
        .dirty_cash
        .ok_or_else(|| Error::Unsupported("fit has no dirty cash value".into()))?;
    let scale = full.abs().max(stages[5].abs()).max(1.0);
    if finite((full - stages[5]) / scale)?.abs() > 128.0 * f64::EPSILON {
        return Err(invalid("basis full stage differs from fitted full value"));
    }
    let (components, closure_residual) = components(&stages)?;
    let spread_basis = strip.map(|strip| {
        let mut spreads = [0.0; 6];
        for (k, v) in stages.iter().enumerate() {
            match spread_strip(strip, *v) {
                Ok(z) => spreads[k] = z,
                Err(reason) => return BondHaltQueueSpreadBasis::Unavailable { stage: k, reason },
            }
        }
        match self::components(&spreads) {
            Ok((components, _)) => BondHaltQueueSpreadBasis::Available {
                stages: spreads,
                components,
            },
            Err(e) => BondHaltQueueSpreadBasis::Unavailable {
                stage: 5,
                reason: e.to_string(),
            },
        }
    });
    Ok(BondHaltQueueBasis {
        row_id: row_id.into(),
        stages,
        components,
        closure_residual,
        spread_basis,
    })
}

use crate::pide::{
    CbRollingDeliveryRiskParameter as Rolling, CbVwapRollingResetApproval,
    CbVwapRollingResetReport, CbVwapRollingResetTangentRequest, JumpRiskParameter,
    price_w15_limit_vwap_with_tangents,
};
fn canonical_w15(
    loadings: &[BondHaltQueueW15Loading],
    n: usize,
) -> Result<Vec<BondHaltQueueW15Loading>, Error> {
    let mut groups: Vec<(usize, CbVwapRollingResetRiskParameter, Vec<f64>)> = Vec::new();
    for l in loadings {
        if l.column >= n {
            return Err(Error::Shape("W15 loading column".into()));
        }
        finite(l.coefficient)?;
        if let Some(g) = groups
            .iter_mut()
            .find(|g| g.0 == l.column && g.1 == l.primitive)
        {
            g.2.push(l.coefficient);
        } else {
            groups.push((l.column, l.primitive, vec![l.coefficient]));
        }
    }
    groups.sort_by_key(|g| (format!("{:?}", g.1), g.0));
    let mut out = Vec::new();
    for (column, primitive, values) in groups {
        let coefficient = stable_sum(values)?;
        if coefficient != 0.0 {
            out.push(BondHaltQueueW15Loading {
                column,
                primitive,
                coefficient,
            });
        }
    }
    Ok(out)
}
fn supported_w15(
    view: &BondHaltQueueW15View<'_>,
    domain: &[BondHaltQueueCoordinate],
) -> Result<(), Error> {
    let p = view.problem;
    p.market.validate_for_pricing().map_err(CcbError::from)?;
    let spec = &p.contract.spec.spec;
    // The committed backend does not support a general coupled liquidation
    // mandate. This adapter certifies only a flat, recovery-free cash claim.
    if p.jumps.is_some()
        || p.contract.effective_recovery_rate(p.market) != 0.0
        || !spec.issuer_calls.is_empty()
        || !spec.holder_puts.is_empty()
        || !spec.corporate_actions.is_empty()
        || spec.conversion.settlement_lag_days != 0
        || spec.conversion_settlement.settlement_lag_days != 0
        || p.contract.conversion_available.iter().any(|v| *v)
        || p.contract.conversion_is_available(spec.maturity_date)
        || p.fixings.len() != 1
        || p.fixings.iter().any(|f| {
            !matches!(
                f.approval,
                CbVwapRollingResetApproval::Deterministic { approved: false }
            ) || !f.rebases.is_empty()
        })
        || p.contract
            .coupons
            .iter()
            .any(|c| c.amount.is_some_and(|a| a != 0.0))
    {
        return Err(Error::Unsupported("committed W15 adapter requires an inactive-conversion, ineffective-reset, recovery-free cash claim; queue/delivery/notice economics require another evaluator".into()));
    }
    let rate = -p.market.discount_factor(1.0).ln();
    for (&t, &df) in p
        .market
        .discount_curve
        .times
        .iter()
        .zip(&p.market.discount_curve.discounts)
    {
        if t > 0.0 && ((-df.ln() / t) - rate).abs() > 1e-12 {
            return Err(Error::Unsupported(
                "W15 adapter requires a flat discount curve".into(),
            ));
        }
    }
    if p.market
        .credit_curve
        .as_ref()
        .is_some_and(|c| c.hazard_rates.windows(2).any(|w| w[0] != w[1]))
    {
        return Err(Error::Unsupported(
            "W15 adapter requires flat hazard".into(),
        ));
    }
    let loadings = canonical_w15(view.loadings, domain.len())?;
    for l in &loadings {
        if !matches!(
            l.primitive,
            CbVwapRollingResetRiskParameter::Rolling(
                Rolling::LiquidityOas
                    | Rolling::Market(
                        JumpRiskParameter::ParallelRate | JumpRiskParameter::ParallelHazard
                    )
            )
        ) {
            return Err(Error::Unsupported(
                "unsupported committed W15 tangent selector".into(),
            ));
        }
    }
    let hazard = p.market.hazard_rate(0.5);
    let mut terms = vec![hazard];
    for (j, coordinate) in domain.iter().enumerate() {
        let a = stable_sum(
            loadings
                .iter()
                .filter(|l| {
                    l.column == j
                        && l.primitive
                            == CbVwapRollingResetRiskParameter::Rolling(Rolling::Market(
                                JumpRiskParameter::ParallelHazard,
                            ))
                })
                .map(|l| l.coefficient),
        )?;
        terms.push((a * coordinate.physical_bounds.0).min(a * coordinate.physical_bounds.1));
    }
    if stable_sum(terms)? < 0.0 {
        return Err(invalid("negative hazard in W15 loading domain"));
    }
    Ok(())
}
fn w15_reservation(view: &BondHaltQueueW15View<'_>) -> Result<u64, Error> {
    // One fixing, at most ten strike layers, no actions/history clauses.
    // Reserve the public tensor-update counter's upper bound, even on failure.
    let p = view.problem;
    let g = view.prepared;
    let mut cells = 50u64
        .checked_mul(g.legal_history_states as u64)
        .and_then(|n| n.checked_mul(g.spot_nodes.len() as u64))
        .ok_or(Error::WorkLimit)?;
    for a in &g.accumulator_nodes {
        cells = cells.checked_mul(a.len() as u64).ok_or(Error::WorkLimit)?;
    }
    let dates = 2usize
        .checked_add(p.contract.future_exchange_dates.len())
        .and_then(|n| n.checked_add(p.future_sessions.len()))
        .and_then(|n| n.checked_add(p.contract.coupons.len()))
        .and_then(|n| n.checked_add(21))
        .ok_or(Error::WorkLimit)?;
    cells.checked_mul(dates as u64).ok_or(Error::WorkLimit)
}
fn w15_call(
    view: &BondHaltQueueW15View<'_>,
    x: &[f64],
    parameters: &[CbVwapRollingResetRiskParameter],
    work: &mut BondHaltQueueWork,
) -> Result<CbVwapRollingResetReport, Error> {
    let loadings = canonical_w15(view.loadings, x.len())?
        .into_iter()
        .map(|l| super::VwapPanelLoading {
            column: l.column,
            parameter: super::VwapPanelParameter::Vwap(l.primitive),
            coefficient: l.coefficient,
        })
        .collect::<Vec<_>>();
    work.charge(1, 0)?;
    let reservation = match w15_reservation(view) {
        Ok(v) => v,
        Err(e) => {
            work.exhausted = true;
            return Err(e);
        }
    };
    work.reserve_backend_work(reservation)?;
    Ok(super::vwap_reset_panel::shifted_reset_inputs(
        view.problem,
        x,
        &loadings,
        |problem| {
            price_w15_limit_vwap_with_tangents(
                problem,
                view.prepared,
                &CbVwapRollingResetTangentRequest { parameters },
            )
        },
    )?)
}
impl BondHaltQueueQuoteEvaluator for BondHaltQueueW15Evaluator<'_> {
    fn validate(
        &self,
        row: &BondHaltQueueRow,
        domain: &[BondHaltQueueCoordinate],
    ) -> Result<(), Error> {
        let matches: Vec<_> = self.rows.iter().filter(|r| r.row_id == row.id).collect();
        if matches.len() != 1 {
            return Err(invalid("W15 adapter row binding"));
        }
        let r = matches[0];
        supported_w15(&r.full, domain)?;
        for v in r.stage_views.iter().flatten() {
            supported_w15(v, domain)?;
        }
        if !matches!(
            row.kind,
            BondHaltQueueQuoteKind::DirtyCash
                | BondHaltQueueQuoteKind::DirtyPer100
                | BondHaltQueueQuoteKind::CleanPer100
                | BondHaltQueueQuoteKind::OasDecimal
        ) {
            return Err(Error::Unsupported("W15 adapter quote convention".into()));
        }
        if matches!(row.kind, BondHaltQueueQuoteKind::OasDecimal) {
            let reference = r
                .oas_reference
                .as_ref()
                .ok_or_else(|| invalid("immutable OAS reference required"))?;
            supported_w15(reference, domain)?;
            if !reference.loadings.is_empty()
                || !r.oas_bracket.0.is_finite()
                || !r.oas_bracket.1.is_finite()
                || r.oas_bracket.0 >= r.oas_bracket.1
            {
                return Err(invalid("invalid immutable OAS reference"));
            }
        }
        Ok(())
    }
    fn evaluate(
        &self,
        request: &BondHaltQueueEvaluationRequest<'_>,
        work: &mut BondHaltQueueWork,
    ) -> Result<BondHaltQueueRowJet, Error> {
        if request.fidelity == BondHaltQueueFidelity::Refined {
            return Err(Error::Unsupported(
                "committed W15 adapter requires explicitly prepared refinement".into(),
            ));
        }
        let r = self
            .rows
            .iter()
            .find(|r| r.row_id == request.row.id)
            .ok_or_else(|| invalid("unknown W15 row"))?;
        let k = match request.stage {
            BondHaltQueueStage::DebtFloor => 0,
            BondHaltQueueStage::Conversion => 1,
            BondHaltQueueStage::DeliveryBorrow => 2,
            BondHaltQueueStage::VwapReset => 3,
            BondHaltQueueStage::StockRegimes => 4,
            BondHaltQueueStage::BondHaltQueue => 5,
        };
        let view = if k == 5 {
            &r.full
        } else {
            r.stage_views[k]
                .as_ref()
                .ok_or_else(|| Error::Unsupported("missing compatible W15 stage view".into()))?
        };
        let loadings = canonical_w15(view.loadings, request.physical_x.len())?;
        let mut parameters = Vec::new();
        for l in &loadings {
            if request.columns.contains(&l.column) && !parameters.contains(&l.primitive) {
                parameters.push(l.primitive);
            }
        }
        let report = w15_call(view, request.physical_x, &parameters, work)?;
        let mut native = report.dirty_value;
        let mut multiplier = 1.0;
        match request.row.kind {
            BondHaltQueueQuoteKind::DirtyPer100 | BondHaltQueueQuoteKind::CleanPer100 => {
                multiplier = 100.0 / view.problem.contract.spec.spec.face_per_unit;
                native *= multiplier;
                if matches!(request.row.kind, BondHaltQueueQuoteKind::CleanPer100) {
                    native -= crate::analytics::accrued_interest_per_100(view.problem.contract);
                }
            }
            BondHaltQueueQuoteKind::OasDecimal => {
                let reference = r
                    .oas_reference
                    .as_ref()
                    .ok_or_else(|| invalid("missing OAS reference"))?;
                let parameter = CbVwapRollingResetRiskParameter::Rolling(Rolling::LiquidityOas);
                let loading = [BondHaltQueueW15Loading {
                    column: 0,
                    primitive: parameter,
                    coefficient: 1.0,
                }];
                let reference = BondHaltQueueW15View {
                    loadings: &loading,
                    ..*reference
                };
                let (mut lo, mut hi) = r.oas_bracket;
                let flo = w15_call(&reference, &[lo], &[], work)?.dirty_value - report.dirty_value;
                let fhi = w15_call(&reference, &[hi], &[], work)?.dirty_value - report.dirty_value;
                if !flo.is_finite()
                    || !fhi.is_finite()
                    || (flo != 0.0 && fhi != 0.0 && flo.signum() == fhi.signum())
                {
                    return Err(invalid("OAS outside reference bracket"));
                }
                let mut root = if flo == 0.0 {
                    lo
                } else if fhi == 0.0 {
                    hi
                } else {
                    0.5 * lo + 0.5 * hi
                };
                let mut converged = flo == 0.0 || fhi == 0.0;
                if !converged {
                    for _ in 0..128 {
                        root = 0.5 * lo + 0.5 * hi;
                        let f = w15_call(&reference, &[root], &[], work)?.dirty_value
                            - report.dirty_value;
                        finite(f)?;
                        if f == 0.0 || hi - lo < 1e-13 {
                            converged = true;
                            break;
                        }
                        if f.signum() == flo.signum() {
                            lo = root;
                        } else {
                            hi = root;
                        }
                    }
                }
                if !converged {
                    return Err(invalid("OAS root did not converge"));
                }
                let jet = w15_call(&reference, &[root], &[parameter], work)?;
                let sensitivity = jet
                    .sensitivities
                    .first()
                    .ok_or_else(|| invalid("missing OAS slope"))?;
                let slope = sensitivity
                    .dirty_value
                    .filter(|v| v.is_finite() && v.abs() >= 1e-14)
                    .ok_or_else(|| invalid("singular OAS reference"))?;
                if sensitivity.status != super::DeliveryDerivativeStatus::SmoothBranch {
                    return Err(Error::DerivativeUnavailable {
                        row: r.row_id.into(),
                        column: 0,
                        reason: BondHaltQueueUnavailable::SingularQuoteTransform,
                    });
                }
                native = root;
                multiplier = finite(1.0 / slope)?;
            }
            BondHaltQueueQuoteKind::DirtyCash => {}
            _ => return Err(Error::Unsupported("W15 quote convention".into())),
        }
        let mut derivatives = Vec::new();
        for &j in request.columns {
            let mut values = Vec::new();
            let mut unavailable = false;
            for l in loadings.iter().filter(|l| l.column == j) {
                let s = report
                    .sensitivities
                    .iter()
                    .find(|s| s.parameter == l.primitive)
                    .ok_or_else(|| invalid("missing W15 tangent"))?;
                if let Some(v) = s.dirty_value
                    && s.status == super::DeliveryDerivativeStatus::SmoothBranch
                {
                    values.push(l.coefficient * v * multiplier);
                } else {
                    unavailable = true;
                }
            }
            derivatives.push(if unavailable {
                BondHaltQueueTangent::Unavailable(BondHaltQueueUnavailable::NumericalSupport)
            } else {
                BondHaltQueueTangent::Smooth(stable_sum(values)?)
            });
        }
        Ok(BondHaltQueueRowJet {
            native_quote: finite(native)?,
            quote_derivatives: derivatives,
            dirty_cash: Some(report.dirty_value),
            cash_component: Some(report.cash_component),
        })
    }
}

pub(super) struct LegacyRiskInput<'a> {
    pub coordinates: Vec<BondHaltQueueCoordinate>,
    pub quotes: Vec<(f64, f64, f64)>,
    pub values: &'a [f64],
    pub jacobian: &'a [Vec<f64>],
    pub active: &'a [bool],
    pub unavailable: Vec<Vec<bool>>,
    pub converged: bool,
    pub native_tolerance: f64,
    pub gradient_tolerance: f64,
    pub huber_delta: Option<f64>,
}
pub(super) fn legacy_risk(
    input: LegacyRiskInput<'_>,
    config: &BondHaltQueueRiskConfig,
) -> Result<BondHaltQueueQuoteRisk, Error> {
    struct Metadata;
    impl BondHaltQueueQuoteEvaluator for Metadata {
        fn validate(
            &self,
            _: &BondHaltQueueRow,
            _: &[BondHaltQueueCoordinate],
        ) -> Result<(), Error> {
            Ok(())
        }
        fn evaluate(
            &self,
            _: &BondHaltQueueEvaluationRequest<'_>,
            _: &mut BondHaltQueueWork,
        ) -> Result<BondHaltQueueRowJet, Error> {
            Err(Error::Unsupported("metadata-only risk adapter".into()))
        }
    }
    let n = input.coordinates.len();
    let m = input.quotes.len();
    if input.values.len() != m
        || input.jacobian.len() != m
        || input.unavailable.len() != m
        || input.active.len() != n
        || input.jacobian.iter().any(|r| r.len() != n)
        || input.unavailable.iter().any(|r| r.len() != n)
    {
        return Err(Error::Shape("legacy fit shape".into()));
    }
    let rows: Vec<_> = input
        .quotes
        .iter()
        .enumerate()
        .map(|(i, (target, weight, scale))| BondHaltQueueRow {
            id: format!("{i:020}"),
            observation_id: format!("{i:020}"),
            kind: BondHaltQueueQuoteKind::CashParityBasis,
            target: *target,
            scale: *scale,
            weight: *weight,
        })
        .collect();
    let cfg = BondHaltQueueFitConfig {
        coordinates: input.coordinates,
        huber_delta: input.huber_delta,
        max_iterations: 0,
        max_trials_per_iteration: 1,
        initial_damping: 1e-3,
        gradient_tolerance: input.gradient_tolerance,
        step_tolerance: 1e-14,
        rank_relative_tolerance: config.singular_relative_tolerance,
        validate_refinement: false,
    };
    let panel = prepare_bond_halt_queue_panel(&rows, &cfg, &Metadata)?;
    let x: Vec<_> = cfg.coordinates.iter().map(|c| c.initial_x).collect();
    let free = free_columns(&cfg);
    let residuals: Vec<_> = rows
        .iter()
        .zip(input.values)
        .map(|(r, v)| finite((v - r.target) / r.scale))
        .collect::<Result<_, _>>()?;
    let jets: Vec<_> = input
        .jacobian
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut lanes = Vec::new();
            for (j, v) in r.iter().enumerate() {
                finite(*v)?;
                lanes.push(if input.unavailable[i][j] {
                    BondHaltQueueTangent::Unavailable(BondHaltQueueUnavailable::NumericalSupport)
                } else {
                    BondHaltQueueTangent::Smooth(*v)
                });
            }
            Ok(BondHaltQueueRowJet {
                native_quote: finite(input.values[i])?,
                quote_derivatives: lanes,
                dirty_cash: None,
                cash_component: None,
            })
        })
        .collect::<Result<_, Error>>()?;
    let fit = BondHaltQueueFitReport {
        evaluation: BondHaltQueueEvaluation {
            row_ids: rows.iter().map(|r| r.id.clone()).collect(),
            physical_x: x.clone(),
            rows: jets,
            standardized_residuals: residuals,
            objective: 0.0,
        },
        active_bounds: bounds(&panel, &x),
        free_columns: free,
        projected_gradient_inf: 0.0,
        data_singular_values: vec![],
        data_rank: 0,
        augmented_rank: 0,
        iterations: 0,
        trial_evaluations: 0,
        termination: if input.converged {
            BondHaltQueueTermination::ProjectedStationarity
        } else {
            BondHaltQueueTermination::IterationLimit
        },
        refinement_quote_changes: None,
    };
    let mut risk = checked_bond_halt_queue_panel_quote_risk(&panel, &fit, config)?;
    if input
        .values
        .iter()
        .zip(&input.quotes)
        .any(|(v, (target, _, _))| (v - target).abs() > input.native_tolerance)
    {
        risk.availability = BondHaltQueueRiskAvailability::Nonexact;
        risk.by_quote = None;
    }
    if input.active.iter().enumerate().any(|(j, a)| {
        *a && cfg.coordinates[j].physical_bounds.0 < cfg.coordinates[j].physical_bounds.1
    }) {
        risk.availability = BondHaltQueueRiskAvailability::ActiveSetBoundary;
        risk.by_quote = None;
    }
    Ok(risk)
}

impl BondHaltQueueWork {
    /// Run a sink-instrumented backend with only the remaining allowance.
    /// Both PIDE axes count backend units; no opaque reservation is also added.
    pub fn with_pide_backend<T>(
        &mut self,
        price: impl FnOnce() -> Result<T, CcbError>,
    ) -> Result<T, Error> {
        self.charge(1, 0)?;
        let backend = self
            .limits
            .max_backend_work
            .checked_sub(self.used[1])
            .ok_or(Error::WorkLimit)?;
        let total = self
            .limits
            .max_total
            .checked_sub(self.used[0])
            .and_then(|v| v.checked_sub(self.used[1]))
            .ok_or(Error::WorkLimit)?;
        let mut counts = [0, 0];
        let result = crate::pide::with_pide_work(
            &mut counts,
            [backend; 2],
            backend.min(total),
            "bond-halt queue backend allowance",
            price,
        );
        self.charge(0, counts[0].checked_add(counts[1]).ok_or(Error::WorkLimit)?)?;
        if matches!(result, Err(CcbError::ResourceLimit(_))) {
            self.exhausted = true;
            return Err(Error::WorkLimit);
        }
        Ok(result?)
    }
}
