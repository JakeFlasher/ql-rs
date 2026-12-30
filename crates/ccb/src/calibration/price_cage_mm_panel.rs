//! Checked market-maker bid/mid/ask calibration and quote-risk panel.
//!
//! The panel is deliberately backend agnostic.  A backend supplies an object-safe
//! evaluator while this module owns deterministic ordering, robust fitting, the
//! active-set gates, and twofold basis attribution.

use super::bond_halt_queue_panel as panel;
use super::joint_and_svd::{standardized_difference, weighted_huber_loss};
use crate::calibration::{DataSvd, VwapPanelChart, prior_loss};
use crate::errors::CbPricingError;
use ql_ad::{ScaledJetCoeff, TapeScope};
use std::collections::BTreeSet;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PriceCageMmPanelErrorV17 {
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
        reason: PriceCageMmUnavailableV17,
    },
    #[error("panel work limit exceeded")]
    WorkLimit,
    #[error("checked factorization failed: {0}")]
    Factorization(String),
    #[error("pricing failed: {0}")]
    Pricing(#[from] CbPricingError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceCageMmQuoteLaneV17 {
    Bid,
    Mid,
    Ask,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriceCageMmBandV17 {
    pub bid: f64,
    pub mid: f64,
    pub ask: f64,
    pub bid_weight: f64,
    pub mid_weight: f64,
    pub ask_weight: f64,
}

#[derive(Clone, Debug)]
pub struct PriceCageMmRowV17 {
    pub id: String,
    pub observation_id: String,
    pub lane: PriceCageMmQuoteLaneV17,
    pub target: f64,
    pub scale: f64,
    pub weight: f64,
    pub price_cage: (f64, f64),
    pub quote_band: Option<PriceCageMmBandV17>,
    pub stale: bool,
    pub limit_hit: bool,
}

#[derive(Clone, Debug)]
pub struct PriceCageMmCoordinateV17 {
    pub id: String,
    pub initial_x: f64,
    pub physical_bounds: (f64, f64),
    pub scale_x: f64,
    pub prior_center_x: f64,
    pub prior_precision: f64,
    pub chart: VwapPanelChart,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PriceCageMmWorkLimitsV17 {
    pub max_calls: u64,
    pub max_backend_work: u64,
    pub max_total: u64,
}

#[derive(Clone, Debug)]
pub struct PriceCageMmFitConfigV17 {
    pub coordinates: Vec<PriceCageMmCoordinateV17>,
    pub huber_delta: Option<f64>,
    pub max_iterations: usize,
    pub max_trials_per_iteration: usize,
    pub initial_damping: f64,
    pub gradient_tolerance: f64,
    pub step_tolerance: f64,
    pub singular_absolute_tolerance: f64,
    pub singular_relative_tolerance: f64,
    pub max_condition: f64,
    pub standardized_quote_tolerance: f64,
    pub backward_tolerance: f64,
    pub validate_refinement: bool,
    pub work_limits: PriceCageMmWorkLimitsV17,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceCageMmStageV17 {
    DebtFloor,
    ExecutableMid,
    BidCage,
    AskCage,
    QueueWedge,
    LiquidityWedge,
    FullQuote,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceCageMmFidelityV17 {
    Fit,
    Refined,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceCageMmActiveSideV17 {
    Lower,
    Upper,
}
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PriceCageMmUnavailableV17 {
    Unsupported,
    ExerciseTie,
    ResetTie,
    TickBoundary,
    IntegerLot,
    QueueExhaustion,
    PhaseBoundary,
    CageBoundary,
    BandBoundary,
    QuoteTie,
    InterpolationKnot,
    NumericalSupport,
    SingularQuoteTransform,
}
#[derive(Clone, Debug, PartialEq)]
pub enum PriceCageMmTangentV17 {
    Smooth(f64),
    OneSided { left: f64, right: f64 },
    Unavailable(PriceCageMmUnavailableV17),
}

pub struct PriceCageMmEvaluationRequestV17<'a> {
    pub row: &'a PriceCageMmRowV17,
    pub physical_x: &'a [f64],
    pub columns: &'a [usize],
    pub stage: PriceCageMmStageV17,
    pub fidelity: PriceCageMmFidelityV17,
    pub lane: PriceCageMmQuoteLaneV17,
}
#[derive(Clone, Debug, PartialEq)]
pub struct PriceCageMmRowJetV17 {
    pub native_quote: f64,
    pub quote_derivatives: Vec<PriceCageMmTangentV17>,
    pub dirty_cash: Option<f64>,
    pub liquidity_cash: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PriceCageMmWorkV17 {
    limits: PriceCageMmWorkLimitsV17,
    used_calls: u64,
    used_backend_work: u64,
    reserved_backend_work: u64,
    exhausted: bool,
}
impl PriceCageMmWorkV17 {
    pub fn new(limits: PriceCageMmWorkLimitsV17) -> Self {
        Self {
            limits,
            used_calls: 0,
            used_backend_work: 0,
            reserved_backend_work: 0,
            exhausted: false,
        }
    }
    pub fn used(&self) -> [u64; 2] {
        [self.used_calls, self.used_backend_work]
    }
    pub fn used_calls(&self) -> u64 {
        self.used_calls
    }
    pub fn used_backend_work(&self) -> u64 {
        self.used_backend_work
    }
    pub fn reserved_backend_work(&self) -> u64 {
        self.reserved_backend_work
    }
    pub fn exhausted(&self) -> bool {
        self.exhausted
    }
    pub fn charge(
        &mut self,
        calls: u64,
        backend_work: u64,
    ) -> Result<(), PriceCageMmPanelErrorV17> {
        let next_calls = self.used_calls.checked_add(calls);
        let next_work = self.used_backend_work.checked_add(backend_work);
        let Some((a, b)) = next_calls.zip(next_work) else {
            self.exhausted = true;
            return Err(PriceCageMmPanelErrorV17::WorkLimit);
        };
        if self.exhausted
            || a > self.limits.max_calls
            || b > self.limits.max_backend_work
            || a.checked_add(b).is_none_or(|n| n > self.limits.max_total)
        {
            self.exhausted = true;
            return Err(PriceCageMmPanelErrorV17::WorkLimit);
        }
        self.used_calls = a;
        self.used_backend_work = b;
        Ok(())
    }
    pub fn reserve_backend_work(&mut self, work: u64) -> Result<(), PriceCageMmPanelErrorV17> {
        let next = self
            .reserved_backend_work
            .checked_add(work)
            .ok_or_else(|| {
                self.exhausted = true;
                PriceCageMmPanelErrorV17::WorkLimit
            })?;
        self.charge(0, work)?;
        self.reserved_backend_work = next;
        Ok(())
    }
}

/// Object-safe quote-evaluation seam for panel calibration and risk attribution.
pub trait PriceCageMmQuoteEvaluatorV17 {
    fn validate(
        &self,
        row: &PriceCageMmRowV17,
        domain: &[PriceCageMmCoordinateV17],
    ) -> Result<(), PriceCageMmPanelErrorV17>;
    fn evaluate(
        &self,
        request: &PriceCageMmEvaluationRequestV17<'_>,
        work: &mut PriceCageMmWorkV17,
    ) -> Result<PriceCageMmRowJetV17, PriceCageMmPanelErrorV17>;
}

pub struct PreparedPriceCageMmPanelV17<'a> {
    rows: Vec<PriceCageMmRowV17>,
    config: PriceCageMmFitConfigV17,
    canonical_to_caller: Vec<usize>,
    free: Vec<usize>,
    evaluator: &'a dyn PriceCageMmQuoteEvaluatorV17,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PriceCageMmEvaluationV17 {
    pub row_ids: Vec<String>,
    pub physical_x: Vec<f64>,
    pub rows: Vec<PriceCageMmRowJetV17>,
    pub standardized_residuals: Vec<f64>,
    pub objective: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceCageMmTerminationV17 {
    ProjectedStationarity,
    AllPinned,
    IterationLimit,
    Stagnation,
    NoDescent,
}
#[derive(Clone, Debug, PartialEq)]
pub struct PriceCageMmFitReportV17 {
    pub evaluation: PriceCageMmEvaluationV17,
    pub physical_fit: Vec<f64>,
    pub model_bands: Vec<PriceCageMmBandV17>,
    pub active_coordinate_bounds: Vec<bool>,
    pub active_quote_cage_sides: Vec<Option<PriceCageMmActiveSideV17>>,
    pub active_band_sides: Vec<Option<PriceCageMmActiveSideV17>>,
    pub standardized_residuals: Vec<f64>,
    pub data_singular_values: Vec<f64>,
    pub data_rank: usize,
    pub robust_effective_singular_values: Vec<f64>,
    pub robust_effective_rank: usize,
    pub robust_effective_condition: Option<f64>,
    pub objective: f64,
    pub converged: bool,
    pub iterations: usize,
    pub trial_evaluations: usize,
    pub termination: PriceCageMmTerminationV17,
    pub work: PriceCageMmWorkV17,
    pub quote_risk: Option<PriceCageMmQuoteRiskV17>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PriceCageMmRiskMethodV17 {
    ExactSquareIft,
    WeightedProjection,
    FrozenHuberGaussNewton { ridge: f64 },
    IntervalActiveSet,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceCageMmRiskAvailabilityV17 {
    Available,
    NoFreeCoordinates,
    Nonconverged,
    ActiveSetBoundary,
    BandBoundary,
    Nonsmooth,
    RankDeficient,
    IllConditioned,
    ExcessiveBackwardError,
    Nonexact,
}
#[derive(Clone, Debug, PartialEq)]
pub enum PriceCageMmRiskValueV17 {
    Point(f64),
    Interval { lower: f64, upper: f64 },
}
#[derive(Clone, Debug, PartialEq)]
pub struct PriceCageMmRiskSensitivityV17 {
    pub row_id: String,
    pub lane: PriceCageMmQuoteLaneV17,
    pub column: usize,
    pub value: PriceCageMmRiskValueV17,
}
#[derive(Clone, Debug, PartialEq)]
pub struct PriceCageMmQuoteRiskV17 {
    pub method: PriceCageMmRiskMethodV17,
    pub availability: PriceCageMmRiskAvailabilityV17,
    pub lane_major: Vec<PriceCageMmRiskSensitivityV17>,
    pub singular_values: Vec<f64>,
    pub condition: Option<f64>,
    pub robust_effective_singular_values: Vec<f64>,
    pub robust_effective_condition: Option<f64>,
    pub scaled_backward_residual: Option<f64>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PriceCageMmTwofoldV17 {
    pub hi: f64,
    pub lo: f64,
}
#[derive(Clone, Debug)]
pub struct PriceCageMmDebtStripV17 {
    pub times: Vec<f64>,
    pub discounted_promised_cash: Vec<f64>,
    pub bracket: (f64, f64),
    pub root_tolerance: f64,
}
#[derive(Clone, Debug)]
pub enum PriceCageMmSpreadBasisV17 {
    Available {
        stages: [f64; 7],
        wedges: [PriceCageMmTwofoldV17; 6],
    },
    Unavailable {
        stage: usize,
        reason: String,
    },
}
#[derive(Clone, Debug)]
pub struct PriceCageMmBasisV17 {
    pub row_id: String,
    pub stages: [f64; 7],
    pub wedges: [PriceCageMmTwofoldV17; 6],
    pub closure_residual: PriceCageMmTwofoldV17,
    pub spread_basis: Option<PriceCageMmSpreadBasisV17>,
}

#[derive(Clone, Copy, Debug)]
pub struct PriceCageMmRiskConfigV17 {
    pub method: PriceCageMmRiskMethodV17,
    pub standardized_quote_tolerance: f64,
    pub singular_absolute_tolerance: f64,
    pub singular_relative_tolerance: f64,
    pub max_condition: f64,
    pub backward_tolerance: f64,
}

fn finite(x: f64) -> Result<f64, PriceCageMmPanelErrorV17> {
    x.is_finite()
        .then_some(x)
        .ok_or(PriceCageMmPanelErrorV17::NonFinite)
}
fn invalid(s: &str) -> PriceCageMmPanelErrorV17 {
    PriceCageMmPanelErrorV17::InvalidInput(s.into())
}
fn chart_check(c: &PriceCageMmCoordinateV17, x: f64) -> Result<(), PriceCageMmPanelErrorV17> {
    finite(x)?;
    let (lo, hi) = c.physical_bounds;
    if !lo.is_finite() || !hi.is_finite() || lo > hi || x < lo || x > hi {
        return Err(invalid("coordinate bounds"));
    }
    if lo == hi {
        return Ok(());
    }
    match c.chart {
        VwapPanelChart::Identity => {}
        VwapPanelChart::LogAbove { floor } if floor.is_finite() && x > floor => {}
        VwapPanelChart::LogitBetween { lower, upper }
            if lower.is_finite() && upper.is_finite() && lower < x && x < upper => {}
        _ => return Err(invalid("coordinate outside chart domain")),
    }
    Ok(())
}
fn lane_weight(row: &PriceCageMmRowV17) -> f64 {
    row.quote_band.map_or(1.0, |b| match row.lane {
        PriceCageMmQuoteLaneV17::Bid => b.bid_weight,
        PriceCageMmQuoteLaneV17::Mid => b.mid_weight,
        PriceCageMmQuoteLaneV17::Ask => b.ask_weight,
    })
}
fn lane_target(row: &PriceCageMmRowV17) -> f64 {
    row.quote_band.map_or(row.target, |b| match row.lane {
        PriceCageMmQuoteLaneV17::Bid => b.bid,
        PriceCageMmQuoteLaneV17::Mid => b.mid,
        PriceCageMmQuoteLaneV17::Ask => b.ask,
    })
}
fn key_lane(l: PriceCageMmQuoteLaneV17) -> u8 {
    match l {
        PriceCageMmQuoteLaneV17::Bid => 0,
        PriceCageMmQuoteLaneV17::Mid => 1,
        PriceCageMmQuoteLaneV17::Ask => 2,
    }
}
fn lane_loss(row: &PriceCageMmRowV17, q: f64) -> Result<f64, PriceCageMmPanelErrorV17> {
    let r = standardized_difference(q, lane_target(row), row.scale);
    finite(match row.lane {
        PriceCageMmQuoteLaneV17::Bid => r.min(0.0),
        PriceCageMmQuoteLaneV17::Mid => r,
        PriceCageMmQuoteLaneV17::Ask => r.max(0.0),
    })
}
fn numerical_error(e: panel::BondHaltQueuePanelError) -> PriceCageMmPanelErrorV17 {
    match e {
        panel::BondHaltQueuePanelError::NonFinite => PriceCageMmPanelErrorV17::NonFinite,
        _ => PriceCageMmPanelErrorV17::Factorization(e.to_string()),
    }
}

impl From<panel::BondHaltQueueTwofold> for PriceCageMmTwofoldV17 {
    fn from(v: panel::BondHaltQueueTwofold) -> Self {
        Self { hi: v.hi, lo: v.lo }
    }
}

fn two_diff(a: f64, b: f64) -> Result<PriceCageMmTwofoldV17, PriceCageMmPanelErrorV17> {
    panel::checked_two_diff(a, b)
        .map(Into::into)
        .map_err(numerical_error)
}

fn norm(v: &[f64]) -> Result<f64, PriceCageMmPanelErrorV17> {
    v.iter()
        .try_fold(0.0_f64, |m, &x| Ok(m.max(finite(x)?.abs())))
}

pub fn prepare_price_cage_mm_panel_v17<'a>(
    rows: &[PriceCageMmRowV17],
    config: &PriceCageMmFitConfigV17,
    evaluator: &'a dyn PriceCageMmQuoteEvaluatorV17,
) -> Result<PreparedPriceCageMmPanelV17<'a>, PriceCageMmPanelErrorV17> {
    if rows.is_empty()
        || config.coordinates.len() > 64
        || config.max_trials_per_iteration == 0
        || config.initial_damping <= 0.0
        || !config.initial_damping.is_finite()
        || !config.gradient_tolerance.is_finite()
        || config.gradient_tolerance <= 0.0
        || !config.step_tolerance.is_finite()
        || config.step_tolerance <= 0.0
        || !config.singular_absolute_tolerance.is_finite()
        || config.singular_absolute_tolerance <= 0.0
        || !config.singular_relative_tolerance.is_finite()
        || config.singular_relative_tolerance <= 0.0
        || config.singular_relative_tolerance >= 1.0
        || !config.max_condition.is_finite()
        || config.max_condition < 1.0
        || !config.standardized_quote_tolerance.is_finite()
        || config.standardized_quote_tolerance <= 0.0
        || !config.backward_tolerance.is_finite()
        || config.backward_tolerance <= 0.0
        || config
            .huber_delta
            .is_some_and(|d| !d.is_finite() || d <= 0.0)
    {
        return Err(invalid("invalid solver controls"));
    }
    let mut ids = BTreeSet::new();
    for c in &config.coordinates {
        if c.id.is_empty()
            || !ids.insert(c.id.clone())
            || !c.scale_x.is_finite()
            || c.scale_x <= 0.0
            || !c.prior_center_x.is_finite()
            || !c.prior_precision.is_finite()
            || c.prior_precision < 0.0
        {
            return Err(invalid("invalid coordinate"));
        }
        chart_check(c, c.initial_x)?;
        if c.physical_bounds.0 < c.physical_bounds.1 {
            chart_check(c, c.physical_bounds.0)?;
            chart_check(c, c.physical_bounds.1)?;
        }
    }
    let mut uniqueness = BTreeSet::new();
    let mut observation_lanes = BTreeSet::new();
    for r in rows {
        if r.id.is_empty()
            || !uniqueness.insert(r.id.clone())
            || r.observation_id.is_empty()
            || !observation_lanes.insert((r.observation_id.clone(), key_lane(r.lane)))
            || !r.target.is_finite()
            || !r.scale.is_finite()
            || r.scale <= 0.0
            || !r.weight.is_finite()
            || r.weight < 0.0
            || !r.price_cage.0.is_finite()
            || !r.price_cage.1.is_finite()
            || r.price_cage.0 > r.price_cage.1
            || (r.stale || r.limit_hit) && r.weight > 0.0
        {
            return Err(invalid("invalid row"));
        }
        if let Some(b) = r.quote_band
            && {
                ![
                    b.bid,
                    b.mid,
                    b.ask,
                    b.bid_weight,
                    b.mid_weight,
                    b.ask_weight,
                ]
                .iter()
                .all(|x| x.is_finite())
                    || b.bid > b.mid
                    || b.mid > b.ask
                    || b.bid_weight < 0.0
                    || b.mid_weight < 0.0
                    || b.ask_weight < 0.0
            }
        {
            return Err(invalid("invalid quote band"));
        }
        if lane_weight(r) < 0.0 || (r.weight > 0.0 && lane_weight(r) == 0.0) {
            return Err(invalid("lane weight"));
        }
        TapeScope::probe(|| evaluator.validate(r, &config.coordinates))?;
    }
    if !rows.iter().any(|r| r.weight > 0.0 && lane_weight(r) > 0.0) {
        return Err(invalid("no positive-weight information"));
    }
    let mut canonical_to_caller: Vec<usize> = (0..rows.len()).collect();
    canonical_to_caller.sort_by(|&a, &b| {
        rows[a]
            .observation_id
            .cmp(&rows[b].observation_id)
            .then(key_lane(rows[a].lane).cmp(&key_lane(rows[b].lane)))
            .then(rows[a].id.cmp(&rows[b].id))
    });
    Ok(PreparedPriceCageMmPanelV17 {
        rows: rows.to_vec(),
        config: config.clone(),
        canonical_to_caller,
        free: config
            .coordinates
            .iter()
            .enumerate()
            .filter_map(|(j, c)| (c.physical_bounds.0 < c.physical_bounds.1).then_some(j))
            .collect(),
        evaluator,
    })
}

fn evaluate_row(
    p: &PreparedPriceCageMmPanelV17<'_>,
    row: &PriceCageMmRowV17,
    x: &[f64],
    columns: &[usize],
    stage: PriceCageMmStageV17,
    fidelity: PriceCageMmFidelityV17,
    work: &mut PriceCageMmWorkV17,
) -> Result<PriceCageMmRowJetV17, PriceCageMmPanelErrorV17> {
    let req = PriceCageMmEvaluationRequestV17 {
        row,
        physical_x: x,
        columns,
        stage,
        fidelity,
        lane: row.lane,
    };
    let limits = work.limits;
    let cap = p.config.work_limits;
    work.limits = PriceCageMmWorkLimitsV17 {
        max_calls: limits.max_calls.min(cap.max_calls),
        max_backend_work: limits.max_backend_work.min(cap.max_backend_work),
        max_total: limits.max_total.min(cap.max_total),
    };
    let result = work
        .charge(1, 0)
        .and_then(|_| TapeScope::probe(|| p.evaluator.evaluate(&req, work)));
    work.limits = limits;
    work.charge(0, 0)?;
    let jet = result?;
    if jet.quote_derivatives.len() != columns.len() {
        return Err(PriceCageMmPanelErrorV17::Shape(
            "row derivative lanes".into(),
        ));
    }
    if !jet.native_quote.is_finite()
        || jet.quote_derivatives.iter().any(|t| match t {
            PriceCageMmTangentV17::Smooth(x) => !x.is_finite(),
            PriceCageMmTangentV17::OneSided { left, right } => {
                !left.is_finite() || !right.is_finite()
            }
            PriceCageMmTangentV17::Unavailable(_) => false,
        })
        || jet.dirty_cash.is_some_and(|v| !v.is_finite())
        || jet.liquidity_cash.is_some_and(|v| !v.is_finite())
    {
        return Err(PriceCageMmPanelErrorV17::NonFinite);
    }
    if jet.native_quote < row.price_cage.0 || jet.native_quote > row.price_cage.1 {
        return Err(invalid("quote outside hard price cage"));
    }
    Ok(jet)
}

pub fn evaluate_price_cage_mm_panel_v17(
    prepared: &PreparedPriceCageMmPanelV17<'_>,
    physical_x: &[f64],
    work: &mut PriceCageMmWorkV17,
) -> Result<PriceCageMmEvaluationV17, PriceCageMmPanelErrorV17> {
    evaluate_at(prepared, physical_x, PriceCageMmFidelityV17::Fit, work)
}

fn evaluate_at(
    prepared: &PreparedPriceCageMmPanelV17<'_>,
    physical_x: &[f64],
    fidelity: PriceCageMmFidelityV17,
    work: &mut PriceCageMmWorkV17,
) -> Result<PriceCageMmEvaluationV17, PriceCageMmPanelErrorV17> {
    if physical_x.len() != prepared.config.coordinates.len() {
        return Err(PriceCageMmPanelErrorV17::Shape(
            "physical coordinates".into(),
        ));
    }
    for (c, &x) in prepared.config.coordinates.iter().zip(physical_x) {
        chart_check(c, x)?;
    }
    let mut jets: Vec<Option<PriceCageMmRowJetV17>> =
        (0..prepared.rows.len()).map(|_| None).collect();
    let mut residuals = vec![0.0; prepared.rows.len()];
    let mut losses = Vec::new();
    for &i in &prepared.canonical_to_caller {
        let row = &prepared.rows[i];
        let cols = if row.weight > 0.0 {
            &prepared.free[..]
        } else {
            &[]
        };
        let mut jet = evaluate_row(
            prepared,
            row,
            physical_x,
            cols,
            PriceCageMmStageV17::FullQuote,
            fidelity,
            work,
        )?;
        let mut all = vec![PriceCageMmTangentV17::Smooth(0.0); prepared.config.coordinates.len()];
        for (&j, t) in cols.iter().zip(jet.quote_derivatives) {
            all[j] = t;
        }
        jet.quote_derivatives = all;
        let r = lane_loss(row, jet.native_quote)?;
        residuals[i] = r;
        if row.weight > 0.0 && lane_weight(row) > 0.0 {
            let delta = prepared.config.huber_delta.unwrap_or(f64::INFINITY);
            losses.push(weighted_huber_loss(r, delta, row.weight, lane_weight(row)));
        }
        jets[i] = Some(jet);
    }
    for (j, c) in prepared.config.coordinates.iter().enumerate() {
        if c.prior_precision > 0.0 {
            losses.push(prior_loss(
                physical_x[j],
                c.prior_center_x,
                c.prior_precision,
                c.scale_x,
            ));
        }
    }
    let objective = panel::stable_sum(losses).map_err(numerical_error)?;
    Ok(PriceCageMmEvaluationV17 {
        row_ids: prepared.rows.iter().map(|r| r.id.clone()).collect(),
        physical_x: physical_x.to_vec(),
        rows: jets.into_iter().flatten().collect(),
        standardized_residuals: residuals,
        objective,
    })
}

fn smooth(
    jet: &PriceCageMmRowJetV17,
    row_id: &str,
    j: usize,
) -> Result<f64, PriceCageMmPanelErrorV17> {
    match &jet.quote_derivatives[j] {
        PriceCageMmTangentV17::Smooth(v) => finite(*v),
        PriceCageMmTangentV17::OneSided { .. } => {
            Err(PriceCageMmPanelErrorV17::DerivativeUnavailable {
                row: row_id.into(),
                column: j,
                reason: PriceCageMmUnavailableV17::BandBoundary,
            })
        }
        PriceCageMmTangentV17::Unavailable(reason) => {
            Err(PriceCageMmPanelErrorV17::DerivativeUnavailable {
                row: row_id.into(),
                column: j,
                reason: reason.clone(),
            })
        }
    }
}
fn active(row: &PriceCageMmRowV17, q: f64) -> bool {
    match row.lane {
        PriceCageMmQuoteLaneV17::Bid => q < lane_target(row),
        PriceCageMmQuoteLaneV17::Ask => q > lane_target(row),
        PriceCageMmQuoteLaneV17::Mid => true,
    }
}
struct PriceCageMmSystemV17 {
    indices: Vec<usize>,
    data: Vec<Vec<f64>>,
    augmented: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    projected: f64,
}
fn system(
    p: &PreparedPriceCageMmPanelV17<'_>,
    e: &PriceCageMmEvaluationV17,
    interval: bool,
) -> Result<PriceCageMmSystemV17, PriceCageMmPanelErrorV17> {
    let free = &p.free;
    let mut indices = Vec::new();
    let mut data = Vec::new();
    let mut aug = Vec::new();
    let mut rhs = Vec::new();
    for &i in &p.canonical_to_caller {
        let row = &p.rows[i];
        if row.weight == 0.0 || (!interval && !active(row, e.rows[i].native_quote)) {
            continue;
        }
        let r = e.standardized_residuals[i];
        let scale = panel::robust_scale(r, p.config.huber_delta);
        let weight = row.weight.sqrt() * lane_weight(row).sqrt();
        let base: Vec<_> = free
            .iter()
            .map(|&j| {
                finite(panel::panel_jacobian(
                    weight,
                    smooth(&e.rows[i], &row.id, j)?,
                    p.config.coordinates[j].scale_x,
                    row.scale,
                ))
            })
            .collect::<Result<_, _>>()?;
        indices.push(i);
        aug.push(base.iter().map(|v| v * scale).collect());
        data.push(base);
        rhs.push(finite(panel::panel_jacobian(-weight, scale, r, 1.0))?);
    }
    for (k, &j) in free.iter().enumerate() {
        let c = &p.config.coordinates[j];
        let mut r = vec![0.0; free.len()];
        r[k] = c.prior_precision.sqrt();
        aug.push(r);
        rhs.push(finite(panel::prior_rhs(
            c.prior_precision,
            e.physical_x[j],
            c.prior_center_x,
            c.scale_x,
        ))?);
    }
    let grad: Vec<f64> = (0..free.len())
        .map(|k| {
            panel::stable_sum(aug.iter().zip(&rhs).map(|(r, b)| -r[k] * b)).map_err(numerical_error)
        })
        .collect::<Result<_, _>>()?;
    let projected: Vec<f64> = free
        .iter()
        .enumerate()
        .map(|(k, &j)| {
            let x = e.physical_x[j];
            let (lo, hi) = p.config.coordinates[j].physical_bounds;
            if x == lo {
                grad[k].min(0.0)
            } else if x == hi {
                grad[k].max(0.0)
            } else {
                grad[k]
            }
        })
        .collect();
    Ok(PriceCageMmSystemV17 {
        indices,
        data,
        augmented: aug,
        rhs,
        projected: norm(&projected)?,
    })
}

pub fn calibrate_price_cage_mm_panel_v17(
    prepared: &PreparedPriceCageMmPanelV17<'_>,
    work: &mut PriceCageMmWorkV17,
) -> Result<PriceCageMmFitReportV17, PriceCageMmPanelErrorV17> {
    let free = &prepared.free;
    let mut e = evaluate_price_cage_mm_panel_v17(
        prepared,
        &prepared
            .config
            .coordinates
            .iter()
            .map(|c| c.initial_x)
            .collect::<Vec<_>>(),
        work,
    )?;
    let mut damping = prepared.config.initial_damping;
    let mut it = 0;
    let mut trials = 0;
    let mut termination = PriceCageMmTerminationV17::IterationLimit;
    let mut sys = system(prepared, &e, false)?;
    loop {
        let aug = &sys.augmented;
        let rhs = &sys.rhs;
        let projected = sys.projected;
        if free.is_empty() {
            termination = PriceCageMmTerminationV17::AllPinned;
            break;
        }
        if projected <= prepared.config.gradient_tolerance {
            termination = PriceCageMmTerminationV17::ProjectedStationarity;
            break;
        }
        if it >= prepared.config.max_iterations {
            break;
        }
        it += 1;
        let h = panel::damping_diagonal(aug, free.len()).map_err(numerical_error)?;
        let mut accepted = false;
        for _ in 0..prepared.config.max_trials_per_iteration {
            let mut a = aug.clone();
            let mut b = rhs.clone();
            for (k, &v) in h.iter().enumerate() {
                let mut r = vec![0.0; free.len()];
                r[k] = finite(damping * v)?.sqrt();
                a.push(r);
                b.push(0.0);
            }
            let step = factor(&a)?.solve(&b, prepared.config.singular_relative_tolerance);
            let mut trial = e.physical_x.clone();
            let mut realized = Vec::new();
            for (k, &j) in free.iter().enumerate() {
                let c = &prepared.config.coordinates[j];
                trial[j] = finite(trial[j] + c.scale_x * step[k])?
                    .clamp(c.physical_bounds.0, c.physical_bounds.1);
                chart_check(c, trial[j])?;
                realized.push((trial[j] - e.physical_x[j]) / c.scale_x);
            }
            if norm(&realized)? <= prepared.config.step_tolerance {
                termination = PriceCageMmTerminationV17::Stagnation;
                break;
            }
            trials += 1;
            let candidate = match evaluate_price_cage_mm_panel_v17(prepared, &trial, work) {
                Ok(v) => v,
                Err(e @ PriceCageMmPanelErrorV17::Pricing(CbPricingError::ResourceLimit(_))) => {
                    return Err(e);
                }
                Err(
                    PriceCageMmPanelErrorV17::InvalidInput(_)
                    | PriceCageMmPanelErrorV17::Pricing(_),
                ) => {
                    damping = finite(damping * 10.0)?;
                    continue;
                }
                Err(e) => return Err(e),
            };
            let actual = e.objective - candidate.objective;
            if actual > 0.0 {
                e = candidate;
                sys = system(prepared, &e, false)?;
                damping = finite(damping * 0.5)?.max(f64::MIN_POSITIVE);
                accepted = true;
                break;
            }
            damping = finite(damping * 10.0)?;
        }
        if !accepted {
            if termination != PriceCageMmTerminationV17::Stagnation {
                termination = PriceCageMmTerminationV17::NoDescent;
            }
            break;
        }
    }
    let factors = factors(&sys)?;
    if prepared.config.validate_refinement {
        evaluate_at(
            prepared,
            &e.physical_x,
            PriceCageMmFidelityV17::Refined,
            work,
        )?;
    }
    Ok(fit_report(
        prepared,
        e,
        &factors,
        (it, trials, termination),
        work,
    ))
}

fn factor(a: &[Vec<f64>]) -> Result<DataSvd, PriceCageMmPanelErrorV17> {
    DataSvd::checked(a).map_err(|e| PriceCageMmPanelErrorV17::Factorization(e.to_string()))
}

struct Factors {
    data: DataSvd,
    effective: Option<DataSvd>,
}

fn factors(sys: &PriceCageMmSystemV17) -> Result<Factors, PriceCageMmPanelErrorV17> {
    let effective = &sys.augmented[..sys.data.len()];
    Ok(Factors {
        data: factor(&sys.data)?,
        effective: (effective != sys.data)
            .then(|| factor(effective))
            .transpose()?,
    })
}

fn same_price(a: f64, b: f64) -> bool {
    (a - b).abs() <= f64::EPSILON * a.abs().max(b.abs())
}

fn fit_report(
    prepared: &PreparedPriceCageMmPanelV17<'_>,
    e: PriceCageMmEvaluationV17,
    factors: &Factors,
    (it, trials, termination): (usize, usize, PriceCageMmTerminationV17),
    work: &PriceCageMmWorkV17,
) -> PriceCageMmFitReportV17 {
    let data = factors.data.singular_values();
    let robust = factors
        .effective
        .as_ref()
        .unwrap_or(&factors.data)
        .singular_values();
    let rank = |s: &[f64]| {
        panel::observable_rank(
            s,
            prepared.config.singular_absolute_tolerance,
            prepared.config.singular_relative_tolerance,
        )
    };
    let robust_cond = robust
        .last()
        .map(|lo| robust[0] / lo)
        .filter(|v| v.is_finite());
    let mut model_bands = Vec::with_capacity(prepared.rows.len());
    let mut cages = Vec::with_capacity(prepared.rows.len());
    let mut bands = Vec::with_capacity(prepared.rows.len());
    for (i, row) in prepared.rows.iter().enumerate() {
        let q = e.rows[i].native_quote;
        let cage = if same_price(q, row.price_cage.0) {
            Some(PriceCageMmActiveSideV17::Lower)
        } else if same_price(q, row.price_cage.1) {
            Some(PriceCageMmActiveSideV17::Upper)
        } else {
            None
        };
        let t = lane_target(row);
        let bs = if same_price(q, t) && !matches!(row.lane, PriceCageMmQuoteLaneV17::Mid) {
            Some(if matches!(row.lane, PriceCageMmQuoteLaneV17::Bid) {
                PriceCageMmActiveSideV17::Lower
            } else {
                PriceCageMmActiveSideV17::Upper
            })
        } else {
            None
        };
        cages.push(cage);
        bands.push(bs);
        let b = row.quote_band.unwrap_or(PriceCageMmBandV17 {
            bid: q,
            mid: q,
            ask: q,
            bid_weight: 1.0,
            mid_weight: 1.0,
            ask_weight: 1.0,
        });
        model_bands.push(match row.lane {
            PriceCageMmQuoteLaneV17::Bid => PriceCageMmBandV17 { bid: q, ..b },
            PriceCageMmQuoteLaneV17::Mid => PriceCageMmBandV17 { mid: q, ..b },
            PriceCageMmQuoteLaneV17::Ask => PriceCageMmBandV17 { ask: q, ..b },
        });
    }
    PriceCageMmFitReportV17 {
        physical_fit: e.physical_x.clone(),
        model_bands,
        active_coordinate_bounds: prepared
            .config
            .coordinates
            .iter()
            .zip(&e.physical_x)
            .map(|(c, &x)| x == c.physical_bounds.0 || x == c.physical_bounds.1)
            .collect(),
        active_quote_cage_sides: cages,
        active_band_sides: bands,
        standardized_residuals: e.standardized_residuals.clone(),
        data_singular_values: data.to_vec(),
        data_rank: rank(data),
        robust_effective_singular_values: robust.to_vec(),
        robust_effective_rank: rank(robust),
        robust_effective_condition: robust_cond,
        objective: e.objective,
        converged: termination == PriceCageMmTerminationV17::ProjectedStationarity
            || termination == PriceCageMmTerminationV17::AllPinned,
        iterations: it,
        trial_evaluations: trials,
        termination,
        work: work.clone(),
        quote_risk: None,
        evaluation: e,
    }
}

fn verify_fit(
    p: &PreparedPriceCageMmPanelV17<'_>,
    fit: &PriceCageMmFitReportV17,
    work: &mut PriceCageMmWorkV17,
) -> Result<(PriceCageMmSystemV17, Factors), PriceCageMmPanelErrorV17> {
    let m = p.rows.len();
    let n = p.config.coordinates.len();
    let e = &fit.evaluation;
    if e.row_ids.iter().ne(p.rows.iter().map(|r| &r.id))
        || fit.physical_fit.len() != n
        || e.physical_x != fit.physical_fit
        || e.rows.len() != m
        || e.rows.iter().any(|r| r.quote_derivatives.len() != n)
        || e.standardized_residuals.len() != m
        || fit.standardized_residuals.len() != m
        || fit.model_bands.len() != m
        || fit.active_coordinate_bounds.len() != n
        || fit.active_band_sides.len() != m
        || fit.active_quote_cage_sides.len() != m
    {
        return Err(PriceCageMmPanelErrorV17::Shape(
            "fit does not match prepared panel".into(),
        ));
    }
    let fresh = evaluate_price_cage_mm_panel_v17(p, &fit.physical_fit, work)?;
    if fresh != *e {
        return Err(invalid("fit quotes or derivatives disagree with evaluator"));
    }
    let sys = system(p, &fresh, false)?;
    let factors = factors(&sys)?;
    use PriceCageMmTerminationV17 as T;
    let stationary = sys.projected <= p.config.gradient_tolerance;
    let valid_reason = match fit.termination {
        T::AllPinned => p.free.is_empty() && fit.iterations == 0,
        T::ProjectedStationarity => !p.free.is_empty() && stationary,
        T::IterationLimit => !stationary && fit.iterations == p.config.max_iterations,
        T::Stagnation | T::NoDescent => !stationary && fit.iterations > 0,
    };
    if !valid_reason
        || fit.iterations > p.config.max_iterations
        || fit.trial_evaluations
            > fit
                .iterations
                .saturating_mul(p.config.max_trials_per_iteration)
        || (fit.iterations == 0
            && fit
                .physical_fit
                .iter()
                .ne(p.config.coordinates.iter().map(|c| &c.initial_x)))
        || *fit
            != fit_report(
                p,
                fresh,
                &factors,
                (fit.iterations, fit.trial_evaluations, fit.termination),
                &fit.work,
            )
    {
        return Err(invalid("stale or inconsistent fit report"));
    }
    Ok((sys, factors))
}

fn active_side(
    p: &PreparedPriceCageMmPanelV17<'_>,
    sides: &[Option<PriceCageMmActiveSideV17>],
) -> bool {
    p.rows
        .iter()
        .zip(sides)
        .any(|(r, s)| r.weight > 0.0 && s.is_some())
}

fn gate(
    values: &[f64],
    n: usize,
    cfg: &PriceCageMmRiskConfigV17,
) -> Result<Option<f64>, PriceCageMmRiskAvailabilityV17> {
    if n == 0
        || panel::observable_rank(
            values,
            cfg.singular_absolute_tolerance,
            cfg.singular_relative_tolerance,
        ) != n
    {
        return Err(PriceCageMmRiskAvailabilityV17::RankDeficient);
    }
    let hi = values[0];
    let lo = values[n - 1];
    let c = hi / lo;
    if !c.is_finite() || c > cfg.max_condition {
        return Err(PriceCageMmRiskAvailabilityV17::IllConditioned);
    }
    Ok(Some(c))
}

pub fn checked_price_cage_mm_quote_risk_v17(
    prepared: &PreparedPriceCageMmPanelV17<'_>,
    fit: &PriceCageMmFitReportV17,
    config: &PriceCageMmRiskConfigV17,
) -> Result<PriceCageMmQuoteRiskV17, PriceCageMmPanelErrorV17> {
    if !config.standardized_quote_tolerance.is_finite()
        || config.standardized_quote_tolerance <= 0.0
        || !config.singular_absolute_tolerance.is_finite()
        || config.singular_absolute_tolerance <= 0.0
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
    if let PriceCageMmRiskMethodV17::FrozenHuberGaussNewton { ridge } = config.method
        && (!ridge.is_finite() || ridge < 0.0)
    {
        return Err(invalid("invalid ridge"));
    }
    let (mut sys, mut svd) = verify_fit(
        prepared,
        fit,
        &mut PriceCageMmWorkV17::new(prepared.config.work_limits),
    )?;
    let mut out = PriceCageMmQuoteRiskV17 {
        method: config.method,
        availability: PriceCageMmRiskAvailabilityV17::Available,
        lane_major: Vec::new(),
        singular_values: fit.data_singular_values.clone(),
        condition: None,
        robust_effective_singular_values: fit.robust_effective_singular_values.clone(),
        robust_effective_condition: fit.robust_effective_condition,
        scaled_backward_residual: None,
    };
    let free = &prepared.free;
    if free.is_empty() {
        out.availability = PriceCageMmRiskAvailabilityV17::NoFreeCoordinates;
        return Ok(out);
    }
    if !fit.converged {
        out.availability = PriceCageMmRiskAvailabilityV17::Nonconverged;
        return Ok(out);
    }
    use PriceCageMmRiskAvailabilityV17 as A;
    use PriceCageMmRiskMethodV17 as Method;
    if free.iter().any(|&j| fit.active_coordinate_bounds[j])
        || active_side(prepared, &fit.active_quote_cage_sides)
    {
        out.availability = A::ActiveSetBoundary;
        return Ok(out);
    }
    if active_side(prepared, &fit.active_band_sides) {
        out.availability = A::BandBoundary;
        return Ok(out);
    }
    if prepared
        .rows
        .iter()
        .zip(&fit.standardized_residuals)
        .any(|(row, r)| row.weight > 0.0 && r.abs() > config.standardized_quote_tolerance)
    {
        out.availability = A::Nonexact;
        return Ok(out);
    }
    let interval = matches!(config.method, Method::IntervalActiveSet);
    let exact = matches!(config.method, Method::ExactSquareIft);
    let inactive = prepared
        .rows
        .iter()
        .enumerate()
        .any(|(i, row)| row.weight > 0.0 && !active(row, fit.evaluation.rows[i].native_quote));
    if interval && inactive {
        // Only interval risk includes slack inequalities in the response matrix.
        sys = match system(prepared, &fit.evaluation, true) {
            Ok(sys) => sys,
            Err(PriceCageMmPanelErrorV17::DerivativeUnavailable { .. }) => {
                out.availability = A::Nonsmooth;
                return Ok(out);
            }
            Err(e) => return Err(e),
        };
        svd = factors(&sys)?;
        out.singular_values = svd.data.singular_values().to_vec();
    }
    let cfg = &prepared.config;
    let rows = &sys.indices;
    if cfg.huber_delta.is_some_and(|d| {
        rows.iter()
            .any(|&i| fit.standardized_residuals[i].abs() == d)
    }) {
        out.availability = A::Nonsmooth;
        return Ok(out);
    }
    match gate(&out.singular_values, free.len(), config) {
        Ok(v) => out.condition = v,
        Err(a) => {
            out.availability = a;
            return Ok(out);
        }
    }
    if exact
        && (inactive
            || rows.len() != free.len()
            || free
                .iter()
                .any(|&j| cfg.coordinates[j].prior_precision > 0.0)
            || cfg.huber_delta.is_some_and(|d| {
                rows.iter()
                    .any(|&i| fit.standardized_residuals[i].abs() >= d)
            }))
    {
        out.availability = A::Nonexact;
        return Ok(out);
    }
    let frozen = matches!(config.method, Method::FrozenHuberGaussNewton { .. });
    let (a, factor) = if frozen {
        match gate(&out.robust_effective_singular_values, free.len(), config) {
            Ok(v) => out.robust_effective_condition = v,
            Err(a) => {
                out.availability = a;
                return Ok(out);
            }
        }
        (
            &sys.augmented[..rows.len()],
            svd.effective.as_ref().unwrap_or(&svd.data),
        )
    } else {
        (&sys.data[..], &svd.data)
    };
    let diagonal: Vec<_> = free
        .iter()
        .map(|&j| match config.method {
            Method::FrozenHuberGaussNewton { ridge } => {
                finite(cfg.coordinates[j].prior_precision + ridge)
            }
            _ => Ok(0.0),
        })
        .collect::<Result<_, _>>()?;
    let xs: Vec<_> = free.iter().map(|&j| cfg.coordinates[j].scale_x).collect();
    let qs: Vec<_> = rows
        .iter()
        .map(|&i| {
            let scale = if frozen {
                panel::robust_scale(fit.standardized_residuals[i], cfg.huber_delta)
            } else {
                1.0
            };
            let row = &prepared.rows[i];
            ScaledJetCoeff::from_f64(row.weight.sqrt()) * lane_weight(row).sqrt() * scale
                / row.scale
        })
        .collect();
    let (columns, worst) = panel::quote_projection(
        a,
        factor,
        &diagonal,
        &xs,
        &qs,
        config.singular_relative_tolerance,
        exact,
    )
    .map_err(numerical_error)?;
    let mut caller: Vec<_> = rows.iter().copied().zip(columns).collect();
    caller.sort_unstable_by_key(|(i, _)| *i);
    for (i, column) in caller {
        let row = &prepared.rows[i];
        let slack = interval && !active(row, fit.evaluation.rows[i].native_quote);
        for (&j, v) in free.iter().zip(column) {
            let value = if slack {
                PriceCageMmRiskValueV17::Interval {
                    lower: -v.abs(),
                    upper: v.abs(),
                }
            } else {
                PriceCageMmRiskValueV17::Point(v)
            };
            out.lane_major.push(PriceCageMmRiskSensitivityV17 {
                row_id: row.id.clone(),
                lane: row.lane,
                column: j,
                value,
            });
        }
        for (j, c) in cfg.coordinates.iter().enumerate() {
            if c.physical_bounds.0 == c.physical_bounds.1 {
                out.lane_major.push(PriceCageMmRiskSensitivityV17 {
                    row_id: row.id.clone(),
                    lane: row.lane,
                    column: j,
                    value: PriceCageMmRiskValueV17::Point(0.0),
                });
            }
        }
    }
    out.scaled_backward_residual = Some(worst);
    if worst > config.backward_tolerance {
        out.availability = PriceCageMmRiskAvailabilityV17::ExcessiveBackwardError;
        out.lane_major.clear();
    }
    Ok(out)
}

fn stage_quote(
    p: &PreparedPriceCageMmPanelV17<'_>,
    row: &PriceCageMmRowV17,
    x: &[f64],
    stage: PriceCageMmStageV17,
    work: &mut PriceCageMmWorkV17,
) -> Result<f64, PriceCageMmPanelErrorV17> {
    let jet = evaluate_row(p, row, x, &[], stage, PriceCageMmFidelityV17::Refined, work)?;
    jet.dirty_cash
        .ok_or_else(|| PriceCageMmPanelErrorV17::Unsupported("basis requires dirty cash".into()))
}
pub fn attribute_price_cage_mm_basis_v17(
    prepared: &PreparedPriceCageMmPanelV17<'_>,
    fit: &PriceCageMmFitReportV17,
    row_id: &str,
    strip: Option<&PriceCageMmDebtStripV17>,
    work: &mut PriceCageMmWorkV17,
) -> Result<PriceCageMmBasisV17, PriceCageMmPanelErrorV17> {
    let i = prepared
        .rows
        .iter()
        .position(|r| r.id == row_id)
        .ok_or_else(|| invalid("unknown basis row"))?;
    verify_fit(prepared, fit, work)?;
    if !fit.converged
        || prepared
            .free
            .iter()
            .any(|&j| fit.active_coordinate_bounds[j])
        || active_side(prepared, &fit.active_quote_cage_sides)
        || active_side(prepared, &fit.active_band_sides)
    {
        return Err(invalid("basis requires an interior converged fit"));
    }
    let stages = [
        PriceCageMmStageV17::DebtFloor,
        PriceCageMmStageV17::ExecutableMid,
        PriceCageMmStageV17::BidCage,
        PriceCageMmStageV17::AskCage,
        PriceCageMmStageV17::QueueWedge,
        PriceCageMmStageV17::LiquidityWedge,
        PriceCageMmStageV17::FullQuote,
    ];
    let mut vals = [0.0; 7];
    for (k, s) in stages.into_iter().enumerate() {
        vals[k] = stage_quote(prepared, &prepared.rows[i], &fit.physical_fit, s, work)?;
    }
    let fitted_full = fit.evaluation.rows[i]
        .dirty_cash
        .ok_or_else(|| PriceCageMmPanelErrorV17::Unsupported("fit has no dirty cash".into()))?;
    let scale = fitted_full.abs().max(vals[6].abs());
    if (fitted_full - vals[6]).abs() > 128.0 * f64::EPSILON * scale {
        return Err(invalid("basis full stage differs from fitted full value"));
    }
    let mut wedges = [PriceCageMmTwofoldV17::default(); 6];
    for k in 0..6 {
        wedges[k] = two_diff(vals[k + 1], vals[k])?;
    }
    let closure: PriceCageMmTwofoldV17 = panel::expansion_sum(
        [vals[0], -vals[6]]
            .into_iter()
            .chain(wedges.iter().flat_map(|w| [w.hi, w.lo])),
    )
    .map_err(numerical_error)?
    .into();
    if finite(closure.hi + closure.lo)?.abs() > 128.0 * f64::EPSILON * norm(&vals)? {
        return Err(PriceCageMmPanelErrorV17::Factorization(
            "basis closure failed".into(),
        ));
    }
    let spread = strip.map(|s| {
        let oas = match panel::spread_stages(
            &s.times,
            &s.discounted_promised_cash,
            s.bracket,
            s.root_tolerance,
            &vals,
        ) {
            Ok(v) => v,
            Err((stage, reason)) => {
                return PriceCageMmSpreadBasisV17::Unavailable { stage, reason };
            }
        };
        let mut ws = [PriceCageMmTwofoldV17::default(); 6];
        for k in 0..6 {
            match two_diff(oas[k + 1], oas[k]) {
                Ok(wedge) => ws[k] = wedge,
                Err(_) => {
                    return PriceCageMmSpreadBasisV17::Unavailable {
                        stage: k,
                        reason: "nonfinite OAS wedge".into(),
                    };
                }
            }
        }
        PriceCageMmSpreadBasisV17::Available {
            stages: oas,
            wedges: ws,
        }
    });
    Ok(PriceCageMmBasisV17 {
        row_id: row_id.into(),
        stages: vals,
        wedges,
        closure_residual: closure,
        spread_basis: spread,
    })
}
