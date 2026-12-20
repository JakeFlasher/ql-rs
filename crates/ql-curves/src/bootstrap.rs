use crate::curves::{
    DiscountCurve, DiscountCurveSlice, MeetingDateJumpOisCurve, YieldTermStructure,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope, TapeVar};
use ql_time::{Date, DayCounter, Frequency, Period};
use std::{any::Any, sync::Arc};
use thiserror::Error;

#[inline]
fn curve_time(dc: &DayCounter, reference_date: Date, date: Date) -> f64 {
    dc.year_fraction(reference_date, date, None, None)
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum BootstrapError {
    #[error("invalid bootstrap input")]
    InvalidInput,
    #[error("solver error: {0}")]
    Solver(String),
}
pub trait CalibrationHelper<T: Real = f64>: Send + Sync {
    fn residual(&self, curve: &impl YieldTermStructure<T>) -> T;
    fn quote(&self) -> f64;
}
#[derive(Debug, Clone, PartialEq)]
pub struct DepositInstrument {
    pub start: Date,
    pub end: Date,
    pub quote: f64,
    pub day_counter: DayCounter,
}
impl DepositInstrument {
    pub fn new(start: Date, end: Date, quote: f64, day_counter: DayCounter) -> Self {
        Self {
            start,
            end,
            quote,
            day_counter,
        }
    }
    pub fn par_rate<T: Real>(&self, c: &impl YieldTermStructure<T>) -> T {
        (c.discount_factor(curve_time(
            &self.day_counter,
            c.reference_date(),
            self.start,
        )) / c.discount_factor(curve_time(&self.day_counter, c.reference_date(), self.end))
            - T::one())
            / self
                .day_counter
                .year_fraction(self.start, self.end, None, None)
    }
}
impl<T: Real> CalibrationHelper<T> for DepositInstrument {
    fn residual(&self, c: &impl YieldTermStructure<T>) -> T {
        self.par_rate(c) - self.quote
    }
    fn quote(&self) -> f64 {
        self.quote
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct FraInstrument {
    pub fixing_start: Date,
    pub fixing_end: Date,
    pub quote: f64,
    pub day_counter: DayCounter,
}
impl FraInstrument {
    pub fn par_rate<T: Real>(&self, c: &impl YieldTermStructure<T>) -> T {
        let t1 = curve_time(&self.day_counter, c.reference_date(), self.fixing_start);
        let t2 = curve_time(&self.day_counter, c.reference_date(), self.fixing_end);
        (c.discount_factor(t1) / c.discount_factor(t2) - T::one())
            / self
                .day_counter
                .year_fraction(self.fixing_start, self.fixing_end, None, None)
    }
}
impl<T: Real> CalibrationHelper<T> for FraInstrument {
    fn residual(&self, c: &impl YieldTermStructure<T>) -> T {
        self.par_rate(c) - self.quote
    }
    fn quote(&self) -> f64 {
        self.quote
    }
}
/// Anchor month rolls at the start so a short February never shifts later coupons.
pub(crate) fn swap_periods(
    start: Date,
    end: Date,
    frequency: Frequency,
) -> impl Iterator<Item = (Date, Date)> {
    let period = Period::from(frequency);
    let mut months = 0;
    let mut prev = start;
    std::iter::from_fn(move || {
        if prev >= end {
            return None;
        }
        let next = if period.months() == 0 {
            prev.add_period(period, false)
        } else {
            months += period.months();
            start.add_months(months, false)
        }
        .min(end);
        (next > prev).then(|| (std::mem::replace(&mut prev, next), next))
    })
}

fn single_curve_swap_par_rate<T: Real>(
    start: Date,
    end: Date,
    frequency: Frequency,
    day_counter: &DayCounter,
    c: &impl YieldTermStructure<T>,
) -> T {
    let mut ann = T::zero();
    for (prev, next) in swap_periods(start, end, frequency) {
        let tau = day_counter.year_fraction(prev, next, None, None);
        let t = curve_time(day_counter, c.reference_date(), next);
        ann += c.discount_factor(t) * tau;
    }
    let p0 = c.discount_factor(curve_time(day_counter, c.reference_date(), start));
    let pe = c.discount_factor(curve_time(day_counter, c.reference_date(), end));
    (p0 - pe) / ann
}
fn single_curve_swap_residual<T: Real>(
    start: Date,
    end: Date,
    frequency: Frequency,
    day_counter: &DayCounter,
    fixed_rate: f64,
    c: &impl YieldTermStructure<T>,
) -> T {
    single_curve_swap_par_rate(start, end, frequency, day_counter, c) - fixed_rate
}

#[derive(Debug, Clone, PartialEq)]
pub struct OisSwapInstrument {
    pub start: Date,
    pub end: Date,
    pub fixed_rate: f64,
    pub frequency: Frequency,
    pub day_counter: DayCounter,
}
impl OisSwapInstrument {
    pub fn par_rate<T: Real>(&self, c: &impl YieldTermStructure<T>) -> T {
        single_curve_swap_par_rate(self.start, self.end, self.frequency, &self.day_counter, c)
    }
}
impl<T: Real> CalibrationHelper<T> for OisSwapInstrument {
    fn residual(&self, c: &impl YieldTermStructure<T>) -> T {
        single_curve_swap_residual(
            self.start,
            self.end,
            self.frequency,
            &self.day_counter,
            self.fixed_rate,
            c,
        )
    }
    fn quote(&self) -> f64 {
        self.fixed_rate
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct IrsSwapInstrument {
    pub start: Date,
    pub end: Date,
    pub fixed_rate: f64,
    pub frequency: Frequency,
    pub day_counter: DayCounter,
}
impl<T: Real> CalibrationHelper<T> for IrsSwapInstrument {
    fn residual(&self, c: &impl YieldTermStructure<T>) -> T {
        single_curve_swap_residual(
            self.start,
            self.end,
            self.frequency,
            &self.day_counter,
            self.fixed_rate,
            c,
        )
    }
    fn quote(&self) -> f64 {
        self.fixed_rate
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct BasisSwapInstrument {
    pub start: Date,
    pub end: Date,
    pub spread: f64,
    pub day_counter: DayCounter,
}
impl BasisSwapInstrument {
    pub fn par_spread<T: Real>(&self, c: &impl YieldTermStructure<T>) -> T {
        let t1 = curve_time(&self.day_counter, c.reference_date(), self.start);
        let t2 = curve_time(&self.day_counter, c.reference_date(), self.end);
        (c.discount_factor(t1) / c.discount_factor(t2) - T::one())
            / self
                .day_counter
                .year_fraction(self.start, self.end, None, None)
    }
}
impl<T: Real> CalibrationHelper<T> for BasisSwapInstrument {
    fn residual(&self, c: &impl YieldTermStructure<T>) -> T {
        self.par_spread(c) - self.spread
    }
    fn quote(&self) -> f64 {
        self.spread
    }
}

pub fn bootstrap_piecewise_curve(
    reference_date: Date,
    times: &[f64],
    quotes: &[f64],
) -> Result<DiscountCurve<f64>, BootstrapError> {
    if times.len() != quotes.len()
        || times.is_empty()
        || times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || times.windows(2).any(|w| w[1] <= w[0])
        || quotes.iter().any(|q| !q.is_finite())
    {
        return Err(BootstrapError::InvalidInput);
    }
    let mut ds = Vec::with_capacity(times.len());
    let mut ann_prev = 0.0;
    let mut prev_t = 0.0;
    for (&t, &q) in times.iter().zip(quotes) {
        let d = if t <= 1.0 {
            1.0 / (1.0 + q * t)
        } else {
            // Sequential par-swap bootstrap on the supplied payment grid:
            // q * sum(delta_j P_j) + P_i = 1.  All prior discount factors
            // are already calibrated, leaving a one-dimensional linear
            // solve for the current pillar.
            let tau = t - prev_t;
            (1.0 - q * ann_prev) / (1.0 + q * tau)
        };
        if !d.is_finite() || d <= 0.0 {
            return Err(BootstrapError::Solver(
                "non-positive discount factor".into(),
            ));
        }
        ds.push(d);
        ann_prev += d * (t - prev_t);
        prev_t = t;
    }
    Ok(DiscountCurve::new(reference_date, times.to_vec(), ds))
}
pub fn bootstrap_global_multicurve(
    reference_date: Date,
    times: &[f64],
    quotes: &[f64],
) -> Result<DiscountCurve<f64>, BootstrapError> {
    bootstrap_piecewise_curve(reference_date, times, quotes)
}
pub type SingleCurveJet2Evaluator =
    Arc<dyn Fn(&DiscountCurve<Dual2<2>>, Dual2<2>) -> Dual2<2> + Send + Sync>;
pub type SingleCurveYtsJet2Evaluator =
    Arc<dyn Fn(&dyn YieldTermStructure<Dual2<2>>, Dual2<2>) -> Dual2<2> + Send + Sync>;
type MultiCurveJet2Fn = Arc<
    dyn Fn(&DiscountCurve<Dual2<2>>, &DiscountCurve<Dual2<2>>, Dual2<2>) -> Dual2<2> + Send + Sync,
>;

#[derive(Clone)]
enum RetainedRowJet2 {
    Single(SingleCurveJet2Evaluator),
    Multi(MultiCurveJet2Fn),
}

impl std::fmt::Debug for RetainedRowJet2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Single(_) => f.write_str("RetainedRowJet2::Single(..)"),
            Self::Multi(_) => f.write_str("RetainedRowJet2::Multi(..)"),
        }
    }
}

impl std::panic::RefUnwindSafe for RetainedRowJet2 {}
impl std::panic::UnwindSafe for RetainedRowJet2 {}

#[derive(Debug, Clone, PartialEq)]
struct CalibratedSystemSnapshot {
    parameters: Vec<f64>,
    quotes: Vec<f64>,
    curve_refs: Vec<Date>,
    curve_times: Vec<Vec<f64>>,
    curve_discounts: Vec<Vec<f64>>,
    ois_pillars: usize,
    j_theta: DMatrix<f64>,
    j_q: DMatrix<f64>,
}

#[derive(Debug, Clone)]
pub struct CalibratedCurveSystem {
    pub parameters: Vec<f64>,
    pub quotes: Vec<f64>,
    pub curves: Vec<DiscountCurve<f64>>,
    pub sensitivity: IftSystemSensitivity,
    /// Calibration instruments retained so second-order quote curvature can
    /// include the implicit-function constraint Hessians.
    pub instruments: Vec<RateInstrumentSpec>,
    pub ois_pillars: usize,
    row_jets: Vec<Option<RetainedRowJet2>>,
    snapshot: Option<CalibratedSystemSnapshot>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RateInstrumentKind {
    Deposit(DepositInstrument),
    Fra(FraInstrument),
    OisSwap(OisSwapInstrument),
    IrsSwap(IrsSwapInstrument),
    BasisSwap(BasisSwapInstrument),
}

#[derive(Debug, Clone, PartialEq)]
pub struct RateInstrumentSpec {
    pub kind: RateInstrumentKind,
    pub reference_date: Date,
    pub ois_times: Vec<f64>,
    pub fwd_times: Vec<f64>,
}

impl RateInstrumentSpec {
    fn residual<T: Real>(&self, parameters: &[T], ois_pillars: usize) -> T {
        let ois = DiscountCurveSlice::new(
            self.reference_date,
            &self.ois_times,
            &parameters[..ois_pillars],
        );
        match &self.kind {
            RateInstrumentKind::Deposit(x) => x.residual(&ois),
            RateInstrumentKind::Fra(x) => x.residual(&ois),
            RateInstrumentKind::OisSwap(x) => x.residual(&ois),
            RateInstrumentKind::IrsSwap(x) => {
                let fwd = DiscountCurveSlice::new(
                    self.reference_date,
                    &self.fwd_times,
                    &parameters[ois_pillars..],
                );
                x.residual_with_discount(&fwd, &ois)
            }
            RateInstrumentKind::BasisSwap(x) => x.residual(&ois),
        }
    }
}

pub fn instrument_residual_with_pillars<T: Real>(
    instrument: &RateInstrumentSpec,
    parameters: &[T],
    ois_pillars: usize,
) -> T {
    instrument.residual(parameters, ois_pillars)
}
impl CalibratedCurveSystem {
    pub fn from_single_curve_helpers(
        reference_date: Date,
        helpers: &[&dyn SingleCurveHelper],
    ) -> Result<Self, BootstrapError> {
        let curve = bootstrap_piecewise_curve_helpers(reference_date, helpers)?;
        let theta = curve.discounts.clone();
        let k = theta.len();
        let quotes: Vec<f64> = helpers.iter().map(|h| h.quote_value()).collect();
        let mut jt = DMatrix::zeros(k, k);
        let mut jq = DMatrix::zeros(k, k);
        let mut row_jets = Vec::with_capacity(k);

        let mut cd1 = DiscountCurve::new(
            reference_date,
            curve.times.clone(),
            theta.iter().copied().map(Dual::from_value).collect(),
        );
        let mut cd2 = DiscountCurve::new(
            reference_date,
            curve.times.clone(),
            theta.iter().copied().map(Dual2::from_value).collect(),
        );

        for (i, &helper) in helpers.iter().enumerate() {
            let boxed = helper.boxed_jet2_evaluator();
            let q_seed = Dual2::variable(quotes[i], 0);
            let q_eval = helper
                .residual_curve_jet2(&cd2, q_seed)
                .or_else(|| boxed.as_ref().map(|f| f(&cd2, q_seed)));
            if let Some(q_res) = q_eval {
                jq[(i, i)] = q_res.d1[0];
                let q_const = Dual2::from_value(quotes[i]);
                let mut col = 0;
                while col < k {
                    cd2.discounts[col].d1[0] = 1.0;
                    if col + 1 < k {
                        cd2.discounts[col + 1].d1[1] = 1.0;
                    }
                    let res = helper
                        .residual_curve_jet2(&cd2, q_const)
                        .or_else(|| boxed.as_ref().map(|f| f(&cd2, q_const)))
                        .unwrap_or_else(|| Dual2::from_value(f64::NAN));
                    jt[(i, col)] = res.d1[0];
                    if col + 1 < k {
                        jt[(i, col + 1)] = res.d1[1];
                    }
                    cd2.discounts[col].d1[0] = 0.0;
                    if col + 1 < k {
                        cd2.discounts[col + 1].d1[1] = 0.0;
                    }
                    col += 2;
                }
            } else {
                jq[(i, i)] = -1.0;
                for j in 0..k {
                    cd1.discounts[j].d[0] = 1.0;
                    jt[(i, j)] = helper.residual_curve_dual(&cd1).d[0];
                    cd1.discounts[j].d[0] = 0.0;
                }
            }
            row_jets.push(boxed.map(RetainedRowJet2::Single));
        }

        let mut out = Self::new(theta, quotes, jt, jq, vec![curve]);
        let times = out.curves[0].times.clone();
        out.instruments = helpers
            .iter()
            .filter_map(|h| {
                single_curve_helper_kind(*h).map(|kind| RateInstrumentSpec {
                    kind,
                    reference_date,
                    ois_times: times.clone(),
                    fwd_times: Vec::new(),
                })
            })
            .collect();
        out.ois_pillars = helpers.len();
        out.row_jets = row_jets;
        out.capture_snapshot();
        Ok(out)
    }
    pub fn from_multicurve_helpers(
        reference_date: Date,
        ois_helpers: &[&dyn SingleCurveHelper],
        fwd_helpers: &[IrsSwapInstrument],
    ) -> Result<Self, BootstrapError> {
        let ois = bootstrap_piecewise_curve_helpers(reference_date, ois_helpers)?;
        if fwd_helpers.is_empty() {
            return Err(BootstrapError::InvalidInput);
        }
        let times: Vec<f64> = fwd_helpers
            .iter()
            .map(|h| {
                h.day_counter
                    .year_fraction(reference_date, h.end, None, None)
            })
            .collect();
        if times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || times.windows(2).any(|w| w[1] <= w[0])
            || fwd_helpers.iter().any(|h| !h.fixed_rate.is_finite())
        {
            return Err(BootstrapError::InvalidInput);
        }
        let mut trial_curve =
            DiscountCurve::try_new(reference_date, times, vec![1.0; fwd_helpers.len()])
                .map_err(|_| BootstrapError::InvalidInput)?;
        let mut solved_rows = Vec::with_capacity(fwd_helpers.len());
        for k in 0..fwd_helpers.len() {
            let h = &fwd_helpers[k];
            let mut f = |d: f64| {
                trial_curve.discounts[k] = d;
                h.residual_with_discount(&trial_curve, &ois).val()
            };
            let d_k = pillar_root(&mut f, h.fixed_rate)?;
            let scale_k = verify_pillar_root(&mut f, d_k)?;
            trial_curve.discounts[k] = d_k;
            let r_k = h.residual_with_discount(&trial_curve, &ois).val();
            solved_rows.push((r_k, scale_k));
        }
        for i in 0..fwd_helpers.len().saturating_sub(1) {
            let d_cal = trial_curve.discounts[i];
            let h = &fwd_helpers[i];
            let r_final = h.residual_with_discount(&trial_curve, &ois).val();
            if !r_final.is_finite()
                || (r_final - solved_rows[i].0).abs() > 64.0 * f64::EPSILON * solved_rows[i].1
            {
                return Err(BootstrapError::Solver(
                    "no identifiable positive discount factor".into(),
                ));
            }
            let mut f = |d: f64| {
                trial_curve.discounts[i] = d;
                h.residual_with_discount(&trial_curve, &ois).val()
            };
            let check = verify_pillar_root(&mut f, d_cal);
            trial_curve.discounts[i] = d_cal;
            check?;
        }
        let fwd = trial_curve;
        let mut params = ois.discounts.clone();
        params.extend_from_slice(&fwd.discounts);
        let ko = ois.discounts.len();
        let k = params.len();
        let mut quotes = ois_helpers
            .iter()
            .map(|h| h.quote_value())
            .collect::<Vec<_>>();
        quotes.extend(fwd_helpers.iter().map(|h| h.fixed_rate));

        let mut jt = DMatrix::zeros(k, k);
        let mut jq = DMatrix::zeros(k, k);
        let mut row_jets = Vec::with_capacity(k);

        let mut oc1 = DiscountCurve::new(
            reference_date,
            ois.times.clone(),
            ois.discounts
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect(),
        );
        let mut oc2 = DiscountCurve::new(
            reference_date,
            ois.times.clone(),
            ois.discounts
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
        );
        let mut fc2 = DiscountCurve::new(
            reference_date,
            fwd.times.clone(),
            fwd.discounts
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
        );

        for (i, &helper) in ois_helpers.iter().enumerate() {
            let boxed = helper.boxed_jet2_evaluator();
            let q_seed = Dual2::variable(quotes[i], 0);
            let q_eval = helper
                .residual_curve_jet2(&oc2, q_seed)
                .or_else(|| boxed.as_ref().map(|f| f(&oc2, q_seed)));
            if let Some(q_res) = q_eval {
                jq[(i, i)] = q_res.d1[0];
                let q_const = Dual2::from_value(quotes[i]);
                let mut col = 0;
                while col < ko {
                    oc2.discounts[col].d1[0] = 1.0;
                    if col + 1 < ko {
                        oc2.discounts[col + 1].d1[1] = 1.0;
                    }
                    let res = helper
                        .residual_curve_jet2(&oc2, q_const)
                        .or_else(|| boxed.as_ref().map(|f| f(&oc2, q_const)))
                        .unwrap_or_else(|| Dual2::from_value(f64::NAN));
                    jt[(i, col)] = res.d1[0];
                    if col + 1 < ko {
                        jt[(i, col + 1)] = res.d1[1];
                    }
                    oc2.discounts[col].d1[0] = 0.0;
                    if col + 1 < ko {
                        oc2.discounts[col + 1].d1[1] = 0.0;
                    }
                    col += 2;
                }
            } else {
                jq[(i, i)] = -1.0;
                for j in 0..ko {
                    oc1.discounts[j].d[0] = 1.0;
                    jt[(i, j)] = helper.residual_curve_dual(&oc1).d[0];
                    oc1.discounts[j].d[0] = 0.0;
                }
            }
            row_jets.push(boxed.map(RetainedRowJet2::Single));
        }

        let seed_multi = |oc: &mut DiscountCurve<Dual2<2>>,
                          fc: &mut DiscountCurve<Dual2<2>>,
                          col: usize,
                          lane: usize,
                          val: f64| {
            if col < ko {
                oc.discounts[col].d1[lane] = val;
            } else {
                fc.discounts[col - ko].d1[lane] = val;
            }
        };
        for (i, helper) in fwd_helpers.iter().enumerate() {
            let row = ko + i;
            jq[(row, row)] = -1.0;
            let q_const = Dual2::from_value(helper.fixed_rate);
            let mut col = 0;
            while col < k {
                seed_multi(&mut oc2, &mut fc2, col, 0, 1.0);
                if col + 1 < k {
                    seed_multi(&mut oc2, &mut fc2, col + 1, 1, 1.0);
                }
                let res = helper.par_rate_with_discount(&fc2, &oc2) - q_const;
                jt[(row, col)] = res.d1[0];
                if col + 1 < k {
                    jt[(row, col + 1)] = res.d1[1];
                }
                seed_multi(&mut oc2, &mut fc2, col, 0, 0.0);
                if col + 1 < k {
                    seed_multi(&mut oc2, &mut fc2, col + 1, 1, 0.0);
                }
                col += 2;
            }
            let h_owned = helper.clone();
            row_jets.push(Some(RetainedRowJet2::Multi(Arc::new(move |oc, fc, q| {
                h_owned.par_rate_with_discount(fc, oc) - q
            }))));
        }

        let ois_times = ois.times.clone();
        let fwd_times = fwd.times.clone();
        let mut instruments = Vec::with_capacity(k);
        for h in ois_helpers {
            if let Some(kind) = single_curve_helper_kind(*h) {
                instruments.push(RateInstrumentSpec {
                    kind,
                    reference_date,
                    ois_times: ois_times.clone(),
                    fwd_times: fwd_times.clone(),
                });
            }
        }
        instruments.extend(fwd_helpers.iter().cloned().map(|x| RateInstrumentSpec {
            kind: RateInstrumentKind::IrsSwap(x),
            reference_date,
            ois_times: ois_times.clone(),
            fwd_times: fwd_times.clone(),
        }));
        let mut out = Self::new(params, quotes, jt, jq, vec![ois, fwd]);
        out.instruments = instruments;
        out.ois_pillars = ois_helpers.len();
        out.row_jets = row_jets;
        out.capture_snapshot();
        Ok(out)
    }
}

fn tape_inputs(parameters: &[f64], quotes: &[f64]) -> Vec<TapeVar> {
    TapeScope::with_active(|t| {
        parameters
            .iter()
            .chain(quotes)
            .map(|&v| t.input(v))
            .collect()
    })
}

pub(crate) struct HoldingHessian {
    value: f64,
    gradient: Vec<f64>,
    pillars: DMatrix<f64>,
    // Pillar/quote and quote/quote blocks for holdings that read live quotes.
    direct: Option<(DMatrix<f64>, DMatrix<f64>)>,
}

impl HoldingHessian {
    pub(crate) fn record(
        parameters: &[f64],
        quotes: &[f64],
        pricer: impl FnOnce(&[TapeVar], &[TapeVar]) -> TapeVar,
    ) -> Self {
        let n = parameters.len();
        let m = quotes.len();
        let guard = TapeScope::guard_with_hessian();
        let vars = tape_inputs(parameters, quotes);
        let out = pricer(&vars[..n], &vars[n..]);
        let mut tape = guard.stop().expect("active Hessian tape");
        let (value, gradient, h) = tape.value_grad_and_hessian(&out, &vars);
        tape.clear();
        let pillars = DMatrix::from_fn(n, n, |i, j| h[i][j]);
        let direct = (m != 0).then(|| {
            (
                DMatrix::from_fn(n, m, |i, b| h[i][n + b]),
                DMatrix::from_fn(m, m, |a, b| h[n + a][n + b]),
            )
        });
        Self {
            value,
            gradient,
            pillars,
            direct,
        }
    }
}

/// A reusable pair of tangent directions on the system's native curve layout.
pub(crate) trait CurveJets {
    fn seed(&mut self, x_u: &[f64], x_v: &[f64]);
    fn residual(&self, row: usize, quote: Dual2<2>) -> Result<Dual2<2>, BootstrapError>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CurveLayout {
    OisForward,
    Global,
}

/// One row-equilibrated factorization for the primal and adjoint IFT solves.
pub(crate) struct EquilibratedIft<'a> {
    layout: CurveLayout,
    parameters: &'a [f64],
    quotes: &'a [f64],
    sensitivity: &'a IftSystemSensitivity,
    dimless_scales: Vec<f64>,
    row_scales: Vec<f64>,
    b_hat: DMatrix<f64>,
    lu: nalgebra::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    lu_t: nalgebra::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl<'a> EquilibratedIft<'a> {
    pub(crate) fn check_inputs(
        parameters: &[f64],
        quotes: &[f64],
        sensitivity: &IftSystemSensitivity,
    ) -> Result<(), BootstrapError> {
        let n = parameters.len();
        let m = quotes.len();
        if n == 0
            || m != n
            || sensitivity.j_theta.nrows() != n
            || sensitivity.j_theta.ncols() != n
            || sensitivity.j_q.nrows() != n
            || sensitivity.j_q.ncols() != m
            || parameters.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || quotes.iter().any(|q| !q.is_finite())
        {
            return Err(BootstrapError::InvalidInput);
        }
        Ok(())
    }

    pub(crate) fn factor(
        parameters: &'a [f64],
        quotes: &'a [f64],
        sensitivity: &'a IftSystemSensitivity,
        layout: CurveLayout,
    ) -> Result<Self, BootstrapError> {
        let n = parameters.len();
        let m = quotes.len();
        let a = &sensitivity.j_theta;
        let b = &sensitivity.j_q;
        let mut row_scales = Vec::with_capacity(n);
        let mut dimless_scales = Vec::with_capacity(n);
        for i in 0..n {
            let mut r_max = 0.0_f64;
            let mut r_dimless = 0.0_f64;
            for j in 0..n {
                let a_ij = a[(i, j)];
                if !a_ij.is_finite() {
                    return Err(BootstrapError::Solver(
                        "non-finite calibration Jacobian".into(),
                    ));
                }
                r_max = r_max.max(a_ij.abs());
                let d_ij = (a_ij * parameters[j]).abs();
                if !d_ij.is_finite() {
                    return Err(BootstrapError::Solver(
                        "non-finite calibration Jacobian".into(),
                    ));
                }
                r_dimless = r_dimless.max(d_ij);
            }
            let mut b_max = 0.0_f64;
            for l in 0..m {
                let b_il = match layout {
                    CurveLayout::OisForward => b[(i, l)],
                    CurveLayout::Global => b[(i, l)] * quotes[l].abs().max(1.0),
                };
                if !b_il.is_finite() {
                    return Err(BootstrapError::Solver("non-finite quote Jacobian".into()));
                }
                b_max = b_max.max(b_il.abs());
            }
            if r_max == 0.0 || !r_max.is_finite() || r_dimless == 0.0 || !r_dimless.is_finite() {
                return Err(BootstrapError::Solver(
                    "singular calibration Jacobian".into(),
                ));
            }
            let near_singular = match layout {
                CurveLayout::OisForward => {
                    r_max.max(r_dimless) <= 1e-18 * b_max * quotes[i].abs().max(1.0)
                }
                CurveLayout::Global => r_dimless <= 1e-18 * b_max,
            };
            if b_max > 0.0 && near_singular {
                return Err(BootstrapError::Solver(
                    "near-singular calibration Jacobian".into(),
                ));
            }
            row_scales.push(r_max);
            dimless_scales.push(r_dimless);
        }

        let a_hat = DMatrix::from_fn(n, n, |i, j| a[(i, j)] / row_scales[i]);
        let b_hat = DMatrix::from_fn(n, m, |i, l| b[(i, l)] / row_scales[i]);
        if a_hat.iter().any(|v| !v.is_finite()) || b_hat.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite equilibrated calibration Jacobian".into(),
            ));
        }

        // Physical log-DF Jacobian F_{ln theta} row-equilibrated without per-column rescaling,
        // so unidentifiable / cubic-inflection columns cannot be normalized back to O(1).
        let m_hat = DMatrix::from_fn(n, n, |i, j| (a[(i, j)] * parameters[j]) / dimless_scales[i]);
        if m_hat.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite equilibrated calibration Jacobian".into(),
            ));
        }
        let sv = m_hat.svd(false, false).singular_values;
        let s_max = sv.iter().copied().fold(0.0_f64, f64::max);
        let s_min = sv.iter().copied().fold(f64::INFINITY, f64::min);
        if sv.iter().any(|s| !s.is_finite()) || s_max == 0.0 || s_min <= 1e-12 * s_max {
            return Err(BootstrapError::Solver(
                "rank-deficient calibration Jacobian".into(),
            ));
        }

        let lu = a_hat.clone().lu();
        let lu_t = a_hat.transpose().lu();
        if !lu.is_invertible() || !lu_t.is_invertible() {
            return Err(BootstrapError::Solver(
                "singular calibration Jacobian".into(),
            ));
        }
        Ok(Self {
            layout,
            parameters,
            quotes,
            sensitivity,
            dimless_scales,
            row_scales,
            b_hat,
            lu,
            lu_t,
        })
    }

    pub(crate) fn solve_jacobian(&self) -> Result<DMatrix<f64>, BootstrapError> {
        let rhs = -&self.b_hat;
        let x = self
            .lu
            .solve(&rhs)
            .ok_or_else(|| BootstrapError::Solver("singular calibration Jacobian".into()))?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite tangent calibration sensitivity".into(),
            ));
        }
        Ok(x)
    }

    fn solve_tangent(&self, dir: &[f64]) -> Result<DVector<f64>, BootstrapError> {
        let rhs = -&self.b_hat * DVector::from_column_slice(dir);
        let x = self
            .lu
            .solve(&rhs)
            .ok_or_else(|| BootstrapError::Solver("singular calibration Jacobian".into()))?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite tangent calibration sensitivity".into(),
            ));
        }
        Ok(x)
    }

    pub(crate) fn solve_scaled_adjoint(
        &self,
        g_theta: &[f64],
    ) -> Result<DVector<f64>, BootstrapError> {
        let rhs = DVector::from_column_slice(g_theta);
        let hat_lambda = self
            .lu_t
            .solve(&rhs)
            .ok_or_else(|| BootstrapError::Solver("singular calibration Jacobian".into()))?;
        if hat_lambda.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite adjoint calibration sensitivity".into(),
            ));
        }
        Ok(hat_lambda)
    }

    pub(crate) fn quote_gradient(
        &self,
        hat_lambda: &DVector<f64>,
        direct: &[f64],
    ) -> Result<Vec<f64>, BootstrapError> {
        let mut dv = -&self.b_hat.transpose() * hat_lambda;
        for (x, &g) in dv.iter_mut().zip(direct) {
            *x += g;
        }
        if dv.iter().any(|x| !x.is_finite()) {
            return Err(BootstrapError::Solver("non-finite quote DV01".into()));
        }
        Ok(dv.data.into())
    }

    fn contract_pair(
        &self,
        curves: &mut impl CurveJets,
        (x_u, u): (&[f64], &[f64]),
        (x_v, v): (&[f64], &[f64]),
        hat_lambda: &[f64],
        verify_all_rows: bool,
    ) -> Result<f64, BootstrapError> {
        curves.seed(x_u, x_v);
        let row_scales = &self.row_scales;
        let mut sum = 0.0_f64;
        for r in 0..self.parameters.len() {
            if !verify_all_rows && hat_lambda[r] == 0.0 {
                continue;
            }
            let q_seeded = Dual2 {
                val: self.quotes[r],
                d1: [u[r], v[r]],
                d2: [[0.0; 2]; 2],
            };
            let res = curves.residual(r, q_seeded)?;
            if !res.all_lanes_finite() {
                return Err(BootstrapError::Solver(
                    "non-finite second-order calibration residual".into(),
                ));
            }
            if verify_all_rows {
                let n = self.parameters.len();
                let root_tol = match self.layout {
                    CurveLayout::OisForward => {
                        1e-7 * row_scales[r]
                            * (1.0 + self.parameters[r].abs() + self.quotes[r].abs())
                    }
                    CurveLayout::Global => {
                        1e-7 * (self.dimless_scales[r]
                            + (self.sensitivity.j_q[(r, r)] * self.quotes[r]).abs()
                            + row_scales[r] * 1e-8)
                    }
                };
                if res.val.abs() > root_tol {
                    return Err(BootstrapError::Solver(
                        "inconsistent second-order calibration residual at root".into(),
                    ));
                }
                let mut lin_u = (self.sensitivity.j_q[(r, r)] * u[r]).abs();
                let mut lin_v = (self.sensitivity.j_q[(r, r)] * v[r]).abs();
                for j in 0..n {
                    let a_rj = self.sensitivity.j_theta[(r, j)];
                    lin_u = lin_u.max((a_rj * x_u[j]).abs());
                    lin_v = lin_v.max((a_rj * x_v[j]).abs());
                }
                if res.d1[0].abs() > 1e-7 * (lin_u + row_scales[r] * 1e-8)
                    || res.d1[1].abs() > 1e-7 * (lin_v + row_scales[r] * 1e-8)
                {
                    return Err(BootstrapError::Solver(
                        "inconsistent second-order calibration tangent".into(),
                    ));
                }
            }
            if hat_lambda[r] != 0.0 {
                let term = hat_lambda[r] * (res.d2[0][1] / row_scales[r]);
                if !term.is_finite() {
                    return Err(BootstrapError::Solver(
                        "non-finite calibration curvature contraction".into(),
                    ));
                }
                sum += term;
            }
        }
        if !sum.is_finite() {
            return Err(BootstrapError::Solver(
                "non-finite calibration curvature contraction".into(),
            ));
        }
        Ok(sum)
    }

    pub(crate) fn quote_hessian<C: CurveJets>(
        &self,
        holding: &HoldingHessian,
        make_curves: impl FnOnce() -> Result<C, BootstrapError>,
    ) -> Result<(f64, Vec<f64>, DMatrix<f64>), BootstrapError> {
        if !holding.value.is_finite()
            || holding.gradient.iter().any(|x| !x.is_finite())
            || holding.pillars.iter().any(|x| !x.is_finite())
            || holding
                .direct
                .as_ref()
                .is_some_and(|(tq, qq)| tq.iter().chain(qq.iter()).any(|x| !x.is_finite()))
        {
            return Err(BootstrapError::Solver(
                "non-finite holding value, gradient, or Hessian".into(),
            ));
        }
        let (g_theta, g_q) = holding.gradient.split_at(self.parameters.len());
        let x_mat = self.solve_jacobian()?;
        let hat_lambda = self.solve_scaled_adjoint(g_theta)?;
        let dv01 = self.quote_gradient(&hat_lambda, g_q)?;
        let mut gamma = x_mat.transpose() * &holding.pillars * &x_mat;
        if let Some((htq, hqq)) = &holding.direct {
            let cross = x_mat.transpose() * htq;
            gamma += &cross + cross.transpose();
            gamma += hqq;
        }

        let mut curves = make_curves()?;
        let m = self.quotes.len();
        let mut u = vec![0.0_f64; m];
        let mut v = vec![0.0_f64; m];
        for a in 0..m {
            u[a] = 1.0;
            let x_a = x_mat.column(a);
            for b in a..m {
                v[b] = 1.0;
                let corr = self.contract_pair(
                    &mut curves,
                    (x_a.as_slice(), &u),
                    (x_mat.column(b).as_slice(), &v),
                    hat_lambda.as_slice(),
                    a == b,
                )?;
                gamma[(a, b)] -= corr;
                if a != b {
                    gamma[(b, a)] -= corr;
                }
                v[b] = 0.0;
            }
            u[a] = 0.0;
        }

        if self.layout == CurveLayout::Global {
            for a in 0..m {
                for b in (a + 1)..m {
                    let sym = 0.5 * (gamma[(a, b)] + gamma[(b, a)]);
                    gamma[(a, b)] = sym;
                    gamma[(b, a)] = sym;
                }
            }
        }
        if gamma.iter().any(|x| !x.is_finite()) {
            return Err(BootstrapError::Solver("non-finite quote Hessian".into()));
        }
        Ok((holding.value, dv01, gamma))
    }

    pub(crate) fn check_directions(
        m: usize,
        dir_u: &[f64],
        dir_v: &[f64],
    ) -> Result<(), BootstrapError> {
        if dir_u.len() != m
            || dir_v.len() != m
            || dir_u.iter().any(|x| !x.is_finite())
            || dir_v.iter().any(|x| !x.is_finite())
        {
            return Err(BootstrapError::InvalidInput);
        }
        Ok(())
    }

    pub(crate) fn directional_quote_hessian<C: CurveJets>(
        &self,
        pricer: impl FnOnce(&[TapeVar]) -> TapeVar,
        dir_u: &[f64],
        dir_v: &[f64],
        make_curves: impl FnOnce() -> Result<C, BootstrapError>,
    ) -> Result<f64, BootstrapError> {
        let x_u = self.solve_tangent(dir_u)?;
        let x_v = self.solve_tangent(dir_v)?;
        let n = self.parameters.len();

        let guard = TapeScope::guard_with_hessian();
        let s_u = TapeScope::with_active(|t| t.input(0.0));
        let s_v = TapeScope::with_active(|t| t.input(0.0));
        let base_vars = tape_inputs(self.parameters, &[]);
        let theta_vars: Vec<_> = (0..n)
            .map(|p| {
                let mut v = base_vars[p];
                if x_u[p] != 0.0 {
                    v += s_u * x_u[p];
                }
                if x_v[p] != 0.0 {
                    v += s_v * x_v[p];
                }
                v
            })
            .collect();
        let out = pricer(&theta_vars);
        let mut tape = guard.stop().expect("active Hessian tape");
        let adj = tape.gradient_from(out);
        let g_theta: Vec<f64> = base_vars.iter().map(|v| adj.gradient(*v)).collect();
        let (value, g2, h2) = tape.value_grad_and_hessian(&out, &[s_u, s_v]);
        tape.clear();
        if !value.is_finite()
            || g_theta.iter().any(|x| !x.is_finite())
            || g2.iter().any(|x| !x.is_finite())
            || h2.iter().any(|row| row.iter().any(|x| !x.is_finite()))
        {
            return Err(BootstrapError::Solver(
                "non-finite holding value, gradient, or directional Hessian".into(),
            ));
        }

        let hat_lambda = self.solve_scaled_adjoint(&g_theta)?;
        let corr = self.contract_pair(
            &mut make_curves()?,
            (x_u.as_slice(), dir_u),
            (x_v.as_slice(), dir_v),
            hat_lambda.as_slice(),
            true,
        )?;
        let total = h2[0][1] - corr;
        if !total.is_finite() {
            return Err(BootstrapError::Solver(
                "non-finite directional quote Hessian".into(),
            ));
        }
        Ok(total)
    }
}

struct SeededJet2Curves<'a> {
    rows: &'a [Option<RetainedRowJet2>],
    ois: DiscountCurve<Dual2<2>>,
    fwd: Option<DiscountCurve<Dual2<2>>>,
}

impl<'a> SeededJet2Curves<'a> {
    fn try_new(sys: &'a CalibratedCurveSystem) -> Result<Self, BootstrapError> {
        let Some(c0) = sys.curves.first() else {
            return Err(BootstrapError::InvalidInput);
        };
        let ko = sys.ois_pillars;
        if ko > sys.parameters.len() || c0.times.len() != ko {
            return Err(BootstrapError::InvalidInput);
        }
        let ois = DiscountCurve::new(
            c0.reference_date,
            c0.times.clone(),
            sys.parameters[..ko]
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
        );
        let fwd = if ko < sys.parameters.len() {
            let c1 = sys.curves.get(1).ok_or(BootstrapError::InvalidInput)?;
            if c1.times.len() != sys.parameters.len() - ko {
                return Err(BootstrapError::InvalidInput);
            }
            Some(DiscountCurve::new(
                c1.reference_date,
                c1.times.clone(),
                sys.parameters[ko..]
                    .iter()
                    .copied()
                    .map(Dual2::from_value)
                    .collect(),
            ))
        } else {
            None
        };
        Ok(Self {
            rows: &sys.row_jets,
            ois,
            fwd,
        })
    }
}

impl CurveJets for SeededJet2Curves<'_> {
    fn seed(&mut self, x_u: &[f64], x_v: &[f64]) {
        let ois = self.ois.discounts.iter_mut();
        let fwd = self.fwd.iter_mut().flat_map(|c| &mut c.discounts);
        for (p, node) in ois.chain(fwd).enumerate() {
            node.d1 = [x_u[p], x_v[p]];
        }
    }

    fn residual(&self, row: usize, quote: Dual2<2>) -> Result<Dual2<2>, BootstrapError> {
        match self.rows[row].as_ref() {
            Some(RetainedRowJet2::Single(f)) => Ok(f(&self.ois, quote)),
            Some(RetainedRowJet2::Multi(f)) => {
                let fwd = self.fwd.as_ref().ok_or_else(|| {
                    BootstrapError::Solver("missing forward curve for multicurve jet".into())
                })?;
                Ok(f(&self.ois, fwd, quote))
            }
            None => Err(BootstrapError::Solver(
                "incomplete exact second-order calibration evaluators".into(),
            )),
        }
    }
}

impl CalibratedCurveSystem {
    pub fn new(
        parameters: Vec<f64>,
        quotes: Vec<f64>,
        j_theta: DMatrix<f64>,
        j_q: DMatrix<f64>,
        curves: Vec<DiscountCurve<f64>>,
    ) -> Self {
        let ois_pillars = curves.first().map_or(0, |c| c.times.len());
        Self {
            parameters,
            quotes,
            curves,
            sensitivity: IftSystemSensitivity::new(j_theta, j_q),
            instruments: Vec::new(),
            ois_pillars,
            row_jets: Vec::new(),
            snapshot: None,
        }
    }

    fn capture_snapshot(&mut self) {
        self.snapshot = Some(CalibratedSystemSnapshot {
            parameters: self.parameters.clone(),
            quotes: self.quotes.clone(),
            curve_refs: self.curves.iter().map(|c| c.reference_date).collect(),
            curve_times: self.curves.iter().map(|c| c.times.clone()).collect(),
            curve_discounts: self.curves.iter().map(|c| c.discounts.clone()).collect(),
            ois_pillars: self.ois_pillars,
            j_theta: self.sensitivity.j_theta.clone(),
            j_q: self.sensitivity.j_q.clone(),
        });
    }

    fn matches_snapshot(&self) -> bool {
        let Some(snap) = &self.snapshot else {
            return false;
        };
        self.parameters == snap.parameters
            && self.quotes == snap.quotes
            && self.ois_pillars == snap.ois_pillars
            && self.sensitivity.j_theta == snap.j_theta
            && self.sensitivity.j_q == snap.j_q
            && self.curves.len() == snap.curve_refs.len()
            && self.curves.iter().enumerate().all(|(idx, c)| {
                c.reference_date == snap.curve_refs[idx]
                    && c.times == snap.curve_times[idx]
                    && c.discounts == snap.curve_discounts[idx]
            })
    }

    fn has_complete_row_jets(&self) -> bool {
        !self.parameters.is_empty()
            && self.row_jets.len() == self.parameters.len()
            && self.quotes.len() == self.parameters.len()
            && self.row_jets.iter().all(Option::is_some)
    }

    fn checked_ift(&self) -> Result<EquilibratedIft<'_>, BootstrapError> {
        EquilibratedIft::check_inputs(&self.parameters, &self.quotes, &self.sensitivity)?;
        if !self.has_complete_row_jets() {
            return Err(BootstrapError::Solver(
                "incomplete exact second-order calibration evaluators".into(),
            ));
        }
        if !self.matches_snapshot() {
            return Err(BootstrapError::Solver(
                "stale or mutated calibrated curve snapshot".into(),
            ));
        }
        EquilibratedIft::factor(
            &self.parameters,
            &self.quotes,
            &self.sensitivity,
            CurveLayout::OisForward,
        )
    }

    pub fn try_value_par_dv01_and_gamma<F>(
        &self,
        pricer: F,
    ) -> Result<(f64, Vec<f64>, DMatrix<f64>), BootstrapError>
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let ift = self.checked_ift()?;
        let holding = HoldingHessian::record(&self.parameters, &[], |vars, _| pricer(vars));
        ift.quote_hessian(&holding, || SeededJet2Curves::try_new(self))
    }

    pub fn try_value_par_dv01_and_gamma_with_quotes<F>(
        &self,
        pricer: F,
    ) -> Result<(f64, Vec<f64>, DMatrix<f64>), BootstrapError>
    where
        F: Fn(&[TapeVar<f64>], &[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let ift = self.checked_ift()?;
        let holding = HoldingHessian::record(&self.parameters, &self.quotes, &pricer);
        ift.quote_hessian(&holding, || SeededJet2Curves::try_new(self))
    }

    pub fn try_directional_quote_hessian<F>(
        &self,
        pricer: F,
        dir_u: &[f64],
        dir_v: &[f64],
    ) -> Result<f64, BootstrapError>
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        EquilibratedIft::check_directions(self.quotes.len(), dir_u, dir_v)?;
        self.checked_ift()?
            .directional_quote_hessian(&pricer, dir_u, dir_v, || SeededJet2Curves::try_new(self))
    }

    pub fn vjp(&self, p: &[f64]) -> Vec<f64> {
        self.sensitivity.vjp(p)
    }
    pub fn jvp(&self, q: &[f64]) -> Vec<f64> {
        self.sensitivity.jvp(q)
    }
    pub fn value_and_par_dv01<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let (value, pillar) = TapeScope::value_and_gradient(&self.parameters, pricer);
        (value, self.sensitivity.vjp(&pillar))
    }
    pub fn value_par_dv01_and_gamma<F>(&self, pricer: F) -> (f64, Vec<f64>, DMatrix<f64>)
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let holding = HoldingHessian::record(&self.parameters, &[], |vars, _| pricer(vars));
        if self.has_complete_row_jets()
            && let Ok(ift) = self.checked_ift()
            && let Ok(exact) = ift.quote_hessian(&holding, || SeededJet2Curves::try_new(self))
        {
            return exact;
        }
        let HoldingHessian {
            value,
            gradient: g,
            pillars: mut h_eff,
            ..
        } = holding;
        let k = g.len();
        let j = self.sensitivity.jacobian_dtheta_dq();
        let lambda = if self.instruments.len() == k {
            let g_vec = DVector::from_vec(g.clone());
            Some(
                self.sensitivity
                    .lu_t
                    .solve(&g_vec)
                    .or_else(|| {
                        self.sensitivity
                            .j_theta
                            .transpose()
                            .svd(true, true)
                            .solve(&g_vec, 1e-12)
                            .ok()
                    })
                    .expect("SVD fallback for IFT Jacobian"),
            )
        } else {
            None
        };
        if let Some(lambda) = lambda.as_ref() {
            let mut seeded: Vec<Dual2<2>> = self
                .parameters
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect();
            for i in 0..k {
                for jcol in i..k {
                    seeded[i].d1[0] = 1.0;
                    if i != jcol {
                        seeded[jcol].d1[1] = 1.0;
                    }
                    for (m, instrument) in self.instruments.iter().enumerate() {
                        let residual =
                            instrument_residual_with_pillars(instrument, &seeded, self.ois_pillars);
                        let hij = if i == jcol {
                            residual.d2[0][0]
                        } else {
                            residual.d2[0][1]
                        };
                        h_eff[(i, jcol)] -= lambda[m] * hij;
                        if i != jcol {
                            h_eff[(jcol, i)] -= lambda[m] * hij;
                        }
                    }
                    seeded[i].d1[0] = 0.0;
                    if i != jcol {
                        seeded[jcol].d1[1] = 0.0;
                    }
                }
            }
        }
        let gamma = j.transpose() * h_eff * j;
        let dv = self.sensitivity.vjp(&g);
        (value, dv, gamma)
    }
}
pub trait SingleCurveHelper: Send + Sync + Any {
    fn as_any(&self) -> &dyn Any;
    fn pillar_time(&self, reference_date: Date) -> f64;
    fn quote_value(&self) -> f64;
    fn residual_curve(&self, curve: &DiscountCurve<f64>) -> f64;
    fn residual_curve_dual(&self, curve: &DiscountCurve<Dual<1>>) -> Dual<1> {
        let Ok(mut primal) = DiscountCurve::try_new(
            curve.reference_date,
            curve.times.clone(),
            curve.discounts.iter().map(|x| x.val).collect(),
        ) else {
            return Dual {
                val: f64::NAN,
                d: [f64::NAN],
            };
        };
        let value = self.residual_curve(&primal);
        let mut tangent = 0.0;
        for (i, node) in curve
            .discounts
            .iter()
            .enumerate()
            .filter(|(_, n)| n.d[0] != 0.0)
        {
            // Relative two-sided perturbations stay in the positive-DF domain.
            let x = node.val;
            let lo = (x * (1.0 - 1e-6)).min(x.next_down()).max(f64::from_bits(1));
            let hi = (x * (1.0 + 1e-6)).max(x.next_up()).min(f64::MAX);
            primal.discounts[i] = lo;
            let minus = self.residual_curve(&primal);
            primal.discounts[i] = hi;
            let plus = self.residual_curve(&primal);
            primal.discounts[i] = x;
            tangent += node.d[0] * ((plus - minus) / (hi - lo));
        }
        Dual {
            val: value,
            d: [tangent],
        }
    }
    fn residual_curve_jet2(
        &self,
        _curve: &DiscountCurve<Dual2<2>>,
        _quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        None
    }
    #[allow(clippy::type_complexity)]
    fn boxed_jet2_evaluator(
        &self,
    ) -> Option<Arc<dyn Fn(&DiscountCurve<Dual2<2>>, Dual2<2>) -> Dual2<2> + Send + Sync>> {
        None
    }
    fn residual_yts(&self, _curve: &dyn YieldTermStructure<f64>) -> Option<f64> {
        None
    }
    fn residual_yts_dual(&self, _curve: &dyn YieldTermStructure<Dual<1>>) -> Option<Dual<1>> {
        None
    }
    fn residual_yts_jet2(
        &self,
        _curve: &dyn YieldTermStructure<Dual2<2>>,
        _quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        None
    }
    fn boxed_yts_jet2_evaluator(&self) -> Option<SingleCurveYtsJet2Evaluator> {
        None
    }
}

fn single_curve_helper_kind(h: &dyn SingleCurveHelper) -> Option<RateInstrumentKind> {
    if let Some(x) = h.as_any().downcast_ref::<DepositInstrument>() {
        Some(RateInstrumentKind::Deposit(x.clone()))
    } else if let Some(x) = h.as_any().downcast_ref::<FraInstrument>() {
        Some(RateInstrumentKind::Fra(x.clone()))
    } else if let Some(x) = h.as_any().downcast_ref::<OisSwapInstrument>() {
        Some(RateInstrumentKind::OisSwap(x.clone()))
    } else if let Some(x) = h.as_any().downcast_ref::<IrsSwapInstrument>() {
        Some(RateInstrumentKind::IrsSwap(x.clone()))
    } else {
        h.as_any()
            .downcast_ref::<BasisSwapInstrument>()
            .map(|x| RateInstrumentKind::BasisSwap(x.clone()))
    }
}

macro_rules! impl_single_curve_helper {
    ($ty:ty, $date_field:ident, $quote_field:ident, |$s:ident, $c:ident, $q:ident| $res:expr) => {
        impl SingleCurveHelper for $ty {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn pillar_time(&self, reference_date: Date) -> f64 {
                self.day_counter
                    .year_fraction(reference_date, self.$date_field, None, None)
            }
            fn quote_value(&self) -> f64 {
                self.$quote_field
            }
            fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
                let ($s, $c, $q) = (self, c, self.$quote_field);
                ($res).val()
            }
            fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
                let ($s, $c, $q) = (self, c, Dual::from_value(self.$quote_field));
                $res
            }
            fn residual_curve_jet2(
                &self,
                c: &DiscountCurve<Dual2<2>>,
                quote: Dual2<2>,
            ) -> Option<Dual2<2>> {
                let ($s, $c, $q) = (self, c, quote);
                Some($res)
            }
            fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
                let this = self.clone();
                Some(Arc::new(move |c, quote| {
                    let ($s, $c, $q) = (&this, c, quote);
                    $res
                }))
            }
            fn residual_yts(&self, c: &dyn YieldTermStructure<f64>) -> Option<f64> {
                let ($s, $c, $q) = (self, &c, self.$quote_field);
                Some(($res).val())
            }
            fn residual_yts_dual(&self, c: &dyn YieldTermStructure<Dual<1>>) -> Option<Dual<1>> {
                let ($s, $c, $q) = (self, &c, Dual::from_value(self.$quote_field));
                Some($res)
            }
            fn residual_yts_jet2(
                &self,
                c: &dyn YieldTermStructure<Dual2<2>>,
                quote: Dual2<2>,
            ) -> Option<Dual2<2>> {
                let ($s, $c, $q) = (self, &c, quote);
                Some($res)
            }
            fn boxed_yts_jet2_evaluator(&self) -> Option<SingleCurveYtsJet2Evaluator> {
                let this = self.clone();
                Some(Arc::new(move |c, quote| {
                    let ($s, $c, $q) = (&this, &c, quote);
                    $res
                }))
            }
        }
    };
}

impl_single_curve_helper!(DepositInstrument, end, quote, |s, c, q| s.par_rate(c) - q);
impl_single_curve_helper!(FraInstrument, fixing_end, quote, |s, c, q| s.par_rate(c)
    - q);
impl_single_curve_helper!(BasisSwapInstrument, end, spread, |s, c, q| s.par_spread(c)
    - q);
impl_single_curve_helper!(OisSwapInstrument, end, fixed_rate, |s, c, q| s.par_rate(c)
    - q);
// Locate a sign-changing crossing on the positive-DF domain. An exactly zero
// residual is not sufficient when the helper is independent of this pillar.
fn pillar_root(mut f: impl FnMut(f64) -> f64, quote: f64) -> Result<f64, BootstrapError> {
    let failure = || BootstrapError::Solver("no identifiable positive discount factor".into());
    let min = f64::from_bits(1).ln();
    let max = f64::MAX.ln();
    let df = |x: f64| if x >= max { f64::MAX } else { x.exp() };
    let limits = [min, max];
    let mut edges = [1e-6_f64.ln(), 2_f64.ln()];
    let seeds = [0., edges[0], edges[1]];
    let anchor = seeds
        .into_iter()
        .find(|&x| f(df(x)).is_finite())
        .ok_or_else(failure)?;
    let mut valid = [anchor; 2];
    let mut done = [false; 2];
    let mut signs = [None, None];
    let mut exact = None;
    let mut observe = |x: f64, signs: &mut [Option<f64>; 2], exact: &mut Option<f64>| {
        let y = f(df(x));
        if y == 0. {
            if exact.is_some_and(|prev| df(prev) != df(x)) {
                return Err(failure());
            }
            *exact = Some(x);
        } else if y.is_finite() {
            signs[usize::from(y > 0.)] = Some(x);
        }
        Ok(y.is_finite())
    };
    observe(anchor, &mut signs, &mut exact)?;
    while signs.contains(&None) {
        if done == [true, true] {
            // A root at the smallest/largest positive machine number can
            // only be witnessed on one side.
            if let Some(x) = exact.filter(|&x| x == min || x == max) {
                let root = df(x);
                let neighbor = if x == min {
                    root.next_up()
                } else {
                    root.next_down()
                };
                let other = f(neighbor);
                if other.is_finite() && other != 0.0 {
                    return Ok(root);
                }
            }
            return Err(failure());
        }
        for i in 0..2 {
            if done[i] {
                continue;
            }
            let x = edges[i];
            if observe(x, &mut signs, &mut exact)? {
                valid[i] = x;
                done[i] = x == limits[i];
            } else {
                // An overflow at the trial endpoint does not exclude a root
                // between it and the last finite valuation.
                let mut bad = x;
                for _ in 0..56 {
                    if !signs.contains(&None) {
                        break;
                    }
                    let mid = 0.5 * (valid[i] + bad);
                    if mid == valid[i] || mid == bad {
                        break;
                    }
                    if observe(mid, &mut signs, &mut exact)? {
                        valid[i] = mid;
                    } else {
                        bad = mid;
                    }
                }
                done[i] = true;
            }
            edges[i] = (2. * x).clamp(min, max);
        }
    }
    let (a, b) = (signs[0].unwrap(), signs[1].unwrap());
    let root_log = if let Some(x) = exact.filter(|&x| a.min(b) <= x && x <= a.max(b)) {
        x
    } else {
        ql_math::brent_solve(|x| f(df(x)), a.min(b), a.max(b), 2e-15, 256)
            .map_err(|e| BootstrapError::Solver(e.to_string()))?
    };
    let root = df(root_log);
    let _ = quote;
    verify_pillar_root(&mut f, root)?;
    Ok(root)
}

fn verify_pillar_root(f: &mut impl FnMut(f64) -> f64, root: f64) -> Result<f64, BootstrapError> {
    let failure = || BootstrapError::Solver("no identifiable positive discount factor".into());
    if !root.is_finite() || root <= 0.0 {
        return Err(failure());
    }
    let min = f64::from_bits(1).ln();
    let max = f64::MAX.ln();
    let df = |x: f64| if x >= max { f64::MAX } else { x.exp() };
    let root_log = root.ln();
    let residual = f(root);
    // Scale strictly in residual units (never foreign quote units), checking
    // both local slope and micro-continuity so step jumps across zero fail.
    let h = 1e-5;
    let yl = f(df((root_log - h).max(min)));
    let yr = f(df((root_log + h).min(max)));
    let yl_wide = f(df((root_log - 0.1).max(min)));
    let yr_wide = f(df((root_log + 0.1).min(max)));
    let h_micro = 1e-11 * (1.0 + root_log.abs());
    let ym_l = f(df((root_log - h_micro).max(min)));
    let ym_r = f(df((root_log + h_micro).min(max)));
    let scale = [yl, yr, yl_wide, yr_wide, residual]
        .into_iter()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0., f64::max);
    let local_span = [yl - residual, yr - residual]
        .into_iter()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0., f64::max);
    if !residual.is_finite() || scale == 0. || local_span == 0. {
        return Err(failure());
    }
    if ym_l.is_finite()
        && ym_r.is_finite()
        && (ym_r - ym_l).abs() > 0.05 * local_span.max(scale * 1e-3)
    {
        return Err(failure());
    }
    let normalized = residual / scale;
    let slope = (local_span / scale) / h;
    let tol = 64. * f64::EPSILON * (1. + root_log.abs()) * slope.max(1.0);
    if normalized.abs() > tol {
        return Err(failure());
    }
    Ok(scale)
}

/// Bootstrap ordered positive discount nodes. Each helper must depend only on
/// its own and prior pillars and have an identifiable crossing in a contiguous
/// finite valuation range reachable from the trial discounts (1, 1e-6, or 2).
/// A sign change for an arbitrary nonlinear helper does not prove global uniqueness.
pub fn bootstrap_piecewise_curve_helpers(
    reference_date: Date,
    helpers: &[&dyn SingleCurveHelper],
) -> Result<DiscountCurve<f64>, BootstrapError> {
    if helpers.is_empty() {
        return Err(BootstrapError::InvalidInput);
    }
    let times: Vec<f64> = helpers
        .iter()
        .map(|h| h.pillar_time(reference_date))
        .collect();
    if times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || times.windows(2).any(|w| w[1] <= w[0])
        || helpers.iter().any(|h| !h.quote_value().is_finite())
    {
        return Err(BootstrapError::InvalidInput);
    }
    let mut trial_curve = DiscountCurve::new(reference_date, times, vec![1.0; helpers.len()]);
    let mut solved_rows = Vec::with_capacity(helpers.len());
    for k in 0..helpers.len() {
        let h = helpers[k];
        let mut f = |d: f64| {
            trial_curve.discounts[k] = d;
            h.residual_curve(&trial_curve)
        };
        let d_k = pillar_root(&mut f, h.quote_value())?;
        let scale_k = verify_pillar_root(&mut f, d_k)?;
        trial_curve.discounts[k] = d_k;
        let r_k = h.residual_curve(&trial_curve);
        solved_rows.push((r_k, scale_k));
    }
    for i in 0..helpers.len().saturating_sub(1) {
        let d_cal = trial_curve.discounts[i];
        let h = helpers[i];
        let r_final = h.residual_curve(&trial_curve);
        if !r_final.is_finite()
            || (r_final - solved_rows[i].0).abs() > 64.0 * f64::EPSILON * solved_rows[i].1
        {
            return Err(BootstrapError::Solver(
                "no identifiable positive discount factor".into(),
            ));
        }
        let mut f = |d: f64| {
            trial_curve.discounts[i] = d;
            h.residual_curve(&trial_curve)
        };
        let check = verify_pillar_root(&mut f, d_cal);
        trial_curve.discounts[i] = d_cal;
        check?;
    }
    Ok(trial_curve)
}
impl IrsSwapInstrument {
    pub fn par_rate_with_discount<T: Real>(
        &self,
        projection: &impl YieldTermStructure<T>,
        discount: &impl YieldTermStructure<T>,
    ) -> T {
        let mut fixed = T::zero();
        let mut floating = T::zero();
        for (prev, next) in swap_periods(self.start, self.end, self.frequency) {
            let tau = self.day_counter.year_fraction(prev, next, None, None);
            let t_pay = curve_time(&self.day_counter, discount.reference_date(), next);
            let p = discount.discount_factor(t_pay);
            fixed += p * tau;
            let a = curve_time(&self.day_counter, projection.reference_date(), prev);
            let t = curve_time(&self.day_counter, projection.reference_date(), next);
            floating +=
                (projection.discount_factor(a) / projection.discount_factor(t) - T::one()) * p;
        }
        floating / fixed
    }

    pub fn residual_with_discount<T: Real>(
        &self,
        projection: &impl YieldTermStructure<T>,
        discount: &impl YieldTermStructure<T>,
    ) -> T {
        self.par_rate_with_discount(projection, discount) - self.fixed_rate
    }
}
impl BasisSwapInstrument {
    pub fn residual_two_curves<T: Real>(
        &self,
        leg1: &impl YieldTermStructure<T>,
        leg2: &impl YieldTermStructure<T>,
        discount: &impl YieldTermStructure<T>,
    ) -> T {
        let n = ((self.end - self.start) as f64 / 90.0).round() as usize;
        let mut x = T::zero();
        let mut annuity = T::zero();
        let t_end =
            DayCounter::Act365Fixed.year_fraction(discount.reference_date(), self.end, None, None);
        for i in 1..=n {
            let t = t_end - (n - i) as f64 * 0.25;
            let p = discount.discount_factor(t);
            let a = (t - 0.25).max(0.0);
            annuity += p * 0.25;
            x += (leg1.discount_factor(a) / leg1.discount_factor(t)
                - leg2.discount_factor(a) / leg2.discount_factor(t))
                * p;
        }
        x / annuity.max_val(T::from_f64(1e-14)) - T::from_f64(self.spread)
    }
}

#[derive(Debug, Clone)]
pub struct CalibratedMeetingJumpOisCurve {
    pub curve: MeetingDateJumpOisCurve<f64>,
    pub sensitivity: IftSystemSensitivity,
    pub swap_maturities: Vec<f64>,
    pub swap_quotes: Vec<f64>,
}

fn meeting_swap_annuity<T: Real>(curve: &MeetingDateJumpOisCurve<T>, maturity: f64) -> T {
    let mut annuity = T::zero();
    let mut prev = 0.0;
    while prev < maturity - 1e-14 {
        let next = (prev + 1.0).min(maturity);
        annuity += curve.discount_factor(next) * (next - prev);
        prev = next;
    }
    annuity
}

fn meeting_swap_residual<T: Real>(
    curve: &MeetingDateJumpOisCurve<T>,
    maturity: f64,
    quote: f64,
) -> T {
    let annuity = meeting_swap_annuity(curve, maturity);
    annuity * quote - (T::one() - curve.discount_factor(maturity))
}

impl CalibratedMeetingJumpOisCurve {
    pub fn bootstrap_from_ois_swaps(
        reference_date: Date,
        initial_rate: f64,
        meeting_times: &[f64],
        swap_maturities: &[f64],
        swap_quotes: &[f64],
    ) -> Result<Self, BootstrapError> {
        if meeting_times.is_empty()
            || meeting_times.len() != swap_maturities.len()
            || meeting_times.len() != swap_quotes.len()
            || !initial_rate.is_finite()
            || meeting_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            // The annual annuity is summed payment by payment.
            || swap_maturities.iter().any(|&t| !(t > 0.0 && t <= 10_000.0))
            || swap_quotes.iter().any(|q| !q.is_finite())
            || meeting_times.windows(2).any(|w| w[1] <= w[0])
            || swap_maturities.windows(2).any(|w| w[1] <= w[0])
            || meeting_times
                .iter()
                .zip(swap_maturities)
                .any(|(m, t)| m >= t)
            // Sequential scalar solves below rely on each newly introduced
            // meeting jump appearing first in its matching quote residual.
            // If meeting i occurs no later than maturity i-1 it also enters a
            // previously solved equation, so the system is not triangular.
            || meeting_times
                .iter()
                .skip(1)
                .zip(swap_maturities.iter().take(swap_maturities.len().saturating_sub(1)))
                .any(|(m, prev_mat)| *m <= *prev_mat)
        {
            return Err(BootstrapError::InvalidInput);
        }
        let n = meeting_times.len();
        let mut curve = MeetingDateJumpOisCurve {
            reference_date,
            meeting_times: meeting_times.to_vec(),
            initial_rate,
            meeting_jumps: vec![0.0; n],
        };
        // The system is triangular when meeting dates and swap maturities are
        // sorted: jump i first enters the i-th maturity.  Solving each scalar
        // equation by Brent is more stable than the old unguarded coordinate
        // Newton iteration and guarantees repricing to the requested tolerance.
        for i in 0..n {
            let mut f = |x: f64| {
                curve.meeting_jumps[i] = x;
                meeting_swap_residual(&curve, swap_maturities[i], swap_quotes[i])
            };
            let mut lo = -2.0;
            let mut hi = 2.0;
            let mut flo = f(lo);
            let mut fhi = f(hi);
            for _ in 0..12 {
                if flo.is_finite() && fhi.is_finite() && flo.signum() != fhi.signum() {
                    break;
                }
                lo *= 2.0;
                hi *= 2.0;
                flo = f(lo);
                fhi = f(hi);
            }
            if !flo.is_finite() || !fhi.is_finite() || flo.signum() == fhi.signum() {
                return Err(BootstrapError::Solver(
                    "meeting jump root not bracketed".into(),
                ));
            }
            let root = ql_math::brent_solve(&mut f, lo, hi, 1e-14, 200)
                .map_err(|e| BootstrapError::Solver(e.to_string()))?;
            drop(f);
            curve.meeting_jumps[i] = root;
        }
        let base = swap_maturities
            .iter()
            .zip(swap_quotes)
            .map(|(&maturity, &quote)| meeting_swap_residual(&curve, maturity, quote))
            .collect::<Vec<_>>();
        if base.iter().any(|r| !r.is_finite() || r.abs() > 1e-10) {
            return Err(BootstrapError::Solver(
                "meeting jump calibration failed".into(),
            ));
        }
        let mut jt = nalgebra::DMatrix::zeros(n, n);
        for j in 0..n {
            let jumps: Vec<Dual<1>> = curve
                .meeting_jumps
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect();
            let mut jumps = jumps;
            jumps[j].d[0] = 1.0;
            let ad_curve = MeetingDateJumpOisCurve {
                reference_date,
                meeting_times: meeting_times.to_vec(),
                initial_rate: Dual::from_value(initial_rate),
                meeting_jumps: jumps,
            };
            for i in 0..n {
                jt[(i, j)] =
                    meeting_swap_residual(&ad_curve, swap_maturities[i], swap_quotes[i]).d[0];
            }
        }
        // Quote derivatives are the payment annuities, not -I: F_i = q_i A_i
        // - (1-P_i), hence dF_i/dq_i = A_i.
        let mut jq = nalgebra::DMatrix::zeros(n, n);
        for i in 0..n {
            jq[(i, i)] = meeting_swap_annuity(&curve, swap_maturities[i]);
        }
        Ok(Self {
            curve,
            sensitivity: IftSystemSensitivity::new(jt, jq),
            swap_maturities: swap_maturities.to_vec(),
            swap_quotes: swap_quotes.to_vec(),
        })
    }
    pub fn value_and_meeting_jump_dv01<
        F: Fn(&MeetingDateJumpOisCurve<TapeVar<f64>>) -> TapeVar<f64>,
    >(
        &self,
        pricer: F,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let (value, jumps) = TapeScope::value_and_gradient(&self.curve.meeting_jumps, |vars| {
            pricer(
                &self
                    .curve
                    .to_ad_curve(TapeVar::from_f64(self.curve.initial_rate), vars),
            )
        });
        let quotes = self.sensitivity.vjp(&jumps);
        (value, jumps, quotes)
    }
}
