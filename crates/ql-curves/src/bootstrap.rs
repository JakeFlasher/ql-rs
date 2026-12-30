use crate::curves::{
    DiscountCurve, DiscountCurveSlice, MeetingDateJumpOisCurve, YieldTermStructure, curve_time,
    discount_growth, near_unit_discounts,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope, TapeVar};
use ql_math::{sample_moments::OrderedSum, scaled_math::mul_ratio};
use ql_time::{Date, DayCounter, Frequency, Period};
use std::{any::Any, sync::Arc};
use thiserror::Error;

fn discount_period<T: Real>(
    curve: &impl YieldTermStructure<T>,
    dc: &DayCounter,
    start: Date,
    end: Date,
) -> (f64, T, f64, T) {
    let a = curve_time(dc, curve.reference_date(), start);
    let b = curve_time(dc, curve.reference_date(), end);
    (a, curve.discount_factor(a), b, curve.discount_factor(b))
}

struct ProjectedCoupon<T> {
    start: f64,
    end: f64,
    first: T,
    last: T,
    accrual: f64,
    scale: f64,
}

impl<T: Real> ProjectedCoupon<T> {
    fn resolve(
        projection: &impl YieldTermStructure<T>,
        start: Date,
        end: Date,
        index_dc: &DayCounter,
        curve_dc: &DayCounter,
    ) -> Option<Self> {
        let reference = projection.reference_date();
        if start >= end || end <= reference {
            return None;
        }
        let accrual = index_dc.year_fraction(start, end, None, None);
        if !accrual.is_finite() || accrual <= 0. {
            return None;
        }
        let scale = if start < reference {
            let remaining = index_dc.year_fraction(reference, end, None, None);
            if !remaining.is_finite() || remaining <= 0. {
                return None;
            }
            accrual / remaining
        } else {
            1.
        };
        let start = curve_time(curve_dc, reference, start.max(reference));
        let end = curve_time(curve_dc, reference, end);
        // Distinct dates can share a curve time, e.g. over a Business/252 weekend.
        if !start.is_finite() || !end.is_finite() || end < start {
            return None;
        }
        Some(Self {
            start,
            end,
            first: projection.discount_factor(start),
            last: projection.discount_factor(end),
            accrual,
            scale,
        })
    }

    fn amount(&self, projection: &impl YieldTermStructure<T>) -> T {
        let growth = discount_growth(projection, self.start, self.first, self.end, self.last);
        if self.scale == 1. {
            growth
        } else {
            growth * self.scale
        }
    }
}

/// Project an entitled floating coupon without a fixing history. Returns
/// unit-notional interest and full index accrual. If the reset straddles the
/// projection reference date, apply the remaining period's rate to the full
/// coupon. An unpaid reset ending on or before that date cannot be forecast.
/// Callers decide settlement first. Dated indices requiring fixings use
/// [`crate::RateIndex::fixing`] instead.
#[doc(hidden)]
pub fn project_floating_coupon<T: Real>(
    projection: &impl YieldTermStructure<T>,
    start: Date,
    end: Date,
    index_dc: &DayCounter,
    curve_dc: &DayCounter,
) -> Option<(T, f64)> {
    let coupon = ProjectedCoupon::resolve(projection, start, end, index_dc, curve_dc)?;
    Some((coupon.amount(projection), coupon.accrual))
}

fn deposit_rate<T: Real>(
    curve: &impl YieldTermStructure<T>,
    dc: &DayCounter,
    start: Date,
    end: Date,
) -> T {
    // Both dates must be observable on the projection curve. These helpers have no fixing history.
    if start < curve.reference_date() || start >= end {
        return T::from_f64(f64::NAN);
    }
    let tau = dc.year_fraction(start, end, None, None);
    if !tau.is_finite() || tau <= 0. {
        return T::from_f64(f64::NAN);
    }
    let (a, pa, b, pb) = discount_period(curve, dc, start, end);
    discount_growth(curve, a, pa, b, pb) / tau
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
        deposit_rate(c, &self.day_counter, self.start, self.end)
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
        deposit_rate(c, &self.day_counter, self.fixing_start, self.fixing_end)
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
/// Unadjusted swap accruals used in calibration and portfolio repricing.
/// Anchor month rolls at the start so a short February never shifts later
/// coupons. The last period ends at maturity, even for an irregular stub.
/// Callers validate the frequency before use. `Once` yields a single period.
pub fn swap_periods(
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
        let next = if frequency == Frequency::Once {
            end
        } else if period.months() == 0 {
            prev.add_period(period, false)
        } else {
            months += period.months();
            start.add_months(months, false)
        }
        .min(end);
        (next > prev).then(|| (std::mem::replace(&mut prev, next), next))
    })
}

fn projected_swap_par_rate<T: Real>(
    periods: impl Iterator<Item = (Date, Date)>,
    dc: &DayCounter,
    projection: &impl YieldTermStructure<T>,
    discount: &impl YieldTermStructure<T>,
) -> T {
    let mut fixed = T::zero();
    let mut floating = OrderedSum::default();
    for (prev, next) in periods {
        if next <= discount.reference_date() {
            continue;
        }
        let Some((amount, tau)) = project_floating_coupon(projection, prev, next, dc, dc) else {
            return T::from_f64(f64::NAN);
        };
        let p = discount.discount_factor(curve_time(dc, discount.reference_date(), next));
        fixed += p * tau;
        floating.add(amount * p);
    }
    if fixed.val() > 0. {
        floating.value() / fixed
    } else {
        T::from_f64(f64::NAN)
    }
}

fn single_curve_swap_par_rate<T: Real>(
    start: Date,
    end: Date,
    frequency: Frequency,
    day_counter: &DayCounter,
    c: &impl YieldTermStructure<T>,
) -> T {
    let periods = swap_periods(start, end, frequency);
    if start < c.reference_date() {
        return projected_swap_par_rate(periods, day_counter, c, c);
    }
    let mut ann = T::zero();
    for (prev, next) in periods {
        let tau = day_counter.year_fraction(prev, next, None, None);
        let t = curve_time(day_counter, c.reference_date(), next);
        ann += c.discount_factor(t) * tau;
    }
    let (t0, p0, te, pe) = discount_period(c, day_counter, start, end);
    let floating = if near_unit_discounts(p0, pe) {
        pe * discount_growth(c, t0, p0, te, pe)
    } else {
        p0 - pe
    };
    floating / ann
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
    /// Projection-only quote. A crossing coupon uses the remaining index
    /// period for its rate. Dated OIS with realized accruals require fixings.
    pub fn par_rate<T: Real>(&self, c: &impl YieldTermStructure<T>) -> T {
        single_curve_swap_par_rate(self.start, self.end, self.frequency, &self.day_counter, c)
    }
}
impl<T: Real> CalibrationHelper<T> for OisSwapInstrument {
    fn residual(&self, c: &impl YieldTermStructure<T>) -> T {
        self.par_rate(c) - self.fixed_rate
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
        single_curve_swap_par_rate(self.start, self.end, self.frequency, &self.day_counter, c)
            - self.fixed_rate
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
    /// Projection-only simple quote. An expired reset has no forward rate.
    pub fn par_spread<T: Real>(&self, c: &impl YieldTermStructure<T>) -> T {
        let dc = &self.day_counter;
        let Some((amount, tau)) = project_floating_coupon(c, self.start, self.end, dc, dc) else {
            return T::from_f64(f64::NAN);
        };
        amount / tau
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

#[derive(Debug, Clone)]
pub(crate) struct CalibratedSystemSnapshot {
    parameters: Vec<f64>,
    quotes: Vec<f64>,
    curves: Vec<DiscountCurve>,
    pub(crate) sensitivity: IftSystemSensitivity,
}

pub(crate) fn same_jacobians(a: &IftSystemSensitivity, b: &IftSystemSensitivity) -> bool {
    // Compare contiguous entries in full, including inactive quote columns.
    let same = |x: &DMatrix<f64>, y: &DMatrix<f64>| {
        x.shape() == y.shape()
            && x.as_slice()
                .iter()
                .zip(y.as_slice())
                .fold(true, |eq, (l, r)| eq & (l == r))
    };
    same(&a.j_theta, &b.j_theta) && same(&a.j_q, &b.j_q)
}

impl CalibratedSystemSnapshot {
    pub(crate) fn new(
        parameters: &[f64],
        quotes: &[f64],
        curves: &[DiscountCurve],
        sensitivity: &IftSystemSensitivity,
    ) -> Self {
        Self {
            parameters: parameters.to_vec(),
            quotes: quotes.to_vec(),
            curves: curves.to_vec(),
            sensitivity: sensitivity.clone(),
        }
    }

    pub(crate) fn matches(
        &self,
        parameters: &[f64],
        quotes: &[f64],
        curves: &[DiscountCurve],
        sensitivity: &IftSystemSensitivity,
    ) -> bool {
        self.parameters == parameters
            && self.quotes == quotes
            && self.curves == curves
            && same_jacobians(&self.sensitivity, sensitivity)
    }
}

// Unchecked methods retain their original result dimensions on mutation.
// A detached calibration has no current PV or quote sensitivities.
pub(crate) struct SnapshotRisk<'a> {
    pub(crate) sensitivity: &'a IftSystemSensitivity,
    pub(crate) current: bool,
}

impl SnapshotRisk<'_> {
    pub(crate) fn vjp(&self, g: &[f64]) -> Vec<f64> {
        if self.current {
            self.sensitivity.vjp(g)
        } else {
            vec![f64::NAN; self.sensitivity.j_q.ncols()]
        }
    }
    pub(crate) fn jvp(&self, v: &[f64]) -> Vec<f64> {
        if self.current {
            self.sensitivity.jvp(v)
        } else {
            vec![f64::NAN; self.sensitivity.j_theta.nrows()]
        }
    }
    pub(crate) fn jacobian(&self) -> DMatrix<f64> {
        if self.current {
            self.sensitivity.jacobian_dtheta_dq()
        } else {
            DMatrix::from_element(
                self.sensitivity.j_theta.nrows(),
                self.sensitivity.j_q.ncols(),
                f64::NAN,
            )
        }
    }
    pub(crate) fn value(
        &self,
        parameters: &[f64],
        pricer: impl FnOnce(&[TapeVar]) -> TapeVar,
    ) -> (f64, Vec<f64>) {
        if !self.current {
            return (f64::NAN, self.vjp(&[]));
        }
        let (value, pillar) = TapeScope::value_and_gradient(parameters, pricer);
        (value, self.vjp(&pillar))
    }
}

/// Checked quote curvature requires an unchanged calibration. Infallible
/// risk methods return NaNs after mutation until the snapshot is restored.
/// Raw systems built by [Self::new] retain their matrix-based fallback.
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
    snapshot: Option<Arc<CalibratedSystemSnapshot>>,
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
// The OIS rows and their retained jets are identical in single- and dual-curve systems.
// Return the constant OIS jets for the forward rows.
fn single_curve_rows(
    curve: &DiscountCurve,
    helpers: &[&dyn SingleCurveHelper],
    quotes: &[f64],
    jt: &mut DMatrix<f64>,
    jq: &mut DMatrix<f64>,
    row_jets: &mut Vec<Option<RetainedRowJet2>>,
) -> DiscountCurve<Dual2<2>> {
    let k = helpers.len();
    let mut cd1 = curve.frozen::<Dual<1>>();
    let mut cd2 = curve.frozen::<Dual2<2>>();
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
    cd2
}

impl CalibratedCurveSystem {
    pub fn from_single_curve_helpers(
        reference_date: Date,
        helpers: &[&dyn SingleCurveHelper],
    ) -> Result<Self, BootstrapError> {
        TapeScope::probe(|| Self::calibrate_single(reference_date, helpers))
    }
    fn calibrate_single(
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

        single_curve_rows(&curve, helpers, &quotes, &mut jt, &mut jq, &mut row_jets);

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
        TapeScope::probe(|| Self::calibrate_pair(reference_date, ois_helpers, fwd_helpers))
    }
    fn calibrate_pair(
        reference_date: Date,
        ois_helpers: &[&dyn SingleCurveHelper],
        fwd_helpers: &[IrsSwapInstrument],
    ) -> Result<Self, BootstrapError> {
        let ois = bootstrap_piecewise_curve_helpers(reference_date, ois_helpers)?;
        let times = fwd_helpers
            .iter()
            .map(|h| curve_time(&h.day_counter, reference_date, h.end))
            .collect();
        let fwd = bootstrap_discount_pillars(
            reference_date,
            times,
            |i| fwd_helpers[i].fixed_rate,
            |i, projection| fwd_helpers[i].residual_with_discount(projection, &ois),
        )?;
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

        let mut oc2 =
            single_curve_rows(&ois, ois_helpers, &quotes, &mut jt, &mut jq, &mut row_jets);
        let mut fc2 = DiscountCurve::new(
            reference_date,
            fwd.times.clone(),
            fwd.discounts
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
        );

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

#[derive(Clone, Copy)]
pub(crate) enum CurveLayout<'a> {
    OisForward,
    Global,
    Spread(&'a [f64]),
}

impl CurveLayout<'_> {
    fn log_df_column(self, partial: f64, parameters: &[f64], j: usize) -> f64 {
        match self {
            Self::OisForward | Self::Global => partial * parameters[j],
            Self::Spread(times) => partial / times[j].max(1e-4),
        }
    }
}

/// Equilibrate for rank checks only. The original matrix retains tiny
/// couplings which can be material after multiplying by the holding.
pub(crate) struct EquilibratedIft<'a> {
    layout: CurveLayout<'a>,
    parameters: &'a [f64],
    quotes: &'a [f64],
    sensitivity: &'a IftSystemSensitivity,
    dimless_scales: Vec<f64>,
    row_scales: Vec<f64>,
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
        layout: CurveLayout<'a>,
    ) -> Result<Self, BootstrapError> {
        let n = parameters.len();
        let a = &sensitivity.j_theta;
        let b = &sensitivity.j_q;
        // Only native rows with one private quote use diagonal contractions.
        // Raw systems with coupled quote blocks retain their full matrix.
        if b.column_iter()
            .enumerate()
            .any(|(i, col)| col.iter().enumerate().any(|(j, &v)| i != j && v != 0.))
        {
            return Err(BootstrapError::InvalidInput);
        }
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
                let d_ij = layout.log_df_column(a_ij, parameters, j).abs();
                if !d_ij.is_finite() {
                    return Err(BootstrapError::Solver(
                        "non-finite calibration Jacobian".into(),
                    ));
                }
                r_dimless = r_dimless.max(d_ij);
            }
            let b_max = b[(i, i)].abs();
            if !b_max.is_finite() {
                return Err(BootstrapError::Solver("non-finite quote Jacobian".into()));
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
                CurveLayout::Global => r_dimless <= 1e-18 * b_max * quotes[i].abs().max(1.0),
                CurveLayout::Spread(_) => false,
            };
            if b_max > 0.0 && near_singular {
                return Err(BootstrapError::Solver(
                    "near-singular calibration Jacobian".into(),
                ));
            }
            row_scales.push(r_max);
            dimless_scales.push(r_dimless);
        }

        // Physical log-DF Jacobian F_{ln theta} row-equilibrated without per-column rescaling,
        // so unidentifiable / cubic-inflection columns cannot be normalized back to O(1).
        let m_hat = DMatrix::from_fn(n, n, |i, j| {
            layout.log_df_column(a[(i, j)], parameters, j) / dimless_scales[i]
        });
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

        Ok(Self {
            layout,
            parameters,
            quotes,
            sensitivity,
            dimless_scales,
            row_scales,
        })
    }

    pub(crate) fn solve_jacobian(&self) -> Result<DMatrix<f64>, BootstrapError> {
        let x = self.sensitivity.jacobian_dtheta_dq();
        if x.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite tangent calibration sensitivity".into(),
            ));
        }
        Ok(x)
    }

    fn solve_tangent(&self, dir: &[f64]) -> Result<Vec<f64>, BootstrapError> {
        let x = self.sensitivity.jvp(dir);
        if x.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite tangent calibration sensitivity".into(),
            ));
        }
        Ok(x)
    }

    fn solve_scaled_adjoint(&self, g_theta: &[f64]) -> Result<Vec<f64>, BootstrapError> {
        // For each native row obtain scale_i * (A^-T g)_i in one solve.
        // Pre-dividing coefficients of A by the row scale may round them away.
        let mut adjoint = self.sensitivity.clone();
        for (i, &scale) in self.row_scales.iter().enumerate() {
            adjoint.j_q[(i, i)] = -scale;
        }
        let hat_lambda = adjoint.vjp(g_theta);
        if hat_lambda.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite adjoint calibration sensitivity".into(),
            ));
        }
        Ok(hat_lambda)
    }

    fn quote_gradient(&self, gradient: &[f64], direct: &[f64]) -> Result<Vec<f64>, BootstrapError> {
        let mut dv = self.sensitivity.vjp(gradient);
        for (v, &g) in dv.iter_mut().zip(direct) {
            *v += g;
        }
        if dv.iter().any(|x| !x.is_finite()) {
            return Err(BootstrapError::Solver("non-finite quote DV01".into()));
        }
        Ok(dv)
    }

    pub(crate) fn value_and_par_dv01(
        &self,
        pricer: impl FnOnce(&[TapeVar]) -> TapeVar,
    ) -> Result<(f64, Vec<f64>), BootstrapError> {
        let (value, g_theta) = TapeScope::value_and_gradient(self.parameters, pricer);
        if !value.is_finite() || g_theta.iter().any(|x| !x.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite holding value or pillar gradient".into(),
            ));
        }
        Ok((value, self.quote_gradient(&g_theta, &[])?))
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
        let mut sum = OrderedSum::default();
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
                    CurveLayout::OisForward | CurveLayout::Spread(_) => {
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
            if hat_lambda[r] != 0.0 && res.d2[0][1] != 0. {
                sum.add(mul_ratio(hat_lambda[r], res.d2[0][1], row_scales[r]));
            }
        }
        let sum = sum.value();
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
        let dv01 = self.quote_gradient(g_theta, g_q)?;
        let mut gamma = x_mat.transpose() * &holding.pillars * &x_mat;
        if let Some((htq, hqq)) = &holding.direct {
            let cross = x_mat.transpose() * htq;
            gamma += &cross + cross.transpose();
            gamma += hqq;
        }

        let m = self.quotes.len();
        TapeScope::probe(|| -> Result<(), BootstrapError> {
            let mut curves = make_curves()?;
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

            Ok(())
        })?;
        if matches!(self.layout, CurveLayout::Global) {
            for a in 0..m {
                for b in (a + 1)..m {
                    let sym = gamma[(a, b)].midpoint(gamma[(b, a)]);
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
        let corr = TapeScope::probe(|| {
            self.contract_pair(
                &mut make_curves()?,
                (x_u.as_slice(), dir_u),
                (x_v.as_slice(), dir_v),
                hat_lambda.as_slice(),
                true,
            )
        })?;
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
        self.snapshot = Some(Arc::new(CalibratedSystemSnapshot::new(
            &self.parameters,
            &self.quotes,
            &self.curves,
            &self.sensitivity,
        )));
    }

    fn risk(&self) -> SnapshotRisk<'_> {
        match &self.snapshot {
            None => SnapshotRisk {
                sensitivity: &self.sensitivity,
                current: true,
            },
            Some(snap) => SnapshotRisk {
                sensitivity: &snap.sensitivity,
                current: self.ois_pillars == snap.curves[0].times.len()
                    && snap.matches(
                        &self.parameters,
                        &self.quotes,
                        &self.curves,
                        &self.sensitivity,
                    ),
            },
        }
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
        let risk = self.risk();
        if !risk.current {
            return Err(BootstrapError::Solver(
                "stale or mutated calibrated curve snapshot".into(),
            ));
        }
        EquilibratedIft::factor(
            &self.parameters,
            &self.quotes,
            risk.sensitivity,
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
        self.risk().vjp(p)
    }
    pub fn jvp(&self, q: &[f64]) -> Vec<f64> {
        self.risk().jvp(q)
    }
    pub fn value_and_par_dv01<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        self.risk().value(&self.parameters, pricer)
    }
    pub fn value_par_dv01_and_gamma<F>(&self, pricer: F) -> (f64, Vec<f64>, DMatrix<f64>)
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let risk = self.risk();
        if !risk.current {
            return (f64::NAN, risk.vjp(&[]), risk.jacobian());
        }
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
        let j = risk.jacobian();
        let lambda = if self.instruments.len() == k {
            let g_vec = DVector::from_vec(g.clone());
            Some(
                risk.sensitivity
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
        let dv = risk.vjp(&g);
        (value, dv, gamma)
    }
}

// Compatibility path for helpers without AD. Perturb one strictly positive
// discount at a time and accumulate tangents in the supplied curve/node order.
pub(crate) fn directional_residual(
    curves: &[DiscountCurve<Dual<1>>],
    evaluate: impl Fn(&[DiscountCurve]) -> f64,
) -> Dual<1> {
    let mut primal = Vec::with_capacity(curves.len());
    for c in curves {
        let Ok(curve) = DiscountCurve::try_new(
            c.reference_date,
            c.times.clone(),
            c.discounts.iter().map(|x| x.val).collect(),
        ) else {
            return Dual {
                val: f64::NAN,
                d: [f64::NAN],
            };
        };
        primal.push(curve);
    }
    let val = evaluate(&primal);
    let mut tangent = 0.;
    for (k, curve) in curves.iter().enumerate() {
        for (i, node) in curve
            .discounts
            .iter()
            .enumerate()
            .filter(|(_, n)| n.d[0] != 0.)
        {
            let x = node.val;
            let lo = (x * (1.0 - 1e-6)).min(x.next_down()).max(f64::from_bits(1));
            let hi = (x * (1.0 + 1e-6)).max(x.next_up()).min(f64::MAX);
            primal[k].discounts[i] = lo;
            let minus = evaluate(&primal);
            primal[k].discounts[i] = hi;
            let plus = evaluate(&primal);
            primal[k].discounts[i] = x;
            tangent += node.d[0] * ((plus - minus) / (hi - lo));
        }
    }
    Dual { val, d: [tangent] }
}

pub trait SingleCurveHelper: Send + Sync + Any {
    fn as_any(&self) -> &dyn Any;
    fn pillar_time(&self, reference_date: Date) -> f64;
    fn quote_value(&self) -> f64;
    fn residual_curve(&self, curve: &DiscountCurve<f64>) -> f64;
    fn residual_curve_dual(&self, curve: &DiscountCurve<Dual<1>>) -> Dual<1> {
        directional_residual(std::slice::from_ref(curve), |cs| {
            self.residual_curve(&cs[0])
        })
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

// Keep the concrete, erased and retained calibration equations identical.
// Workspace helpers use fair minus quoted unless they supply a different
// residual (e.g. futures quoted in price points but solved in rates).
#[doc(hidden)]
#[macro_export]
macro_rules! impl_single_curve_helper {
    ($ty:ty, |$this:ident| ($clock:expr, $date:expr, $market:expr) $(,)?) => {
        $crate::impl_single_curve_helper!($ty, |$this| ($clock, $date, $market), |h, c, q| {
            use ::ql_ad::Real as _;
            h.implied_quote(c)
                .ok()
                .map(|fair| fair - q)
                .filter(|value| value.all_lanes_finite())
                .unwrap_or_else(|| ::ql_ad::Real::from_f64(f64::NAN))
        });
    };
    ($ty:ty, |$this:ident| ($clock:expr, $date:expr, $market:expr),
     |$s:ident, $c:ident, $q:ident| $res:expr $(,)?) => {
        impl $crate::SingleCurveHelper for $ty {
            fn as_any(&self) -> &dyn ::std::any::Any {
                self
            }
            fn pillar_time(&self, reference_date: ::ql_time::Date) -> f64 {
                let $this = self;
                $crate::curve_time($clock, reference_date, $date)
            }
            fn quote_value(&self) -> f64 {
                let $this = self;
                $market
            }
            fn residual_curve(&self, curve: &$crate::DiscountCurve<f64>) -> f64 {
                let ($s, $c, $q) = (self, curve, $crate::SingleCurveHelper::quote_value(self));
                $res
            }
            fn residual_curve_dual(
                &self,
                curve: &$crate::DiscountCurve<::ql_ad::Dual<1>>,
            ) -> ::ql_ad::Dual<1> {
                let quote = ::ql_ad::Dual::from_value($crate::SingleCurveHelper::quote_value(self));
                let ($s, $c, $q) = (self, curve, quote);
                $res
            }
            fn residual_curve_jet2(
                &self,
                curve: &$crate::DiscountCurve<::ql_ad::Dual2<2>>,
                quote: ::ql_ad::Dual2<2>,
            ) -> Option<::ql_ad::Dual2<2>> {
                let ($s, $c, $q) = (self, curve, quote);
                Some($res)
            }
            fn boxed_jet2_evaluator(&self) -> Option<$crate::SingleCurveJet2Evaluator> {
                let this = self.clone();
                Some(::std::sync::Arc::new(move |curve, quote| {
                    let ($s, $c, $q) = (&this, curve, quote);
                    $res
                }))
            }
            fn residual_yts(&self, curve: &dyn $crate::YieldTermStructure<f64>) -> Option<f64> {
                let ($s, $c, $q) = (self, &curve, $crate::SingleCurveHelper::quote_value(self));
                Some($res)
            }
            fn residual_yts_dual(
                &self,
                curve: &dyn $crate::YieldTermStructure<::ql_ad::Dual<1>>,
            ) -> Option<::ql_ad::Dual<1>> {
                let quote = ::ql_ad::Dual::from_value($crate::SingleCurveHelper::quote_value(self));
                let ($s, $c, $q) = (self, &curve, quote);
                Some($res)
            }
            fn residual_yts_jet2(
                &self,
                curve: &dyn $crate::YieldTermStructure<::ql_ad::Dual2<2>>,
                quote: ::ql_ad::Dual2<2>,
            ) -> Option<::ql_ad::Dual2<2>> {
                let ($s, $c, $q) = (self, &curve, quote);
                Some($res)
            }
            fn boxed_yts_jet2_evaluator(&self) -> Option<$crate::SingleCurveYtsJet2Evaluator> {
                let this = self.clone();
                Some(::std::sync::Arc::new(move |curve, quote| {
                    let ($s, $c, $q) = (&this, &curve, quote);
                    $res
                }))
            }
        }
    };
}

impl_single_curve_helper!(
    DepositInstrument,
    |h| (&h.day_counter, h.end, h.quote),
    |s, c, q| s.par_rate(c) - q
);
impl_single_curve_helper!(
    FraInstrument,
    |h| (&h.day_counter, h.fixing_end, h.quote),
    |s, c, q| s.par_rate(c) - q
);
impl_single_curve_helper!(
    BasisSwapInstrument,
    |h| (&h.day_counter, h.end, h.spread),
    |s, c, q| s.par_spread(c) - q
);
impl_single_curve_helper!(
    OisSwapInstrument,
    |h| (&h.day_counter, h.end, h.fixed_rate),
    |s, c, q| s.par_rate(c) - q
);

// Locate a sign-changing crossing on the positive-DF domain. An exactly zero
// residual is not sufficient when the helper is independent of this pillar.
fn pillar_root(mut f: impl FnMut(f64) -> f64) -> Result<f64, BootstrapError> {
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
    if let Some(x) = exact.filter(|&x| a.min(b) <= x && x <= a.max(b)) {
        return Ok(df(x));
    }

    // The log bracket covers the positive domain, but adjacent logarithms
    // can be hundreds of discount ticks apart. Keep the final crossing and
    // finish in the units that the calibrated curve actually stores.
    let mut bracket = [(0., 0.); 2];
    let root_log = ql_math::brent_solve(
        |x| {
            let d = df(x);
            let y = f(d);
            bracket[usize::from(y > 0.)] = (d, y);
            y
        },
        a.min(b),
        a.max(b),
        2e-15,
        256,
    )
    .map_err(|e| BootstrapError::Solver(e.to_string()))?;
    if bracket[0].1 == 0. {
        return Ok(df(root_log));
    }
    loop {
        let [(lo, flo), (hi, fhi)] = bracket;
        // Positive IEEE bit patterns are ordered, including subnormal DFs.
        let mid = f64::from_bits(lo.to_bits().midpoint(hi.to_bits()));
        if mid == lo || mid == hi {
            let prefer_hi = fhi < -flo || (fhi == -flo && df(root_log) == hi);
            return Ok(if prefer_hi { hi } else { lo });
        }
        let y = f(mid);
        if !y.is_finite() {
            return Err(failure());
        }
        if y == 0. {
            return Ok(mid);
        }
        bracket[usize::from(y > 0.)] = (mid, y);
    }
}

fn verify_pillar_root(
    f: &mut impl FnMut(f64) -> f64,
    root: f64,
) -> Result<(f64, f64), BootstrapError> {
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
    // At the bottom of the subnormal range a relative bump can round
    // back to the same discount. Use at least one tick on each available side.
    let yl = f(df((root_log - h).max(min))
        .min(root.next_down())
        .max(f64::from_bits(1)));
    let yr = f(df((root_log + h).min(max))
        .max(root.next_up())
        .min(f64::MAX));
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
    Ok((residual, scale))
}

/// Bootstrap ordered positive discount nodes. Each helper must depend only on
/// its own and prior pillars and have an identifiable crossing in a contiguous
/// finite valuation range reachable from the trial discounts (1, 1e-6, or 2).
/// A sign change for an arbitrary nonlinear helper does not prove global uniqueness.
pub fn bootstrap_piecewise_curve_helpers(
    reference_date: Date,
    helpers: &[&dyn SingleCurveHelper],
) -> Result<DiscountCurve<f64>, BootstrapError> {
    let times = helpers
        .iter()
        .map(|h| h.pillar_time(reference_date))
        .collect();
    bootstrap_discount_pillars(
        reference_date,
        times,
        |i| helpers[i].quote_value(),
        |i, curve| helpers[i].residual_curve(curve),
    )
}

fn bootstrap_discount_pillars(
    reference_date: Date,
    times: Vec<f64>,
    quote: impl Fn(usize) -> f64,
    residual: impl Fn(usize, &DiscountCurve) -> f64,
) -> Result<DiscountCurve, BootstrapError> {
    let n = times.len();
    let mut trial_curve = DiscountCurve::try_new(reference_date, times, vec![1.0; n])
        .map_err(|_| BootstrapError::InvalidInput)?;
    if (0..n).any(|i| !quote(i).is_finite()) {
        return Err(BootstrapError::InvalidInput);
    }
    let mut solved_rows = Vec::with_capacity(n);
    for k in 0..n {
        let mut f = |d: f64| {
            trial_curve.discounts[k] = d;
            TapeScope::probe(|| residual(k, &trial_curve))
        };
        let d_k = pillar_root(&mut f)?;
        solved_rows.push(verify_pillar_root(&mut f, d_k)?);
        trial_curve.discounts[k] = d_k;
    }
    for i in 0..n - 1 {
        let d_cal = trial_curve.discounts[i];
        let mut f = |d: f64| {
            trial_curve.discounts[i] = d;
            TapeScope::probe(|| residual(i, &trial_curve))
        };
        let (r_final, _) = verify_pillar_root(&mut f, d_cal)?;
        trial_curve.discounts[i] = d_cal;
        let (original, scale) = solved_rows[i];
        if (r_final - original).abs() > 64.0 * f64::EPSILON * scale {
            return Err(BootstrapError::Solver(
                "no identifiable positive discount factor".into(),
            ));
        }
    }
    Ok(trial_curve)
}
impl IrsSwapInstrument {
    /// Projection-only quote on payments after the discount reference date.
    /// A crossing reset uses its remaining index period. Returns NaN if no
    /// payments remain or an unpaid coupon cannot be projected.
    pub fn par_rate_with_discount<T: Real>(
        &self,
        projection: &impl YieldTermStructure<T>,
        discount: &impl YieldTermStructure<T>,
    ) -> T {
        projected_swap_par_rate(
            swap_periods(self.start, self.end, self.frequency),
            &self.day_counter,
            projection,
            discount,
        )
    }

    pub fn residual_with_discount<T: Real>(
        &self,
        projection: &impl YieldTermStructure<T>,
        discount: &impl YieldTermStructure<T>,
    ) -> T {
        self.par_rate_with_discount(projection, discount) - self.fixed_rate
    }
}
pub(crate) fn aligned_basis_legs<T: Real>(
    periods: impl Iterator<Item = (Date, Date)>,
    leg1: &impl YieldTermStructure<T>,
    leg2: &impl YieldTermStructure<T>,
    discount: &impl YieldTermStructure<T>,
    dc: &DayCounter,
    leg1_dc: &DayCounter,
    leg2_dc: &DayCounter,
) -> (T, T) {
    let mut cash = OrderedSum::default();
    let mut annuity = T::zero();
    for (start, end) in periods {
        if end <= discount.reference_date() {
            continue;
        }
        let (Some(a), Some(b)) = (
            ProjectedCoupon::resolve(leg1, start, end, leg1_dc, dc),
            ProjectedCoupon::resolve(leg2, start, end, leg2_dc, dc),
        ) else {
            return (T::from_f64(f64::NAN), T::from_f64(f64::NAN));
        };
        let p = discount.discount_factor(curve_time(dc, discount.reference_date(), end));
        annuity += p * b.accrual;
        // A common annualization preserves the cancellation of unit principal
        // even for two gross returns too small to move a net return off −1.
        let basis = if a.scale == b.scale
            && !near_unit_discounts(a.first, a.last)
            && !near_unit_discounts(b.first, b.last)
        {
            (a.first / a.last - b.first / b.last) * a.scale
        } else {
            a.amount(leg1) - b.amount(leg2)
        };
        cash.add(basis * p);
    }
    (cash.value(), annuity)
}

impl BasisSwapInstrument {
    /// Quarterly legs with a short final coupon and the quoted spread on leg 2.
    pub fn residual_two_curves<T: Real>(
        &self,
        leg1: &impl YieldTermStructure<T>,
        leg2: &impl YieldTermStructure<T>,
        discount: &impl YieldTermStructure<T>,
    ) -> T {
        let dc = &self.day_counter;
        let (x, annuity) = aligned_basis_legs(
            swap_periods(self.start, self.end, Frequency::Quarterly),
            leg1,
            leg2,
            discount,
            dc,
            dc,
            dc,
        );
        if annuity.val() > 0. {
            x / annuity - T::from_f64(self.spread)
        } else {
            T::from_f64(f64::NAN)
        }
    }
}

#[derive(Debug, Clone)]
pub struct CalibratedMeetingJumpOisCurve {
    pub curve: MeetingDateJumpOisCurve<f64>,
    pub sensitivity: IftSystemSensitivity,
    pub swap_maturities: Vec<f64>,
    pub swap_quotes: Vec<f64>,
}

// Return the par residual and its quote derivative, the annual fixed-leg annuity.
fn meeting_swap_row<T: Real>(
    curve: &MeetingDateJumpOisCurve<T>,
    maturity: f64,
    quote: f64,
) -> (T, T) {
    let (prior, last) =
        crate::curves::fixed_leg_parts(maturity, 1., |_, t| curve.discount_factor(t));
    let log_df = -curve.integrated_rate(maturity);
    let annuity = prior + log_df.exp() * last;
    (annuity * quote + log_df.exp_m1(), annuity)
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
            // A jump at the previous maturity first affects later discounts.
            || meeting_times[1..].iter().zip(swap_maturities).any(|(m, t)| m < t)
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
        // Each par residual crosses zero downwards as its own jump increases.
        for i in 0..n {
            let (t, q) = (swap_maturities[i], swap_quotes[i]);
            let initial = meeting_swap_row(&curve, t, q).0;
            let root =
                ql_math::solve_monotone_spread_brent(initial, initial.signum(), 200, (), |jump| {
                    curve.meeting_jumps[i] = jump;
                    let value = meeting_swap_row(&curve, t, q).0;
                    Ok(value.is_finite().then_some(value))
                })
                .map_err(|()| BootstrapError::Solver("meeting jump root not bracketed".into()))?;
            curve.meeting_jumps[i] = root;
        }
        let mut jt = DMatrix::zeros(n, n);
        let mut jq = DMatrix::zeros(n, n);
        let mut ad_curve = MeetingDateJumpOisCurve {
            reference_date,
            meeting_times: meeting_times.to_vec(),
            initial_rate: Dual::<1>::from_value(initial_rate),
            meeting_jumps: curve
                .meeting_jumps
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect(),
        };
        for i in 0..n {
            let (residual, annuity) = meeting_swap_row(&curve, swap_maturities[i], swap_quotes[i]);
            if !residual.is_finite()
                || residual.abs() > 1e-10
                || !annuity.is_finite()
                || annuity <= 0.
            {
                return Err(BootstrapError::Solver(
                    "meeting jump calibration failed".into(),
                ));
            }
            jq[(i, i)] = annuity;
            for j in 0..=i {
                ad_curve.meeting_jumps[j].d[0] = 1.;
                let (r, _) = meeting_swap_row(&ad_curve, swap_maturities[i], swap_quotes[i]);
                ad_curve.meeting_jumps[j].d[0] = 0.;
                jt[(i, j)] = r.d[0];
                if !jt[(i, j)].is_finite() || (i == j && jt[(i, j)] == 0.) {
                    return Err(BootstrapError::Solver(
                        "invalid meeting jump Jacobian".into(),
                    ));
                }
            }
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
