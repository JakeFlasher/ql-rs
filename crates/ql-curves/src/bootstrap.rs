use crate::curves::{
    DiscountCurve, DiscountCurveSlice, MeetingDateJumpOisCurve, YieldTermStructure,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope, TapeVar};
use ql_time::{Date, DayCounter, Frequency, Period};
use std::any::Any;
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
impl<T: Real> CalibrationHelper<T> for FraInstrument {
    fn residual(&self, c: &impl YieldTermStructure<T>) -> T {
        let t1 = curve_time(&self.day_counter, c.reference_date(), self.fixing_start);
        let t2 = curve_time(&self.day_counter, c.reference_date(), self.fixing_end);
        (c.discount_factor(t1) / c.discount_factor(t2) - T::one())
            / self
                .day_counter
                .year_fraction(self.fixing_start, self.fixing_end, None, None)
            - self.quote
    }
    fn quote(&self) -> f64 {
        self.quote
    }
}
fn single_curve_swap_residual<T: Real>(
    start: Date,
    end: Date,
    frequency: Frequency,
    day_counter: &DayCounter,
    fixed_rate: f64,
    c: &impl YieldTermStructure<T>,
) -> T {
    let mut ann = T::zero();
    let mut prev = start;
    let period = Period::from(frequency);
    while prev < end {
        let next = prev.add_period(period, false).min(end);
        let tau = day_counter.year_fraction(prev, next, None, None);
        let t = curve_time(day_counter, c.reference_date(), next);
        ann += c.discount_factor(t) * tau;
        prev = next;
    }
    let p0 = c.discount_factor(curve_time(day_counter, c.reference_date(), start));
    let pe = c.discount_factor(curve_time(day_counter, c.reference_date(), end));
    (p0 - pe) / ann - fixed_rate
}

#[derive(Debug, Clone, PartialEq)]
pub struct OisSwapInstrument {
    pub start: Date,
    pub end: Date,
    pub fixed_rate: f64,
    pub frequency: Frequency,
    pub day_counter: DayCounter,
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
impl<T: Real> CalibrationHelper<T> for BasisSwapInstrument {
    fn residual(&self, c: &impl YieldTermStructure<T>) -> T {
        let t1 = curve_time(&self.day_counter, c.reference_date(), self.start);
        let t2 = curve_time(&self.day_counter, c.reference_date(), self.end);
        (c.discount_factor(t1) / c.discount_factor(t2) - T::one())
            / self
                .day_counter
                .year_fraction(self.start, self.end, None, None)
            - self.spread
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
        let mut jt = DMatrix::zeros(k, k);
        let nodes = theta
            .iter()
            .copied()
            .map(Dual::from_value)
            .collect::<Vec<_>>();
        let mut cd = DiscountCurve::new(reference_date, curve.times.clone(), nodes);
        for j in 0..k {
            cd.discounts[j].d[0] = 1.0;
            for i in 0..k {
                jt[(i, j)] = helpers[i].residual_curve_dual(&cd).d[0];
            }
            cd.discounts[j].d[0] = 0.0;
        }
        let jq = -DMatrix::identity(k, k);
        let mut out = Self::new(
            theta,
            helpers.iter().map(|h| h.quote_value()).collect(),
            jt,
            jq,
            vec![curve],
        );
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
        for k in 0..fwd_helpers.len() {
            let h = &fwd_helpers[k];
            let mut f = |d: f64| {
                trial_curve.discounts[k] = d;
                h.residual_with_discount(&trial_curve, &ois).val()
            };
            trial_curve.discounts[k] = pillar_root(&mut f, h.fixed_rate)?;
        }
        let fwd = trial_curve;
        let mut params = ois.discounts.clone();
        params.extend_from_slice(&fwd.discounts);
        let ko = ois.discounts.len();
        let k = params.len();
        let mut jt = DMatrix::zeros(k, k);
        let ois_nodes = ois
            .discounts
            .iter()
            .copied()
            .map(Dual::from_value)
            .collect::<Vec<_>>();
        let fwd_nodes = fwd
            .discounts
            .iter()
            .copied()
            .map(Dual::from_value)
            .collect::<Vec<_>>();
        let mut oc = DiscountCurve::new(reference_date, ois.times.clone(), ois_nodes);
        let mut fc = DiscountCurve::new(reference_date, fwd.times.clone(), fwd_nodes);
        for j in 0..k {
            if j < ko {
                oc.discounts[j].d[0] = 1.0;
            } else {
                fc.discounts[j - ko].d[0] = 1.0;
            }
            for (i, helper) in ois_helpers.iter().enumerate() {
                jt[(i, j)] = helper.residual_curve_dual(&oc).d[0];
            }
            for (i, helper) in fwd_helpers.iter().enumerate() {
                jt[(ko + i, j)] = helper.residual_with_discount(&fc, &oc).d[0];
            }
            if j < ko {
                oc.discounts[j].d[0] = 0.0;
            } else {
                fc.discounts[j - ko].d[0] = 0.0;
            }
        }
        let jq = -DMatrix::identity(k, k);
        let mut quotes = ois_helpers
            .iter()
            .map(|h| h.quote_value())
            .collect::<Vec<_>>();
        quotes.extend(fwd_helpers.iter().map(|h| h.fixed_rate));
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
        Ok(out)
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
        }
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
        let guard = TapeScope::guard();
        let vars: Vec<_> = self
            .parameters
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let out = pricer(&vars);
        let adj = TapeScope::gradient_from(out);
        let pillar: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
        let value = out.val;
        let _ = guard.stop();
        (value, self.sensitivity.vjp(&pillar))
    }
    pub fn value_par_dv01_and_gamma<F>(&self, pricer: F) -> (f64, Vec<f64>, DMatrix<f64>)
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let guard = TapeScope::guard_with_hessian();
        let vars: Vec<_> = self
            .parameters
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let out = pricer(&vars);
        let tape = guard.stop().expect("active Hessian tape");
        let (value, g, h) = tape.value_grad_and_hessian(&out, &vars);
        let k = g.len();
        let j = self.sensitivity.jacobian_dtheta_dq();
        let mut h_eff = DMatrix::from_fn(k, k, |i, j| h[i][j]);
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
            if k <= 64 {
                // A compact second-order jet keeps the calibration Hessian off
                // the stack in ordinary strips; very wide systems should use
                // the pairwise helper API rather than allocating an N² jet per
                // node.
                let seeded: Vec<Dual2<64>> = self
                    .parameters
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| Dual2::<64>::variable(x, i))
                    .collect();
                for (m, instrument) in self.instruments.iter().enumerate() {
                    let residual =
                        instrument_residual_with_pillars(instrument, &seeded, self.ois_pillars);
                    for i in 0..k {
                        for jcol in i..k {
                            let hij = residual.d2[i][jcol];
                            h_eff[(i, jcol)] -= lambda[m] * hij;
                            if i != jcol {
                                h_eff[(jcol, i)] -= lambda[m] * hij;
                            }
                        }
                    }
                }
            } else {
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
                            let residual = instrument_residual_with_pillars(
                                instrument,
                                &seeded,
                                self.ois_pillars,
                            );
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

impl SingleCurveHelper for DepositInstrument {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.day_counter
            .year_fraction(reference_date, self.end, None, None)
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
        self.par_rate(c).val() - self.quote
    }
    fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.par_rate(c) - self.quote
    }
}
impl SingleCurveHelper for FraInstrument {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.day_counter
            .year_fraction(reference_date, self.fixing_end, None, None)
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
        self.residual(c).val()
    }
    fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(c)
    }
}
impl SingleCurveHelper for BasisSwapInstrument {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.day_counter
            .year_fraction(reference_date, self.end, None, None)
    }
    fn quote_value(&self) -> f64 {
        self.spread
    }
    fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
        self.residual(c).val()
    }
    fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(c)
    }
}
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
    let residual = f(root);
    // Reprice in quote units; a jump across zero is not a calibrated node.
    // Scale by the local slope in log DF as well: a quote can itself be zero.
    let h = 1e-5;
    let yl = f(df((root_log - h).max(min)));
    let yr = f(df((root_log + h).min(max)));
    let scale = [yl, yr, quote, residual]
        .into_iter()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0., f64::max);
    if !residual.is_finite() || scale == 0. || (yl == residual && yr == residual) {
        return Err(failure());
    }
    let normalized = residual / scale;
    let slope = [yl, yr]
        .into_iter()
        .filter(|x| x.is_finite())
        .map(|x| (x / scale - normalized).abs() / h)
        .fold(0., f64::max);
    let tol = 32. * f64::EPSILON * (1. + root_log.abs()) * (quote.abs() / scale).max(slope);
    if normalized.abs() > tol {
        return Err(failure());
    }
    Ok(root)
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
    for k in 0..helpers.len() {
        let h = helpers[k];
        let mut f = |d: f64| {
            trial_curve.discounts[k] = d;
            h.residual_curve(&trial_curve)
        };
        trial_curve.discounts[k] = pillar_root(&mut f, h.quote_value())?;
    }
    Ok(trial_curve)
}
impl IrsSwapInstrument {
    pub fn residual_with_discount<T: Real>(
        &self,
        projection: &impl YieldTermStructure<T>,
        discount: &impl YieldTermStructure<T>,
    ) -> T {
        let mut fixed = T::zero();
        let mut floating = T::zero();
        let mut prev = self.start;
        let period = Period::from(self.frequency);
        while prev < self.end {
            let next = prev.add_period(period, false).min(self.end);
            let tau = self.day_counter.year_fraction(prev, next, None, None);
            let t = self
                .day_counter
                .year_fraction(projection.reference_date(), next, None, None);
            let p = discount.discount_factor(t);
            fixed += p * tau;
            let a = self
                .day_counter
                .year_fraction(projection.reference_date(), prev, None, None);
            floating +=
                (projection.discount_factor(a) / projection.discount_factor(t) - T::one()) * p;
            prev = next;
        }
        floating / fixed - self.fixed_rate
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
impl SingleCurveHelper for OisSwapInstrument {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.day_counter
            .year_fraction(reference_date, self.end, None, None)
    }
    fn quote_value(&self) -> f64 {
        self.fixed_rate
    }
    fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
        self.residual(c).val()
    }
    fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(c)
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

fn meeting_swap_residual(curve: &MeetingDateJumpOisCurve<f64>, maturity: f64, quote: f64) -> f64 {
    let annuity = meeting_swap_annuity(curve, maturity);
    quote * annuity - (1.0 - curve.discount_factor(maturity))
}

fn meeting_swap_residual_generic<T: Real>(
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
            || swap_maturities.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || swap_quotes.iter().any(|q| !q.is_finite())
            || meeting_times.windows(2).any(|w| w[1] <= w[0])
            || swap_maturities.windows(2).any(|w| w[1] <= w[0])
            || meeting_times
                .iter()
                .zip(swap_maturities)
                .any(|(m, t)| m > t)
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
                    meeting_swap_residual_generic(&ad_curve, swap_maturities[i], swap_quotes[i]).d
                        [0];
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
        let guard = TapeScope::guard();
        let vars: Vec<_> = self
            .curve
            .meeting_jumps
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let out = pricer(
            &self
                .curve
                .to_ad_curve(TapeVar::from_f64(self.curve.initial_rate), &vars),
        );
        let adj = TapeScope::gradient_from(out);
        let m: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
        let _ = guard.stop();
        let p = self.sensitivity.vjp(&m);
        (out.val, m, p)
    }
}
