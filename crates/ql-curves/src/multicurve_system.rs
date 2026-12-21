//! Simultaneous and cyclic N-curve dated global bootstrap (`QuantLib::MultiCurve` &
//! `QuantLib::GlobalBootstrap`) with analytical cross-curve implicit-function Jacobians
//! and exact `Dual2<2>` second-order quote Hessians.

use crate::bootstrap::{
    BootstrapError, CurveJets, CurveLayout, EquilibratedIft, HoldingHessian, IrsSwapInstrument,
    SingleCurveHelper, swap_periods,
};
use crate::curves::{DiscountCurve, YieldTermStructure};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope, TapeVar};
use ql_time::{Date, DayCounter, Frequency};
use std::ops::Range;
use std::sync::Arc;

/// Retained exact second-order evaluator for one instrument row over `[DiscountCurve<Dual2<2>>]`
/// and live market quote `Dual2<2>`.
pub type MultiCurveJet2Evaluator =
    Arc<dyn Fn(&[DiscountCurve<Dual2<2>>], Dual2<2>) -> Dual2<2> + Send + Sync>;

/// Object-safe calibration helper coupled to an arbitrary subset or full slice of
/// `[DiscountCurve<_>]` in a simultaneous or cyclic [`MultiCurveSystem`].
pub trait MultiCurveHelper: Send + Sync {
    /// Index (`0..num_curves`) of the curve to which this instrument contributes a pillar.
    fn curve_index(&self) -> usize;

    /// Pillar maturity time (year fraction from `reference_date`) on `curve_index()`.
    fn pillar_time(&self, reference_date: Date) -> f64;

    /// Observed market quote $q_r$.
    fn quote_value(&self) -> f64;

    /// Primal calibration residual $F_r(D, q_r)$ evaluated on the full curve slice.
    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64;

    /// First-order AD residual over `[DiscountCurve<Dual<1>>]`.
    ///
    /// Defaults to positive-DF relative central differences when a custom helper
    /// implements only [`Self::residual_curves`].
    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        let mut primal = Vec::with_capacity(curves.len());
        for c in curves {
            let Ok(pc) = DiscountCurve::try_new(
                c.reference_date,
                c.times.clone(),
                c.discounts.iter().map(|x| x.val).collect(),
            ) else {
                return Dual {
                    val: f64::NAN,
                    d: [f64::NAN],
                };
            };
            primal.push(pc);
        }
        let value = self.residual_curves(&primal);
        let mut tangent = 0.0;
        for c_idx in 0..curves.len() {
            for i in 0..curves[c_idx].discounts.len() {
                let d0 = curves[c_idx].discounts[i].d[0];
                if d0 != 0.0 {
                    let x = curves[c_idx].discounts[i].val;
                    let lo = (x * (1.0 - 1e-6)).min(x.next_down()).max(f64::from_bits(1));
                    let hi = (x * (1.0 + 1e-6)).max(x.next_up()).min(f64::MAX);
                    primal[c_idx].discounts[i] = lo;
                    let minus = self.residual_curves(&primal);
                    primal[c_idx].discounts[i] = hi;
                    let plus = self.residual_curves(&primal);
                    primal[c_idx].discounts[i] = x;
                    tangent += d0 * ((plus - minus) / (hi - lo));
                }
            }
        }
        Dual {
            val: value,
            d: [tangent],
        }
    }

    /// Direct derivative $\partial F_r / \partial q_r$ used when [`Self::residual_curves_jet2`]
    /// is not provided (defaults to `-1.0` for standard `implied_quote - quote` residuals).
    fn quote_derivative(&self, _curves: &[DiscountCurve<f64>]) -> f64 {
        -1.0
    }

    /// Exact second-order `Dual2<2>` residual wrt curve nodes and live quote `quote`.
    fn residual_curves_jet2(
        &self,
        _curves: &[DiscountCurve<Dual2<2>>],
        _quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        None
    }

    /// Retained `'static` second-order evaluator for implicit-function quote Hessians.
    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        None
    }
}

impl<H: MultiCurveHelper + ?Sized> MultiCurveHelper for &H {
    fn curve_index(&self) -> usize {
        (**self).curve_index()
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        (**self).pillar_time(reference_date)
    }
    fn quote_value(&self) -> f64 {
        (**self).quote_value()
    }
    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        (**self).residual_curves(curves)
    }
    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        (**self).residual_curves_dual(curves)
    }
    fn quote_derivative(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        (**self).quote_derivative(curves)
    }
    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        (**self).residual_curves_jet2(curves, quote)
    }
    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        (**self).boxed_multicurve_jet2()
    }
}

impl<H: MultiCurveHelper + ?Sized> MultiCurveHelper for Arc<H> {
    fn curve_index(&self) -> usize {
        (**self).curve_index()
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        (**self).pillar_time(reference_date)
    }
    fn quote_value(&self) -> f64 {
        (**self).quote_value()
    }
    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        (**self).residual_curves(curves)
    }
    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        (**self).residual_curves_dual(curves)
    }
    fn quote_derivative(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        (**self).quote_derivative(curves)
    }
    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        (**self).residual_curves_jet2(curves, quote)
    }
    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        (**self).boxed_multicurve_jet2()
    }
}

impl<H: MultiCurveHelper + ?Sized> MultiCurveHelper for Box<H> {
    fn curve_index(&self) -> usize {
        (**self).curve_index()
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        (**self).pillar_time(reference_date)
    }
    fn quote_value(&self) -> f64 {
        (**self).quote_value()
    }
    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        (**self).residual_curves(curves)
    }
    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        (**self).residual_curves_dual(curves)
    }
    fn quote_derivative(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        (**self).quote_derivative(curves)
    }
    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        (**self).residual_curves_jet2(curves, quote)
    }
    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        (**self).boxed_multicurve_jet2()
    }
}

// ============================================================================
// Ergonomic Adapters
// ============================================================================

#[derive(Clone)]
enum SingleHelperSource<'a> {
    Borrowed(&'a dyn SingleCurveHelper),
    Shared(Arc<dyn SingleCurveHelper>),
}

impl SingleHelperSource<'_> {
    #[inline]
    fn as_helper(&self) -> &dyn SingleCurveHelper {
        match self {
            Self::Borrowed(h) => *h,
            Self::Shared(h) => h.as_ref(),
        }
    }
}

/// Binds any `Arc<dyn SingleCurveHelper>` or `&dyn SingleCurveHelper` to `curve_idx`
/// inside a [`MultiCurveSystem`].
#[derive(Clone)]
pub struct SingleCurveMultiAdapter<'a> {
    pub curve_idx: usize,
    helper: SingleHelperSource<'a>,
}

impl std::fmt::Debug for SingleCurveMultiAdapter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleCurveMultiAdapter")
            .field("curve_idx", &self.curve_idx)
            .field("quote", &self.helper.as_helper().quote_value())
            .finish()
    }
}

impl SingleCurveMultiAdapter<'static> {
    pub fn new(curve_idx: usize, helper: Arc<dyn SingleCurveHelper>) -> Self {
        Self {
            curve_idx,
            helper: SingleHelperSource::Shared(helper),
        }
    }

    pub fn from_owned<H: SingleCurveHelper + 'static>(curve_idx: usize, helper: H) -> Self {
        Self::new(curve_idx, Arc::new(helper))
    }
}

impl<'a> SingleCurveMultiAdapter<'a> {
    pub fn from_ref(curve_idx: usize, helper: &'a dyn SingleCurveHelper) -> Self {
        Self {
            curve_idx,
            helper: SingleHelperSource::Borrowed(helper),
        }
    }
}

impl MultiCurveHelper for SingleCurveMultiAdapter<'_> {
    fn curve_index(&self) -> usize {
        self.curve_idx
    }

    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.helper.as_helper().pillar_time(reference_date)
    }

    fn quote_value(&self) -> f64 {
        self.helper.as_helper().quote_value()
    }

    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        let Some(c) = curves.get(self.curve_idx) else {
            return f64::NAN;
        };
        self.helper.as_helper().residual_curve(c)
    }

    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        let Some(c) = curves.get(self.curve_idx) else {
            return Dual {
                val: f64::NAN,
                d: [f64::NAN],
            };
        };
        self.helper.as_helper().residual_curve_dual(c)
    }

    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        let c = curves.get(self.curve_idx)?;
        let h = self.helper.as_helper();
        h.residual_curve_jet2(c, quote)
            .or_else(|| h.boxed_jet2_evaluator().map(|f| f(c, quote)))
    }

    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        let idx = self.curve_idx;
        let single_eval = self.helper.as_helper().boxed_jet2_evaluator()?;
        Some(Arc::new(move |curves, quote| {
            let Some(c) = curves.get(idx) else {
                return Dual2::from_value(f64::NAN);
            };
            single_eval(c, quote)
        }))
    }
}

/// Request the discounted accrual annuity only for the leg carrying a par spread.
fn floating_leg_pv<T: Real>(
    periods: impl Iterator<Item = (Date, Date)>,
    projection: &DiscountCurve<T>,
    discount: &DiscountCurve<T>,
    curve_dc: &DayCounter,
    leg_dc: &DayCounter,
    mut annuity: Option<&mut T>,
) -> T {
    let mut pv = T::zero();
    let rescale = leg_dc != curve_dc;
    for (prev, next) in periods {
        let t1 = curve_dc.year_fraction(projection.reference_date(), prev, None, None);
        let t2 = curve_dc.year_fraction(projection.reference_date(), next, None, None);
        let t_pay = curve_dc.year_fraction(discount.reference_date(), next, None, None);
        let p = discount.discount_factor(t_pay);
        let mut amount = projection.discount_factor(t1) / projection.discount_factor(t2) - T::one();
        let tau = leg_dc.year_fraction(prev, next, None, None);
        if rescale {
            let tau_curve = curve_dc.year_fraction(prev, next, None, None).max(1e-14);
            amount = amount * (tau / tau_curve);
        }
        pv += amount * p;
        if let Some(a) = annuity.as_deref_mut() {
            *a += p * tau;
        }
    }
    pv
}

/// Fixed-vs-floating interest-rate swap helper projecting floating coupons on `proj_idx`
/// and discounting both legs on `disc_idx`.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscountedIrsMultiHelper {
    pub proj_idx: usize,
    pub disc_idx: usize,
    pub pillar_curve_idx: usize,
    pub swap: IrsSwapInstrument,
    pub float_frequency: Option<Frequency>,
    pub float_day_counter: Option<DayCounter>,
    pub curve_day_counter: Option<DayCounter>,
}

impl DiscountedIrsMultiHelper {
    pub fn new(proj_idx: usize, disc_idx: usize, swap: IrsSwapInstrument) -> Self {
        Self {
            proj_idx,
            disc_idx,
            pillar_curve_idx: proj_idx,
            swap,
            float_frequency: None,
            float_day_counter: None,
            curve_day_counter: None,
        }
    }

    /// Override which curve owns the pillar contributed by this swap (useful when
    /// calibrating a discount curve from IBOR swaps in a cyclic multi-curve setup).
    pub fn with_pillar_curve(mut self, pillar_curve_idx: usize) -> Self {
        self.pillar_curve_idx = pillar_curve_idx;
        self
    }

    /// Specify a distinct floating-leg payment frequency and accrual day counter
    /// (e.g., Annual 30/360 fixed leg vs Semiannual Act/360 IBOR6M floating leg).
    pub fn with_float_leg(mut self, frequency: Frequency, day_counter: DayCounter) -> Self {
        self.float_frequency = Some(frequency);
        self.float_day_counter = Some(day_counter);
        self
    }

    /// Specify the day counter used to convert dates into curve time coordinates
    /// when different from `swap.day_counter`.
    pub fn with_curve_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.curve_day_counter = Some(day_counter);
        self
    }

    pub fn par_rate<T: Real>(&self, proj: &DiscountCurve<T>, disc: &DiscountCurve<T>) -> T {
        if self.float_frequency.is_none()
            && self.float_day_counter.is_none()
            && self.curve_day_counter.is_none()
        {
            return self.swap.par_rate_with_discount(proj, disc);
        }
        let curve_dc = self
            .curve_day_counter
            .as_ref()
            .unwrap_or(&self.swap.day_counter);
        let float_freq = self.float_frequency.unwrap_or(self.swap.frequency);
        let float_dc = self.float_day_counter.as_ref().unwrap_or(curve_dc);

        let mut fixed_ann = T::zero();
        for (prev, next) in swap_periods(self.swap.start, self.swap.end, self.swap.frequency) {
            let tau = self.swap.day_counter.year_fraction(prev, next, None, None);
            let t_pay = curve_dc.year_fraction(disc.reference_date(), next, None, None);
            fixed_ann += disc.discount_factor(t_pay) * tau;
        }
        let floating_pv = floating_leg_pv(
            swap_periods(self.swap.start, self.swap.end, float_freq),
            proj,
            disc,
            curve_dc,
            float_dc,
            None,
        );
        floating_pv / fixed_ann
    }

    fn eval_generic<T: Real>(&self, curves: &[DiscountCurve<T>], quote: T) -> T {
        let (Some(proj), Some(disc)) = (curves.get(self.proj_idx), curves.get(self.disc_idx))
        else {
            return T::from_f64(f64::NAN);
        };
        self.par_rate(proj, disc) - quote
    }
}

impl MultiCurveHelper for DiscountedIrsMultiHelper {
    fn curve_index(&self) -> usize {
        self.pillar_curve_idx
    }

    fn pillar_time(&self, reference_date: Date) -> f64 {
        let dc = self
            .curve_day_counter
            .as_ref()
            .unwrap_or(&self.swap.day_counter);
        dc.year_fraction(reference_date, self.swap.end, None, None)
    }

    fn quote_value(&self) -> f64 {
        self.swap.fixed_rate
    }

    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        self.eval_generic(curves, self.swap.fixed_rate)
    }

    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        self.eval_generic(curves, Dual::from_value(self.swap.fixed_rate))
    }

    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        Some(self.eval_generic(curves, quote))
    }

    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curves, quote| {
            this.eval_generic(curves, quote)
        }))
    }
}

/// Floating-vs-floating tenor basis swap helper projecting leg 1 on `curve_a`,
/// leg 2 + par spread on `curve_b`, and discounting cashflows on `disc_idx`.
#[derive(Debug, Clone, PartialEq)]
pub struct TenorBasisMultiHelper {
    pub pillar_curve_idx: usize,
    pub curve_a: usize,
    pub curve_b: usize,
    pub disc_idx: usize,
    pub start: Date,
    pub end: Date,
    pub freq_a: Frequency,
    pub freq_b: Frequency,
    pub spread: f64,
    pub day_counter_a: DayCounter,
    pub day_counter_b: DayCounter,
    pub curve_day_counter: DayCounter,
}

impl TenorBasisMultiHelper {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pillar_curve_idx: usize,
        curve_a: usize,
        curve_b: usize,
        disc_idx: usize,
        start: Date,
        end: Date,
        freq_a: Frequency,
        freq_b: Frequency,
        spread: f64,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            pillar_curve_idx,
            curve_a,
            curve_b,
            disc_idx,
            start,
            end,
            freq_a,
            freq_b,
            spread,
            day_counter_a: day_counter.clone(),
            day_counter_b: day_counter.clone(),
            curve_day_counter: day_counter,
        }
    }

    pub fn with_leg_day_counters(mut self, dc_a: DayCounter, dc_b: DayCounter) -> Self {
        self.day_counter_a = dc_a;
        self.day_counter_b = dc_b;
        self
    }

    pub fn with_curve_day_counter(mut self, curve_dc: DayCounter) -> Self {
        self.curve_day_counter = curve_dc;
        self
    }

    /// Fair spread on leg 2 (`curve_b`) equating `PV(leg_a) == PV(leg_b + spread)`.
    pub fn par_spread<T: Real>(
        &self,
        ca: &DiscountCurve<T>,
        cb: &DiscountCurve<T>,
        disc: &DiscountCurve<T>,
    ) -> T {
        let pv_a = floating_leg_pv(
            swap_periods(self.start, self.end, self.freq_a),
            ca,
            disc,
            &self.curve_day_counter,
            &self.day_counter_a,
            None,
        );
        let mut ann_b = T::zero();
        let pv_b0 = floating_leg_pv(
            swap_periods(self.start, self.end, self.freq_b),
            cb,
            disc,
            &self.curve_day_counter,
            &self.day_counter_b,
            Some(&mut ann_b),
        );
        (pv_a - pv_b0) / ann_b
    }

    fn eval_generic<T: Real>(&self, curves: &[DiscountCurve<T>], quote: T) -> T {
        let (Some(ca), Some(cb), Some(disc)) = (
            curves.get(self.curve_a),
            curves.get(self.curve_b),
            curves.get(self.disc_idx),
        ) else {
            return T::from_f64(f64::NAN);
        };
        self.par_spread(ca, cb, disc) - quote
    }
}

impl MultiCurveHelper for TenorBasisMultiHelper {
    fn curve_index(&self) -> usize {
        self.pillar_curve_idx
    }

    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.curve_day_counter
            .year_fraction(reference_date, self.end, None, None)
    }

    fn quote_value(&self) -> f64 {
        self.spread
    }

    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        self.eval_generic(curves, self.spread)
    }

    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        self.eval_generic(curves, Dual::from_value(self.spread))
    }

    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        Some(self.eval_generic(curves, quote))
    }

    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curves, quote| {
            this.eval_generic(curves, quote)
        }))
    }
}

/// Polymorphic residual evaluator over `&[DiscountCurve<T>]` and live quote `T`
/// for [`FnMultiCurveHelper::from_generic`].
pub trait GenericMultiCurveResidual: Send + Sync + 'static {
    fn eval<T: Real>(&self, curves: &[DiscountCurve<T>], quote: T) -> T;
}

type MultiCurvePrimalEvaluator = Arc<dyn Fn(&[DiscountCurve<f64>], f64) -> f64 + Send + Sync>;
type MultiCurveDualEvaluator =
    Arc<dyn Fn(&[DiscountCurve<Dual<1>>], Dual<1>) -> Dual<1> + Send + Sync>;

/// Closure-based generic multi-curve helper enabling downstream FX forward,
/// cross-currency basis, and spreaded-curve helpers to plug directly into
/// simultaneous/cyclic [`MultiCurveSystem`] calibration with full `Dual<1>` and `Dual2<2>` AD.
#[derive(Clone)]
pub struct FnMultiCurveHelper {
    pub curve_idx: usize,
    pub pillar_time: f64,
    pub quote: f64,
    eval_f64: MultiCurvePrimalEvaluator,
    eval_dual: Option<MultiCurveDualEvaluator>,
    eval_jet2: Option<MultiCurveJet2Evaluator>,
}

impl std::fmt::Debug for FnMultiCurveHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FnMultiCurveHelper")
            .field("curve_idx", &self.curve_idx)
            .field("pillar_time", &self.pillar_time)
            .field("quote", &self.quote)
            .field("has_dual", &self.eval_dual.is_some())
            .field("has_jet2", &self.eval_jet2.is_some())
            .finish()
    }
}

impl FnMultiCurveHelper {
    /// Construct from explicit `f64`, `Dual<1>`, and `Dual2<2>` residual closures.
    pub fn new<F0, F1, F2>(
        curve_idx: usize,
        pillar_time: f64,
        quote: f64,
        eval_f64: F0,
        eval_dual: F1,
        eval_jet2: F2,
    ) -> Self
    where
        F0: Fn(&[DiscountCurve<f64>], f64) -> f64 + Send + Sync + 'static,
        F1: Fn(&[DiscountCurve<Dual<1>>], Dual<1>) -> Dual<1> + Send + Sync + 'static,
        F2: Fn(&[DiscountCurve<Dual2<2>>], Dual2<2>) -> Dual2<2> + Send + Sync + 'static,
    {
        Self {
            curve_idx,
            pillar_time,
            quote,
            eval_f64: Arc::new(eval_f64),
            eval_dual: Some(Arc::new(eval_dual)),
            eval_jet2: Some(Arc::new(eval_jet2)),
        }
    }

    /// Construct from a single [`GenericMultiCurveResidual`] implementation, automatically
    /// instantiating `f64`, `Dual<1>`, and `Dual2<2>` evaluators.
    pub fn from_generic<R: GenericMultiCurveResidual>(
        curve_idx: usize,
        pillar_time: f64,
        quote: f64,
        op: R,
    ) -> Self {
        let shared = Arc::new(op);
        let s0 = Arc::clone(&shared);
        let s1 = Arc::clone(&shared);
        let s2 = shared;
        Self {
            curve_idx,
            pillar_time,
            quote,
            eval_f64: Arc::new(move |cs, q| s0.eval(cs, q)),
            eval_dual: Some(Arc::new(move |cs, q| s1.eval(cs, q))),
            eval_jet2: Some(Arc::new(move |cs, q| s2.eval(cs, q))),
        }
    }

    /// Construct from `f64` and `Dual<1>` closures (first-order AD without second-order jets).
    pub fn from_dual<F0, F1>(
        curve_idx: usize,
        pillar_time: f64,
        quote: f64,
        eval_f64: F0,
        eval_dual: F1,
    ) -> Self
    where
        F0: Fn(&[DiscountCurve<f64>], f64) -> f64 + Send + Sync + 'static,
        F1: Fn(&[DiscountCurve<Dual<1>>], Dual<1>) -> Dual<1> + Send + Sync + 'static,
    {
        Self {
            curve_idx,
            pillar_time,
            quote,
            eval_f64: Arc::new(eval_f64),
            eval_dual: Some(Arc::new(eval_dual)),
            eval_jet2: None,
        }
    }

    /// Construct from a single `f64` closure (using positive-DF central differences for `Dual<1>`).
    pub fn from_f64<F0>(curve_idx: usize, pillar_time: f64, quote: f64, eval_f64: F0) -> Self
    where
        F0: Fn(&[DiscountCurve<f64>], f64) -> f64 + Send + Sync + 'static,
    {
        Self {
            curve_idx,
            pillar_time,
            quote,
            eval_f64: Arc::new(eval_f64),
            eval_dual: None,
            eval_jet2: None,
        }
    }
}

impl MultiCurveHelper for FnMultiCurveHelper {
    fn curve_index(&self) -> usize {
        self.curve_idx
    }

    fn pillar_time(&self, _reference_date: Date) -> f64 {
        self.pillar_time
    }

    fn quote_value(&self) -> f64 {
        self.quote
    }

    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        (self.eval_f64)(curves, self.quote)
    }

    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        if let Some(f) = &self.eval_dual {
            f(curves, Dual::from_value(self.quote))
        } else {
            let mut primal = Vec::with_capacity(curves.len());
            for c in curves {
                let Ok(pc) = DiscountCurve::try_new(
                    c.reference_date,
                    c.times.clone(),
                    c.discounts.iter().map(|x| x.val).collect(),
                ) else {
                    return Dual {
                        val: f64::NAN,
                        d: [f64::NAN],
                    };
                };
                primal.push(pc);
            }
            let value = self.residual_curves(&primal);
            let mut tangent = 0.0;
            for c_idx in 0..curves.len() {
                for i in 0..curves[c_idx].discounts.len() {
                    let d0 = curves[c_idx].discounts[i].d[0];
                    if d0 != 0.0 {
                        let x = curves[c_idx].discounts[i].val;
                        let lo = (x * (1.0 - 1e-6)).min(x.next_down()).max(f64::from_bits(1));
                        let hi = (x * (1.0 + 1e-6)).max(x.next_up()).min(f64::MAX);
                        primal[c_idx].discounts[i] = lo;
                        let minus = self.residual_curves(&primal);
                        primal[c_idx].discounts[i] = hi;
                        let plus = self.residual_curves(&primal);
                        primal[c_idx].discounts[i] = x;
                        tangent += d0 * ((plus - minus) / (hi - lo));
                    }
                }
            }
            Dual {
                val: value,
                d: [tangent],
            }
        }
    }

    fn quote_derivative(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        let h = 1e-7 * self.quote.abs().max(1.0);
        let plus = (self.eval_f64)(curves, self.quote + h);
        let minus = (self.eval_f64)(curves, self.quote - h);
        (plus - minus) / (2.0 * h)
    }

    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        self.eval_jet2.as_ref().map(|f| f(curves, quote))
    }

    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        self.eval_jet2.clone()
    }
}

/// Build an [`FnMultiCurveHelper`] with `f64`, `Dual<1>`, and `Dual2<2>` evaluators
/// from a single generic residual body over `(|curves, q| ...)`.
#[macro_export]
macro_rules! fn_multicurve_helper {
    ($curve_idx:expr, $pillar_time:expr, $quote:expr, |$curves:ident, $q:ident| $body:expr) => {{
        let c_idx = $curve_idx;
        let p_time = $pillar_time;
        let q_val = $quote;
        $crate::FnMultiCurveHelper::new(
            c_idx,
            p_time,
            q_val,
            move |$curves: &[$crate::DiscountCurve<f64>], $q: f64| -> f64 { $body },
            move |$curves: &[$crate::DiscountCurve<ql_ad::Dual<1>>],
                  $q: ql_ad::Dual<1>|
                  -> ql_ad::Dual<1> { $body },
            move |$curves: &[$crate::DiscountCurve<ql_ad::Dual2<2>>],
                  $q: ql_ad::Dual2<2>|
                  -> ql_ad::Dual2<2> { $body },
        )
    }};
    ($curve_idx:expr, $pillar_time:expr, $quote:expr, <$t:ident> |$curves:ident, $q:ident| $body:expr) => {{
        let c_idx = $curve_idx;
        let p_time = $pillar_time;
        let q_val = $quote;
        $crate::FnMultiCurveHelper::new(
            c_idx,
            p_time,
            q_val,
            move |$curves: &[$crate::DiscountCurve<f64>], $q: f64| -> f64 {
                type $t = f64;
                $body
            },
            move |$curves: &[$crate::DiscountCurve<ql_ad::Dual<1>>],
                  $q: ql_ad::Dual<1>|
                  -> ql_ad::Dual<1> {
                type $t = ql_ad::Dual<1>;
                $body
            },
            move |$curves: &[$crate::DiscountCurve<ql_ad::Dual2<2>>],
                  $q: ql_ad::Dual2<2>|
                  -> ql_ad::Dual2<2> {
                type $t = ql_ad::Dual2<2>;
                $body
            },
        )
    }};
}

// ============================================================================
// GlobalBootstrap & MultiCurveSystem
// ============================================================================

/// Configuration for [`GlobalBootstrap`] and [`MultiCurveSystem::from_helpers_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalBootstrapOptions {
    /// Target residual / optimality tolerance (default `1e-12`).
    pub accuracy: f64,
    /// Maximum damped Newton / Gauss-Newton iterations (default `200`).
    pub max_iterations: usize,
    /// Armijo backtracking sufficient-decrease constant `c1` in `(0, 0.5)` (default `1e-4`).
    pub armijo_c1: f64,
    /// Optional positive residual weights `w_r` of length `helpers.len()`.
    pub instrument_weights: Vec<f64>,
    /// Optional extra pillar times per curve (`len == num_curves`) beyond helper pillars.
    pub additional_pillar_times: Vec<Vec<f64>>,
    /// Adjacent discrete-forward difference penalty weight `lambda >= 0` used when pillars
    /// exceed quotes (`N > M`) or for regularized global fits (default `0.0`).
    pub forward_smoothness_weight: f64,
    /// Optional custom initial log-discount vector `x_0 = ln D_0` of length `N`.
    pub initial_log_discounts: Option<Vec<f64>>,
    /// Allow non-square Gauss-Newton / Levenberg-Marquardt solve when `M != N` or
    /// `forward_smoothness_weight > 0`.
    pub allow_least_squares: bool,
}

impl Default for GlobalBootstrapOptions {
    fn default() -> Self {
        Self {
            accuracy: 1e-12,
            max_iterations: 200,
            armijo_c1: 1e-4,
            instrument_weights: Vec::new(),
            additional_pillar_times: Vec::new(),
            forward_smoothness_weight: 0.0,
            initial_log_discounts: None,
            allow_least_squares: false,
        }
    }
}

/// Simultaneous / cyclic multi-curve global bootstrap driver (`QuantLib::GlobalBootstrap` /
/// `QuantLib::MultiCurveBootstrap`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GlobalBootstrap {
    pub options: GlobalBootstrapOptions,
}

impl GlobalBootstrap {
    pub fn new(options: GlobalBootstrapOptions) -> Self {
        Self { options }
    }

    pub fn with_accuracy(accuracy: f64) -> Self {
        Self {
            options: GlobalBootstrapOptions {
                accuracy,
                ..GlobalBootstrapOptions::default()
            },
        }
    }

    pub fn bootstrap<H: MultiCurveHelper>(
        &self,
        reference_date: Date,
        num_curves: usize,
        helpers: &[H],
    ) -> Result<MultiCurveSystem, BootstrapError> {
        MultiCurveSystem::from_helpers_with_options(
            reference_date,
            num_curves,
            helpers,
            &self.options,
        )
    }

    pub fn bootstrap_with_reference_dates<H: MultiCurveHelper>(
        &self,
        reference_dates: &[Date],
        helpers: &[H],
    ) -> Result<MultiCurveSystem, BootstrapError> {
        MultiCurveSystem::from_helpers_with_reference_dates(reference_dates, helpers, &self.options)
    }
}

#[derive(Clone)]
struct RetainedMultiRowJet2(MultiCurveJet2Evaluator);

impl std::fmt::Debug for RetainedMultiRowJet2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RetainedMultiRowJet2(..)")
    }
}

impl std::panic::RefUnwindSafe for RetainedMultiRowJet2 {}
impl std::panic::UnwindSafe for RetainedMultiRowJet2 {}

#[derive(Debug, Clone, PartialEq)]
struct MultiCurveSnapshot {
    parameters: Vec<f64>,
    quotes: Vec<f64>,
    curve_pillar_offsets: Vec<usize>,
    curve_refs: Vec<Date>,
    curve_times: Vec<Vec<f64>>,
    curve_discounts: Vec<Vec<f64>>,
    is_exact_square: bool,
    j_theta: DMatrix<f64>,
    j_q: DMatrix<f64>,
}

/// Calibrated N-curve simultaneous/cyclic discount-curve system with analytical
/// first-order cross-curve Jacobians and exact `Dual2<2>` second-order quote Hessians.
#[derive(Debug, Clone)]
pub struct MultiCurveSystem {
    pub parameters: Vec<f64>,
    pub quotes: Vec<f64>,
    pub curves: Vec<DiscountCurve<f64>>,
    pub curve_pillar_offsets: Vec<usize>,
    pub sensitivity: IftSystemSensitivity,
    pub max_abs_residual: f64,
    pub iterations: usize,
    pub is_exact_square: bool,
    row_jets: Vec<Option<RetainedMultiRowJet2>>,
    snapshot: Option<MultiCurveSnapshot>,
}

fn build_smoothness_penalty(
    curve_times: &[Vec<f64>],
    offsets: &[usize],
    weight: f64,
) -> DMatrix<f64> {
    if weight <= 0.0 {
        return DMatrix::zeros(0, *offsets.last().unwrap_or(&0));
    }
    let n_total = *offsets.last().unwrap_or(&0);
    let n_rows: usize = curve_times
        .iter()
        .map(|ts| ts.len().saturating_sub(1))
        .sum();
    let mut r_pen = DMatrix::zeros(n_rows, n_total);
    let w_sqrt = weight.sqrt();
    let mut row = 0;
    for (c, ts) in curve_times.iter().enumerate() {
        let base = offsets[c];
        for k in 1..ts.len() {
            // f_{c,k} - f_{c,k-1} where f_{c,0} = -x_0 / t_0 and f_{c,j} = -(x_j - x_{j-1}) / dt_j
            let dt_curr = ts[k] - ts[k - 1];
            let dt_prev = if k == 1 { ts[0] } else { ts[k - 1] - ts[k - 2] };
            r_pen[(row, base + k)] += -w_sqrt / dt_curr;
            r_pen[(row, base + k - 1)] += w_sqrt * (1.0 / dt_curr + 1.0 / dt_prev);
            if k >= 2 {
                r_pen[(row, base + k - 2)] += -w_sqrt / dt_prev;
            }
            row += 1;
        }
    }
    r_pen
}

fn solve_linear_or_damped(
    j_tilde: &DMatrix<f64>,
    neg_r_tilde: &DVector<f64>,
    square_mode: bool,
) -> Option<DVector<f64>> {
    let m = j_tilde.nrows();
    let n = j_tilde.ncols();
    if square_mode && m == n {
        let lu = j_tilde.clone().lu();
        if let Some(dx) = lu.solve(neg_r_tilde)
            && dx.iter().all(|v| v.is_finite())
        {
            return Some(dx);
        }
    }
    let svd = j_tilde.clone().svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    if s_max > 0.0
        && s_max.is_finite()
        && let Ok(dx) = svd.solve(neg_r_tilde, 1e-12 * s_max)
        && dx.iter().all(|v| v.is_finite())
    {
        return Some(dx);
    }
    solve_lm_step(j_tilde, neg_r_tilde, 1e-6)
}

fn solve_lm_step(
    j_tilde: &DMatrix<f64>,
    neg_r_tilde: &DVector<f64>,
    mu: f64,
) -> Option<DVector<f64>> {
    let n = j_tilde.ncols();
    let mut jtj = j_tilde.transpose() * j_tilde;
    let rhs = j_tilde.transpose() * neg_r_tilde;
    for k in 0..n {
        let diag = jtj[(k, k)].max(1e-8);
        jtj[(k, k)] += mu * diag;
    }
    jtj.lu()
        .solve(&rhs)
        .filter(|dx| dx.iter().all(|v| v.is_finite()))
}

struct SeededMultiJet2Curves<'a> {
    rows: &'a [Option<RetainedMultiRowJet2>],
    curves: Vec<DiscountCurve<Dual2<2>>>,
    offsets: &'a [usize],
}

impl<'a> SeededMultiJet2Curves<'a> {
    fn try_new(sys: &'a MultiCurveSystem) -> Result<Self, BootstrapError> {
        let curves = sys.split_nodes(&sys.parameters, |nodes| {
            nodes.iter().copied().map(Dual2::from_value).collect()
        })?;
        Ok(Self {
            curves,
            offsets: &sys.curve_pillar_offsets,
            rows: &sys.row_jets,
        })
    }
}

impl CurveJets for SeededMultiJet2Curves<'_> {
    fn seed(&mut self, x_u: &[f64], x_v: &[f64]) {
        for (curve, &base) in self.curves.iter_mut().zip(self.offsets) {
            for (k, node) in curve.discounts.iter_mut().enumerate() {
                node.d1 = [x_u[base + k], x_v[base + k]];
            }
        }
    }

    fn residual(&self, row: usize, quote: Dual2<2>) -> Result<Dual2<2>, BootstrapError> {
        let Some(RetainedMultiRowJet2(eval)) = self.rows[row].as_ref() else {
            return Err(BootstrapError::Solver(
                "incomplete exact second-order calibration evaluators".into(),
            ));
        };
        Ok(eval(&self.curves, quote))
    }
}

impl MultiCurveSystem {
    /// Bootstrap a simultaneous or cyclic N-curve system with default [`GlobalBootstrapOptions`].
    pub fn from_helpers<H: MultiCurveHelper>(
        reference_date: Date,
        num_curves: usize,
        helpers: &[H],
    ) -> Result<Self, BootstrapError> {
        Self::from_helpers_with_options(
            reference_date,
            num_curves,
            helpers,
            &GlobalBootstrapOptions::default(),
        )
    }

    /// Bootstrap a simultaneous or cyclic N-curve system with explicit [`GlobalBootstrapOptions`].
    pub fn from_helpers_with_options<H: MultiCurveHelper>(
        reference_date: Date,
        num_curves: usize,
        helpers: &[H],
        options: &GlobalBootstrapOptions,
    ) -> Result<Self, BootstrapError> {
        // Each curve needs a pillar. Check coverage before allocating a
        // reference date for every requested curve.
        if num_curves == 0
            || (num_curves > helpers.len() && options.additional_pillar_times.len() != num_curves)
        {
            return Err(BootstrapError::InvalidInput);
        }
        let ref_dates = vec![reference_date; num_curves];
        Self::from_helpers_with_reference_dates(&ref_dates, helpers, options)
    }

    /// Bootstrap a simultaneous or cyclic N-curve system allowing distinct per-curve reference dates.
    pub fn from_helpers_with_reference_dates<H: MultiCurveHelper>(
        reference_dates: &[Date],
        helpers: &[H],
        options: &GlobalBootstrapOptions,
    ) -> Result<Self, BootstrapError> {
        let num_curves = reference_dates.len();
        let m = helpers.len();
        if num_curves == 0
            || m == 0
            || !options.accuracy.is_finite()
            || options.accuracy <= 0.0
            || options.max_iterations == 0
            || !(0.0 < options.armijo_c1 && options.armijo_c1 < 0.5)
            || !options.forward_smoothness_weight.is_finite()
            || options.forward_smoothness_weight < 0.0
        {
            return Err(BootstrapError::InvalidInput);
        }

        let weights: Vec<f64> = if options.instrument_weights.is_empty() {
            vec![1.0; m]
        } else {
            if options.instrument_weights.len() != m
                || options
                    .instrument_weights
                    .iter()
                    .any(|&w| !w.is_finite() || w <= 0.0)
            {
                return Err(BootstrapError::InvalidInput);
            }
            options.instrument_weights.clone()
        };

        if !options.additional_pillar_times.is_empty()
            && options.additional_pillar_times.len() != num_curves
        {
            return Err(BootstrapError::InvalidInput);
        }

        let has_extra_pillars = options
            .additional_pillar_times
            .iter()
            .any(|v| !v.is_empty());
        let is_exact_square = !options.allow_least_squares
            && options.forward_smoothness_weight == 0.0
            && !has_extra_pillars;

        let mut curve_times = vec![Vec::<f64>::new(); num_curves];
        let mut quotes = Vec::with_capacity(m);
        for h in helpers {
            let c_idx = h.curve_index();
            if c_idx >= num_curves {
                return Err(BootstrapError::InvalidInput);
            }
            let t = h.pillar_time(reference_dates[c_idx]);
            let q = h.quote_value();
            if !t.is_finite() || t <= 0.0 || !q.is_finite() {
                return Err(BootstrapError::InvalidInput);
            }
            curve_times[c_idx].push(t);
            quotes.push(q);
        }

        if has_extra_pillars {
            for (c_idx, extra) in options.additional_pillar_times.iter().enumerate() {
                if extra.iter().any(|&t| !t.is_finite() || t <= 0.0) {
                    return Err(BootstrapError::InvalidInput);
                }
                curve_times[c_idx].extend(extra.iter().copied());
            }
        }

        let mut offsets = Vec::with_capacity(num_curves + 1);
        offsets.push(0usize);
        for ts in &mut curve_times {
            if ts.is_empty() {
                return Err(BootstrapError::InvalidInput);
            }
            ts.sort_by(f64::total_cmp);
            if is_exact_square {
                if ts.windows(2).any(|w| w[1] - w[0] <= 1e-12) {
                    return Err(BootstrapError::InvalidInput);
                }
            } else {
                ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            }
            offsets.push(offsets.last().unwrap() + ts.len());
        }

        let n = *offsets.last().unwrap();
        if is_exact_square && m != n {
            return Err(BootstrapError::InvalidInput);
        }

        let r_pen =
            build_smoothness_penalty(&curve_times, &offsets, options.forward_smoothness_weight);
        let m_tot = m + r_pen.nrows();
        if m_tot < n {
            return Err(BootstrapError::InvalidInput);
        }

        // Locate (curve_idx, local_idx) for each global parameter index p in 0..n.
        let mut param_map = Vec::with_capacity(n);
        let mut param_times = Vec::with_capacity(n);
        for (c_idx, ts) in curve_times.iter().enumerate() {
            for (k, &t_k) in ts.iter().enumerate() {
                param_map.push((c_idx, k));
                param_times.push(t_k);
            }
        }

        let min_log_df = -700.0_f64;
        let max_log_df = 700.0_f64;

        let build_f64_curves = |x: &[f64]| -> Result<Vec<DiscountCurve<f64>>, BootstrapError> {
            let mut out = Vec::with_capacity(num_curves);
            for c_idx in 0..num_curves {
                let s = offsets[c_idx];
                let e = offsets[c_idx + 1];
                let mut dfs = Vec::with_capacity(e - s);
                for &xp in &x[s..e] {
                    if !xp.is_finite() || !(min_log_df..=max_log_df).contains(&xp) {
                        return Err(BootstrapError::Solver(
                            "log-discount step out of finite domain".into(),
                        ));
                    }
                    let df = xp.exp();
                    if !df.is_finite() || df <= 0.0 {
                        return Err(BootstrapError::Solver(
                            "non-positive discount factor".into(),
                        ));
                    }
                    dfs.push(df);
                }
                out.push(DiscountCurve::new(
                    reference_dates[c_idx],
                    curve_times[c_idx].clone(),
                    dfs,
                ));
            }
            Ok(out)
        };

        let eval_residual_vec = |x: &[f64]| -> Result<DVector<f64>, BootstrapError> {
            let curves = build_f64_curves(x)?;
            let mut r = DVector::zeros(m_tot);
            for (i, h) in helpers.iter().enumerate() {
                let val = h.residual_curves(&curves) * weights[i];
                if !val.is_finite() {
                    return Err(BootstrapError::Solver("non-finite helper residual".into()));
                }
                r[i] = val;
            }
            if r_pen.nrows() > 0 {
                let pen = &r_pen * DVector::from_column_slice(x);
                for i in 0..pen.len() {
                    r[m + i] = pen[i];
                }
            }
            Ok(r)
        };

        let helper_jets: Vec<Option<MultiCurveJet2Evaluator>> =
            helpers.iter().map(|h| h.boxed_multicurve_jet2()).collect();

        let eval_jacobian_x = |x: &[f64]| -> Result<DMatrix<f64>, BootstrapError> {
            let mut dual_curves = Vec::with_capacity(num_curves);
            let mut dual2_curves = Vec::with_capacity(num_curves);
            for c_idx in 0..num_curves {
                let s = offsets[c_idx];
                let e = offsets[c_idx + 1];
                let dfs1: Vec<Dual<1>> = x[s..e]
                    .iter()
                    .map(|&xp| Dual::from_value(xp.exp()))
                    .collect();
                let dfs2: Vec<Dual2<2>> = x[s..e]
                    .iter()
                    .map(|&xp| Dual2::from_value(xp.exp()))
                    .collect();
                dual_curves.push(DiscountCurve::new(
                    reference_dates[c_idx],
                    curve_times[c_idx].clone(),
                    dfs1,
                ));
                dual2_curves.push(DiscountCurve::new(
                    reference_dates[c_idx],
                    curve_times[c_idx].clone(),
                    dfs2,
                ));
            }
            let mut jx = DMatrix::zeros(m_tot, n);
            let mut col = 0;
            while col < n {
                let (c0, k0) = param_map[col];
                let df0 = dual2_curves[c0].discounts[k0].val;
                dual2_curves[c0].discounts[k0].d1[0] = df0;
                if col + 1 < n {
                    let (c1, k1) = param_map[col + 1];
                    let df1 = dual2_curves[c1].discounts[k1].val;
                    dual2_curves[c1].discounts[k1].d1[1] = df1;
                }
                for (i, h) in helpers.iter().enumerate() {
                    let q_const = Dual2::from_value(quotes[i]);
                    if let Some(res2) = h
                        .residual_curves_jet2(&dual2_curves, q_const)
                        .or_else(|| helper_jets[i].as_ref().map(|f| f(&dual2_curves, q_const)))
                    {
                        let dr0 = res2.d1[0] * weights[i];
                        if !dr0.is_finite() {
                            return Err(BootstrapError::Solver(
                                "non-finite analytical log-DF Jacobian".into(),
                            ));
                        }
                        jx[(i, col)] = dr0;
                        if col + 1 < n {
                            let dr1 = res2.d1[1] * weights[i];
                            if !dr1.is_finite() {
                                return Err(BootstrapError::Solver(
                                    "non-finite analytical log-DF Jacobian".into(),
                                ));
                            }
                            jx[(i, col + 1)] = dr1;
                        }
                    } else {
                        dual_curves[c0].discounts[k0].d[0] = df0;
                        let dr0 = h.residual_curves_dual(&dual_curves).d[0] * weights[i];
                        dual_curves[c0].discounts[k0].d[0] = 0.0;
                        if !dr0.is_finite() {
                            return Err(BootstrapError::Solver(
                                "non-finite analytical log-DF Jacobian".into(),
                            ));
                        }
                        jx[(i, col)] = dr0;
                        if col + 1 < n {
                            let (c1, k1) = param_map[col + 1];
                            let df1 = dual_curves[c1].discounts[k1].val;
                            dual_curves[c1].discounts[k1].d[0] = df1;
                            let dr1 = h.residual_curves_dual(&dual_curves).d[0] * weights[i];
                            dual_curves[c1].discounts[k1].d[0] = 0.0;
                            if !dr1.is_finite() {
                                return Err(BootstrapError::Solver(
                                    "non-finite analytical log-DF Jacobian".into(),
                                ));
                            }
                            jx[(i, col + 1)] = dr1;
                        }
                    }
                }
                dual2_curves[c0].discounts[k0].d1[0] = 0.0;
                if col + 1 < n {
                    let (c1, k1) = param_map[col + 1];
                    dual2_curves[c1].discounts[k1].d1[1] = 0.0;
                }
                col += 2;
            }
            for i in 0..r_pen.nrows() {
                for p in 0..n {
                    jx[(m + i, p)] = r_pen[(i, p)];
                }
            }
            Ok(jx)
        };

        let mut x = if let Some(init) = &options.initial_log_discounts {
            if init.len() != n
                || init
                    .iter()
                    .any(|&v| !v.is_finite() || !(min_log_df..=max_log_df).contains(&v))
            {
                return Err(BootstrapError::InvalidInput);
            }
            init.clone()
        } else {
            let mut seeds = [0.0_f64, -0.02, 0.02, -0.05].into_iter();
            let mut chosen = None;
            for rate_guess in &mut seeds {
                let cand: Vec<f64> = param_times.iter().map(|&t| -rate_guess * t).collect();
                if eval_residual_vec(&cand).is_ok() {
                    chosen = Some(cand);
                    break;
                }
            }
            chosen.ok_or_else(|| {
                BootstrapError::Solver("no finite initial guess for multi-curve bootstrap".into())
            })?
        };

        let polish_tol = (options.accuracy * 1e-2).clamp(1e-15, 1e-14);
        let mut iterations = 0usize;

        for iter in 0..options.max_iterations {
            iterations = iter + 1;
            let r = eval_residual_vec(&x)?;
            let jx = eval_jacobian_x(&x)?;

            let mut row_eq = vec![1.0_f64; m_tot];
            let mut max_scaled_res = 0.0_f64;
            if is_exact_square {
                for i in 0..m_tot {
                    let mut s_i = 0.0_f64;
                    for j in 0..n {
                        s_i = s_i.max(jx[(i, j)].abs());
                    }
                    row_eq[i] = s_i.max(1e-30);
                    max_scaled_res = max_scaled_res.max(r[i].abs() / s_i.max(1.0));
                }
            }

            let r_tilde = DVector::from_fn(m_tot, |i, _| r[i] / row_eq[i]);
            let j_tilde = DMatrix::from_fn(m_tot, n, |i, j| jx[(i, j)] / row_eq[i]);
            let grad = j_tilde.transpose() * &r_tilde;
            let phi0 = 0.5 * r_tilde.norm_squared();

            if !is_exact_square {
                let grad_inf = grad.amax();
                if grad_inf <= options.accuracy * r_tilde.norm().max(1.0) || phi0 <= 1e-30 {
                    break;
                }
            }

            let neg_r_tilde = -&r_tilde;
            let Some(mut dx) = solve_linear_or_damped(&j_tilde, &neg_r_tilde, is_exact_square)
            else {
                if is_exact_square && max_scaled_res <= polish_tol {
                    break;
                }
                return Err(BootstrapError::Solver(
                    "singular or non-finite multi-curve Newton step".into(),
                ));
            };

            let max_step = dx.amax();
            if is_exact_square
                && max_scaled_res <= polish_tol
                && max_step <= 1e-13 * (1.0 + DVector::from_column_slice(&x).amax())
            {
                break;
            }
            if max_step > 15.0 {
                dx *= 15.0 / max_step;
            }
            if max_step <= 1e-15 * (1.0 + DVector::from_column_slice(&x).amax()) {
                break;
            }

            let mut j_dx = &j_tilde * &dx;
            let mut slope0 = r_tilde.dot(&j_dx);
            if !slope0.is_finite() || slope0 >= 0.0 {
                dx = -&grad;
                let g_max = dx.amax();
                if g_max == 0.0 || !g_max.is_finite() {
                    break;
                }
                if g_max > 5.0 {
                    dx *= 5.0 / g_max;
                }
                j_dx = &j_tilde * &dx;
                slope0 = r_tilde.dot(&j_dx);
            }

            let mut accepted = false;
            let mut alpha = 1.0_f64;
            let mut x_trial = vec![0.0_f64; n];
            for _ in 0..36 {
                for p in 0..n {
                    x_trial[p] = x[p] + alpha * dx[p];
                }
                if let Ok(r_try) = eval_residual_vec(&x_trial) {
                    let phi_try = 0.5
                        * (0..m_tot)
                            .map(|i| {
                                let v = r_try[i] / row_eq[i];
                                v * v
                            })
                            .sum::<f64>();
                    if phi_try.is_finite()
                        && (phi_try <= phi0 + options.armijo_c1 * alpha * slope0
                            || phi_try <= 1e-30)
                    {
                        x.copy_from_slice(&x_trial);
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }

            if !accepted {
                // Damped Levenberg-Marquardt fallback across escalating trust-region weights.
                for mu in [1e-6, 1e-4, 1e-2, 1.0, 100.0] {
                    if let Some(mut lm_dx) = solve_lm_step(&j_tilde, &neg_r_tilde, mu) {
                        let lm_max = lm_dx.amax();
                        if lm_max > 5.0 {
                            lm_dx *= 5.0 / lm_max;
                        }
                        for p in 0..n {
                            x_trial[p] = x[p] + lm_dx[p];
                        }
                        if let Ok(r_try) = eval_residual_vec(&x_trial) {
                            let phi_try = 0.5
                                * (0..m_tot)
                                    .map(|i| {
                                        let v = r_try[i] / row_eq[i];
                                        v * v
                                    })
                                    .sum::<f64>();
                            if phi_try.is_finite() && phi_try < phi0 {
                                x.copy_from_slice(&x_trial);
                                accepted = true;
                                break;
                            }
                        }
                    }
                }
            }

            if !accepted {
                if is_exact_square && max_scaled_res <= options.accuracy {
                    break;
                }
                return Err(BootstrapError::Solver(
                    "multi-curve line search failed to reduce residual".into(),
                ));
            }
        }

        let curves = build_f64_curves(&x)?;
        let parameters: Vec<f64> = x.iter().map(|&xp| xp.exp()).collect();
        let final_r = eval_residual_vec(&x)?;
        let final_jx = eval_jacobian_x(&x)?;

        let mut max_abs_residual = 0.0_f64;
        for i in 0..m {
            let raw_r = final_r[i] / weights[i];
            max_abs_residual = max_abs_residual.max(raw_r.abs());
        }

        // Assemble exact node-space Jacobians (J_theta = dF/dD, J_q = dF/dq) and retained Dual2 jets.
        let mut raw_jt = DMatrix::zeros(m, n);
        let mut raw_jq = DMatrix::zeros(m, m);
        let mut row_jets = Vec::with_capacity(m);

        let mut curves_d1: Vec<DiscountCurve<Dual<1>>> = curves
            .iter()
            .map(|c| {
                DiscountCurve::new(
                    c.reference_date,
                    c.times.clone(),
                    c.discounts.iter().copied().map(Dual::from_value).collect(),
                )
            })
            .collect();
        let mut curves_d2: Vec<DiscountCurve<Dual2<2>>> = curves
            .iter()
            .map(|c| {
                DiscountCurve::new(
                    c.reference_date,
                    c.times.clone(),
                    c.discounts.iter().copied().map(Dual2::from_value).collect(),
                )
            })
            .collect();

        for (i, h) in helpers.iter().enumerate() {
            let boxed = h.boxed_multicurve_jet2();
            let q_seed = Dual2::variable(quotes[i], 0);
            let q_eval = h
                .residual_curves_jet2(&curves_d2, q_seed)
                .or_else(|| boxed.as_ref().map(|f| f(&curves_d2, q_seed)));

            if let Some(q_res) = q_eval {
                raw_jq[(i, i)] = q_res.d1[0];
                let q_const = Dual2::from_value(quotes[i]);
                let mut col = 0;
                while col < n {
                    let (c0, k0) = param_map[col];
                    curves_d2[c0].discounts[k0].d1[0] = 1.0;
                    if col + 1 < n {
                        let (c1, k1) = param_map[col + 1];
                        curves_d2[c1].discounts[k1].d1[1] = 1.0;
                    }
                    let res = h
                        .residual_curves_jet2(&curves_d2, q_const)
                        .or_else(|| boxed.as_ref().map(|f| f(&curves_d2, q_const)))
                        .unwrap_or_else(|| Dual2::from_value(f64::NAN));
                    raw_jt[(i, col)] = res.d1[0];
                    if col + 1 < n {
                        raw_jt[(i, col + 1)] = res.d1[1];
                    }
                    curves_d2[c0].discounts[k0].d1[0] = 0.0;
                    if col + 1 < n {
                        let (c1, k1) = param_map[col + 1];
                        curves_d2[c1].discounts[k1].d1[1] = 0.0;
                    }
                    col += 2;
                }
            } else {
                raw_jq[(i, i)] = h.quote_derivative(&curves);
                for col in 0..n {
                    let (c0, k0) = param_map[col];
                    curves_d1[c0].discounts[k0].d[0] = 1.0;
                    raw_jt[(i, col)] = h.residual_curves_dual(&curves_d1).d[0];
                    curves_d1[c0].discounts[k0].d[0] = 0.0;
                }
            }
            row_jets.push(boxed.map(RetainedMultiRowJet2));
        }

        if raw_jt.iter().any(|v| !v.is_finite()) || raw_jq.iter().any(|v| !v.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite assembled multi-curve Jacobian".into(),
            ));
        }

        if is_exact_square {
            // Verify every row residual vanishes in physical residual units and every pillar is referenced.
            for i in 0..m {
                let mut row_scale = 0.0_f64;
                for j in 0..n {
                    row_scale = row_scale.max(final_jx[(i, j)].abs());
                }
                let raw_r = (final_r[i] / weights[i]).abs();
                let scale = (row_scale / weights[i])
                    .max((raw_jq[(i, i)] * quotes[i]).abs())
                    .max(1e-12);
                if !raw_r.is_finite() || raw_r > options.accuracy * scale {
                    return Err(BootstrapError::Solver(format!(
                        "multi-curve residual row {i} exceeded tolerance: {raw_r:.3e}"
                    )));
                }
            }
            for p in 0..n {
                let mut col_norm = 0.0_f64;
                for i in 0..m {
                    col_norm = col_norm.max(final_jx[(i, p)].abs());
                }
                if col_norm == 0.0 {
                    // Probe finite perturbations around x[p] to distinguish a true cubic-root
                    // crossing (f(x+-h) != 0) from an unreferenced/dead pillar.
                    let mut xp_probe = x.clone();
                    xp_probe[p] = (x[p] + 0.05).min(max_log_df);
                    let r_hi = eval_residual_vec(&xp_probe)?;
                    xp_probe[p] = (x[p] - 0.05).max(min_log_df);
                    let r_lo = eval_residual_vec(&xp_probe)?;
                    let diff = (&r_hi - &r_lo).amax();
                    if !diff.is_finite() || diff == 0.0 {
                        return Err(BootstrapError::Solver(format!(
                            "unidentifiable dead pillar {p} in multi-curve bootstrap"
                        )));
                    }
                }
            }
        } else {
            let final_grad = final_jx.transpose() * &final_r;
            let final_phi = 0.5 * final_r.norm_squared();
            if !final_phi.is_finite()
                || (final_grad.amax() > options.accuracy * final_r.norm().max(1.0)
                    && final_phi > 1e-30)
            {
                return Err(BootstrapError::Solver(format!(
                    "least-squares multi-curve bootstrap failed to reach stationarity: {:.3e}",
                    final_grad.amax()
                )));
            }
        }

        let (j_theta, j_q) = if is_exact_square {
            (raw_jt, raw_jq)
        } else {
            // Exact normal-equation Hessian sensitivity when M != N or penalized:
            // d/dD (1/2 ||W F||^2 + 1/2 ||R_pen ln D||^2) = 0 -> (N x N, N x M)
            let w_jt = DMatrix::from_fn(m, n, |i, j| weights[i] * raw_jt[(i, j)]);
            let w_jq = DMatrix::from_fn(m, m, |i, j| weights[i] * raw_jq[(i, j)]);
            let mut g_theta = w_jt.transpose() * &w_jt;
            let mut g_q = w_jt.transpose() * w_jq;
            if r_pen.nrows() > 0 {
                // Convert log-DF penalty R_pen^T R_pen to DF coordinates via diag(1 / D_p),
                // including the chain-rule second derivative -diag((R_pen^T R_pen ln D)_p / D_p^2).
                let pen_df =
                    DMatrix::from_fn(r_pen.nrows(), n, |i, p| r_pen[(i, p)] / parameters[p]);
                g_theta += pen_df.transpose() * pen_df;
                let x_vec = DVector::from_column_slice(&x);
                let rtr_x = r_pen.transpose() * (&r_pen * &x_vec);
                for p in 0..n {
                    g_theta[(p, p)] -= rtr_x[p] / (parameters[p] * parameters[p]);
                }
            }
            // Accumulate non-zero residual curvature sum_i w_i^2 F_i d^2 F_i / (dD dD)
            // and cross-curvature sum_i w_i^2 F_i d^2 F_i / (dD dq_i).
            for (i, h) in helpers.iter().enumerate() {
                let w2_f = weights[i] * final_r[i];
                if w2_f == 0.0 {
                    continue;
                }
                let q_const = Dual2::from_value(quotes[i]);
                let eval_jet2 = |c_d2: &[DiscountCurve<Dual2<2>>], q_val: Dual2<2>| {
                    h.residual_curves_jet2(c_d2, q_val)
                        .or_else(|| row_jets[i].as_ref().map(|rj| (rj.0)(c_d2, q_val)))
                };
                if eval_jet2(&curves_d2, q_const).is_none() {
                    continue;
                }
                for p in 0..n {
                    let (cp, kp) = param_map[p];
                    curves_d2[cp].discounts[kp].d1[0] = 1.0;
                    for q_col in p..n {
                        if q_col == p {
                            if let Some(res) = eval_jet2(&curves_d2, q_const)
                                && res.d2[0][0].is_finite()
                            {
                                g_theta[(p, p)] += w2_f * res.d2[0][0];
                            }
                        } else {
                            let (cq, kq) = param_map[q_col];
                            curves_d2[cq].discounts[kq].d1[1] = 1.0;
                            if let Some(res) = eval_jet2(&curves_d2, q_const)
                                && res.d2[0][1].is_finite()
                            {
                                let term = w2_f * res.d2[0][1];
                                g_theta[(p, q_col)] += term;
                                g_theta[(q_col, p)] += term;
                            }
                            curves_d2[cq].discounts[kq].d1[1] = 0.0;
                        }
                    }
                    let q_seed = Dual2::variable(quotes[i], 1);
                    if let Some(res) = eval_jet2(&curves_d2, q_seed)
                        && res.d2[0][1].is_finite()
                    {
                        g_q[(p, i)] += w2_f * res.d2[0][1];
                    }
                    curves_d2[cp].discounts[kp].d1[0] = 0.0;
                }
            }
            (g_theta, g_q)
        };

        let mut out = Self {
            parameters,
            quotes,
            curves,
            curve_pillar_offsets: offsets,
            sensitivity: IftSystemSensitivity::new(j_theta, j_q),
            max_abs_residual,
            iterations,
            is_exact_square,
            row_jets,
            snapshot: None,
        };
        out.capture_snapshot();
        Ok(out)
    }

    fn capture_snapshot(&mut self) {
        self.snapshot = Some(MultiCurveSnapshot {
            parameters: self.parameters.clone(),
            quotes: self.quotes.clone(),
            curve_pillar_offsets: self.curve_pillar_offsets.clone(),
            curve_refs: self.curves.iter().map(|c| c.reference_date).collect(),
            curve_times: self.curves.iter().map(|c| c.times.clone()).collect(),
            curve_discounts: self.curves.iter().map(|c| c.discounts.clone()).collect(),
            is_exact_square: self.is_exact_square,
            j_theta: self.sensitivity.j_theta.clone(),
            j_q: self.sensitivity.j_q.clone(),
        });
    }

    /// Returns `true` iff no calibrated field has been mutated since construction.
    pub fn matches_snapshot(&self) -> bool {
        let Some(snap) = &self.snapshot else {
            return false;
        };
        self.parameters == snap.parameters
            && self.quotes == snap.quotes
            && self.curve_pillar_offsets == snap.curve_pillar_offsets
            && self.is_exact_square == snap.is_exact_square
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
        self.is_exact_square
            && !self.parameters.is_empty()
            && self.row_jets.len() == self.parameters.len()
            && self.quotes.len() == self.parameters.len()
            && self.row_jets.iter().all(Option::is_some)
    }

    fn checked_ift(&self, require_row_jets: bool) -> Result<EquilibratedIft<'_>, BootstrapError> {
        if !self.is_exact_square {
            return Err(BootstrapError::Solver(
                "exact implicit-function quote sensitivities require square unpenalized calibration"
                    .into(),
            ));
        }
        EquilibratedIft::check_inputs(&self.parameters, &self.quotes, &self.sensitivity)?;
        if require_row_jets && !self.has_complete_row_jets() {
            return Err(BootstrapError::Solver(
                "incomplete exact second-order calibration evaluators".into(),
            ));
        }
        if !self.matches_snapshot() {
            return Err(BootstrapError::Solver(
                "stale or mutated calibrated multi-curve snapshot".into(),
            ));
        }
        EquilibratedIft::factor(
            &self.parameters,
            &self.quotes,
            &self.sensitivity,
            CurveLayout::Global,
        )
    }

    /// Run the physical log-DF rank-deficiency and snapshot integrity verification.
    pub fn verify_well_conditioned(&self) -> Result<(), BootstrapError> {
        self.checked_ift(false).map(|_| ())
    }

    /// Parameter slice range `start..end` in `self.parameters` belonging to `curve_idx`.
    pub fn curve_parameter_range(&self, curve_idx: usize) -> Option<Range<usize>> {
        if curve_idx < self.curves.len() && self.curve_pillar_offsets.len() == self.curves.len() + 1
        {
            Some(self.curve_pillar_offsets[curve_idx]..self.curve_pillar_offsets[curve_idx + 1])
        } else {
            None
        }
    }

    fn split_nodes<S, T: Real>(
        &self,
        nodes: &[S],
        discounts: impl Fn(&[S]) -> Vec<T>,
    ) -> Result<Vec<DiscountCurve<T>>, BootstrapError> {
        let offsets = &self.curve_pillar_offsets;
        if self.curves.is_empty()
            || nodes.len() != self.parameters.len()
            || offsets.len() != self.curves.len() + 1
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&nodes.len())
        {
            return Err(BootstrapError::InvalidInput);
        }
        let mut out = Vec::with_capacity(self.curves.len());
        for (c, pair) in self.curves.iter().zip(offsets.windows(2)) {
            let slice = nodes
                .get(pair[0]..pair[1])
                .ok_or(BootstrapError::InvalidInput)?;
            let dc = DiscountCurve::try_new(c.reference_date, c.times.clone(), discounts(slice))
                .map_err(|_| BootstrapError::InvalidInput)?;
            out.push(dc);
        }
        Ok(out)
    }

    /// Reconstruct AD `DiscountCurve<T>` instances from a flat parameter slice `nodes` of length `N`.
    pub fn split_ad_curves<T: Real>(
        &self,
        nodes: &[T],
    ) -> Result<Vec<DiscountCurve<T>>, BootstrapError> {
        TapeScope::rollback_on_err(|| self.split_nodes(nodes, <[T]>::to_vec))
    }

    /// Infallible convenience wrapper around [`Self::split_ad_curves`] for pricer closures.
    pub fn to_ad_curves<T: Real>(&self, nodes: &[T]) -> Vec<DiscountCurve<T>> {
        assert_eq!(nodes.len(), self.parameters.len());
        self.curves
            .iter()
            .enumerate()
            .map(|(c_idx, c)| {
                let s = self.curve_pillar_offsets[c_idx];
                let e = self.curve_pillar_offsets[c_idx + 1];
                c.to_ad_curve(&nodes[s..e])
            })
            .collect()
    }

    /// Full cross-curve parameter-to-quote Jacobian $\partial \theta / \partial q$ (`N x M`).
    pub fn jacobian_dtheta_dq(&self) -> DMatrix<f64> {
        self.sensitivity.jacobian_dtheta_dq()
    }

    /// Checked cross-curve Jacobian $\partial \theta / \partial q$ (`N x M`) with physical
    /// log-DF rank verification.
    pub fn try_jacobian_dtheta_dq(&self) -> Result<DMatrix<f64>, BootstrapError> {
        let ift = self.checked_ift(false)?;
        ift.solve_jacobian()
    }

    /// Extract the `K_c x M` block $\partial D^{(c)} / \partial q$ for `curve_idx` across all quotes
    /// (matching `QuantLib::PiecewiseYieldCurve::inverseJacobian()` in a `MultiCurve` group).
    pub fn try_curve_cross_jacobian(
        &self,
        curve_idx: usize,
    ) -> Result<DMatrix<f64>, BootstrapError> {
        let range = self
            .curve_parameter_range(curve_idx)
            .ok_or(BootstrapError::InvalidInput)?;
        let full = self.try_jacobian_dtheta_dq()?;
        Ok(full.rows(range.start, range.len()).into_owned())
    }

    pub fn vjp(&self, pillar_sensitivities: &[f64]) -> Vec<f64> {
        self.sensitivity.vjp(pillar_sensitivities)
    }

    pub fn jvp(&self, quote_tangents: &[f64]) -> Vec<f64> {
        self.sensitivity.jvp(quote_tangents)
    }

    /// Checked first-order valuation and par-quote DV01 vector $\partial V / \partial q$.
    pub fn try_value_and_par_dv01<F>(&self, pricer: F) -> Result<(f64, Vec<f64>), BootstrapError>
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let ift = self.checked_ift(false)?;
        let (value, g_theta) = TapeScope::value_and_gradient(&self.parameters, pricer);
        if !value.is_finite() || g_theta.iter().any(|x| !x.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite holding value or pillar gradient".into(),
            ));
        }
        let hat_lambda = ift.solve_scaled_adjoint(&g_theta)?;
        let dv01 = ift.quote_gradient(&hat_lambda, &[])?;
        Ok((value, dv01))
    }

    pub fn value_and_par_dv01<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let (value, pillar) = TapeScope::value_and_gradient(&self.parameters, pricer);
        (value, self.sensitivity.vjp(&pillar))
    }

    /// Exact value, cross-curve par-quote DV01, and full second-order quote Hessian $\Gamma = \partial^2 V / \partial q^2$.
    pub fn try_value_par_dv01_and_gamma<F>(
        &self,
        pricer: F,
    ) -> Result<(f64, Vec<f64>, DMatrix<f64>), BootstrapError>
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let ift = self.checked_ift(true)?;
        let holding = HoldingHessian::record(&self.parameters, &[], |vars, _| pricer(vars));
        ift.quote_hessian(&holding, || SeededMultiJet2Curves::try_new(self))
    }

    /// Exact value, par-quote DV01, and full second-order quote Hessian for holdings $V(\theta(q), q)$
    /// that depend directly on both calibrated pillars and live market quotes.
    pub fn try_value_par_dv01_and_gamma_with_quotes<F>(
        &self,
        pricer: F,
    ) -> Result<(f64, Vec<f64>, DMatrix<f64>), BootstrapError>
    where
        F: Fn(&[TapeVar<f64>], &[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let ift = self.checked_ift(true)?;
        let holding = HoldingHessian::record(&self.parameters, &self.quotes, &pricer);
        ift.quote_hessian(&holding, || SeededMultiJet2Curves::try_new(self))
    }

    /// Exact directional second derivative $u^T (\partial^2 V / \partial q^2) v$ in $O(1)$
    /// 2D Hessian evaluations without materializing the full $M \times M$ Hessian matrix.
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
        self.checked_ift(true)?
            .directional_quote_hessian(&pricer, dir_u, dir_v, || {
                SeededMultiJet2Curves::try_new(self)
            })
    }
}
