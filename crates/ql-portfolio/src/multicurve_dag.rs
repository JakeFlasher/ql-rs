//! Multi-currency, multi-curve incremental portfolio risk DAG with bit-canonical
//! market dependency caching, `rayon` parallel trade valuation, analytical IFT
//! quote deltas, and exact `Dual2` second-order quote + cross-currency Hessians.

use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{
    DepositInstrument, DiscountCurve, DiscountedIrsMultiHelper, FraInstrument,
    GlobalBootstrapOptions, IrsSwapInstrument, MultiCurveHelper, MultiCurveJet2Evaluator,
    MultiCurveSystem, OisSwapInstrument, SingleCurveMultiAdapter, TenorBasisMultiHelper,
    YieldTermStructure,
};
use ql_instruments::{DatedOvernightFutureRateHelper, OvernightFutureConvexity, SwapType};
use ql_math::PhiloxRng;
use ql_models::{AnalyticCcLgmFxOptionEngine, FxBsComponent, IrLgm1fParametrization};
use ql_scripting::{
    CompiledDslProgram, DslCond, DslExpr, DslStmt, HistoricalFixings, ScriptDslProgram,
    compile_dsl_fuzzy, evaluate_compiled_dsl_path,
};
use ql_time::{Date, DayCounter, Frequency, Period};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, OnceLock, RwLock};

use crate::canonical_f64_bits;

/// Errors returned by [`MultiCurvePortfolioDag`] and [`MultiCurveMarketSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MultiCurvePortfolioError {
    #[error("portfolio trade ids must be unique (duplicate id {0})")]
    DuplicateTradeId(usize),
    #[error("curve group {group} calibration failed: {message}")]
    CurveCalibration { group: usize, message: String },
    #[error("invalid market snapshot: {0}")]
    InvalidMarket(String),
    #[error("invalid trade {trade_id}: {message}")]
    InvalidTrade { trade_id: usize, message: String },
    #[error("trade {trade_id} valuation failed: {message}")]
    Valuation { trade_id: usize, message: String },
    #[error("portfolio numerical overflow: {0}")]
    Numerical(String),
    #[error("curve or trade cache unavailable after calibration")]
    CacheUnavailable,
}

#[inline]
fn same_f64(a: f64, b: f64) -> bool {
    canonical_f64_bits(a) == canonical_f64_bits(b)
}

#[inline]
fn same_f64_slice(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| same_f64(x, y))
}

#[inline]
fn same_opt_f64(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => same_f64(x, y),
        _ => false,
    }
}

#[inline]
fn set_mask_bit(mask: &mut u64, idx: usize) {
    if idx < 64 {
        *mask |= 1u64 << idx;
    }
}

#[inline]
fn push_unique_sorted(vec: &mut Vec<usize>, value: usize) {
    if let Err(pos) = vec.binary_search(&value) {
        vec.insert(pos, value);
    }
}

#[inline]
fn next_coupon_end(prev: Date, end: Date, freq: Frequency) -> Date {
    if matches!(freq, Frequency::Once) {
        end
    } else {
        prev.add_period(Period::from(freq), false).min(end)
    }
}

#[inline]
fn project_floating_coupon<T: Real>(
    proj: &DiscountCurve<T>,
    prev: Date,
    next: Date,
    accrual_dc: &DayCounter,
    curve_dc: &DayCounter,
) -> Option<(T, f64)> {
    let proj_ref = proj.reference_date();
    let raw_t1 = curve_dc.year_fraction(proj_ref, prev, None, None);
    let t1 = raw_t1.max(0.0);
    let t2 = curve_dc.year_fraction(proj_ref, next, None, None);
    let dt_proj = t2 - t1;
    if next <= proj_ref || !dt_proj.is_finite() || dt_proj <= 0.0 {
        return None;
    }
    let tau_acc = accrual_dc.year_fraction(prev, next, None, None);
    if !tau_acc.is_finite() || tau_acc <= 0.0 {
        return None;
    }
    let fwd_amt = if raw_t1 >= 0.0 && prev >= proj_ref && accrual_dc == curve_dc {
        proj.discount_factor(t1) / proj.discount_factor(t2) - T::one()
    } else {
        (proj.discount_factor(t1) / proj.discount_factor(t2) - T::one()) * (tau_acc / dt_proj)
    };
    Some((fwd_amt, tau_acc))
}

// ============================================================================
// Multi-Curve Cross-Currency CSA Basis Helper
// ============================================================================

/// Cross-currency floating-leg CSA discount-curve calibration helper for a
/// [`MultiCurveSystem`].
///
/// Under opposite-currency (e.g. USD SOFR) collateral, the collateral-currency
/// flat floating leg with notional exchanges prices at par, so the par cross-currency
/// basis spread on the foreign floating leg (`proj_curve_idx`) discounted on the
/// CSA discount curve (`pillar_curve_idx`) is
/// $$s_{\text{implied}} = \frac{P_{\text{disc}}(t_0) - P_{\text{disc}}(T) - \sum_j F_{\text{proj}, j}\,P_{\text{disc}}(t_j)}{\sum_j \tau_j\,P_{\text{disc}}(t_j)}.$$
#[derive(Clone, Debug, PartialEq)]
pub struct XccyBasisFloatMultiHelper {
    pub pillar_curve_idx: usize,
    pub proj_curve_idx: usize,
    pub start: Date,
    pub end: Date,
    pub frequency: Frequency,
    pub spread: f64,
    pub accrual_dc: DayCounter,
    pub curve_dc: DayCounter,
}

impl XccyBasisFloatMultiHelper {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pillar_curve_idx: usize,
        proj_curve_idx: usize,
        start: Date,
        end: Date,
        frequency: Frequency,
        spread: f64,
        accrual_dc: DayCounter,
        curve_dc: DayCounter,
    ) -> Self {
        Self {
            pillar_curve_idx,
            proj_curve_idx,
            start,
            end,
            frequency,
            spread,
            accrual_dc,
            curve_dc,
        }
    }

    pub fn par_spread<T: Real>(&self, proj: &DiscountCurve<T>, disc: &DiscountCurve<T>) -> T {
        if self.start < disc.reference_date()
            || self.start >= self.end
            || matches!(self.frequency, Frequency::NoFrequency)
        {
            return T::from_f64(f64::NAN);
        }
        let mut float_pv = T::zero();
        let mut annuity = T::zero();
        let mut prev = self.start;
        while prev < self.end {
            let next = next_coupon_end(prev, self.end, self.frequency);
            let Some((fwd_amt, tau_acc)) =
                project_floating_coupon(proj, prev, next, &self.accrual_dc, &self.curve_dc)
            else {
                return T::from_f64(f64::NAN);
            };
            let t_pay = self
                .curve_dc
                .year_fraction(disc.reference_date(), next, None, None);
            let p_disc = disc.discount_factor(t_pay);
            float_pv += fwd_amt * p_disc;
            annuity += p_disc * tau_acc;
            prev = next;
        }
        let t_start = self
            .curve_dc
            .year_fraction(disc.reference_date(), self.start, None, None)
            .max(0.0);
        let t_end = self
            .curve_dc
            .year_fraction(disc.reference_date(), self.end, None, None);
        let p_start = disc.discount_factor(t_start);
        let p_end = disc.discount_factor(t_end);
        (p_start - p_end - float_pv) / annuity
    }

    fn eval_generic<T: Real>(&self, curves: &[DiscountCurve<T>], quote: T) -> T {
        let (Some(proj), Some(disc)) = (
            curves.get(self.proj_curve_idx),
            curves.get(self.pillar_curve_idx),
        ) else {
            return T::from_f64(f64::NAN);
        };
        self.par_spread(proj, disc) - quote
    }
}

impl MultiCurveHelper for XccyBasisFloatMultiHelper {
    fn curve_index(&self) -> usize {
        self.pillar_curve_idx
    }

    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.curve_dc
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

// ============================================================================
// Market Snapshot & Bit-Canonical Comparison
// ============================================================================

/// Builder closure for custom [`MultiCurveHelper`] instruments parameterized by a live quote.
pub type CustomMultiCurveHelperBuilder =
    Arc<dyn Fn(f64) -> Result<Arc<dyn MultiCurveHelper>, String> + Send + Sync>;

#[derive(Clone)]
pub(crate) struct CustomParMetadata {
    pub quote_scale: f64,
    pub quote_offset: f64,
    pub evaluator: Option<Arc<dyn crate::CustomParRateEvaluator>>,
}

struct CustomParMetaGuard {
    key: OnceLock<usize>,
}

impl CustomParMetaGuard {
    fn new() -> Self {
        Self {
            key: OnceLock::new(),
        }
    }
}

impl Drop for CustomParMetaGuard {
    fn drop(&mut self) {
        if let Some(&key) = self.key.get()
            && let Ok(mut map) = custom_par_metadata_registry().write()
        {
            map.remove(&key);
        }
    }
}

fn custom_par_metadata_registry() -> &'static RwLock<HashMap<usize, CustomParMetadata>> {
    static REGISTRY: OnceLock<RwLock<HashMap<usize, CustomParMetadata>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn register_custom_par_metadata(
    builder: &CustomMultiCurveHelperBuilder,
    guard: Arc<CustomParMetaGuard>,
    meta: CustomParMetadata,
) {
    let key = Arc::as_ptr(builder) as *const () as usize;
    if let Ok(mut map) = custom_par_metadata_registry().write() {
        map.insert(key, meta);
    }
    let _ = guard.key.set(key);
}

pub(crate) fn custom_builder_par_metadata(
    builder: &CustomMultiCurveHelperBuilder,
) -> Option<CustomParMetadata> {
    let key = Arc::as_ptr(builder) as *const () as usize;
    custom_par_metadata_registry()
        .read()
        .ok()
        .and_then(|map| map.get(&key).cloned())
}

/// Explicit par-stress metadata descriptor for a [`MultiCurveInstrument::Custom`] curve helper.
///
/// Specifies `pillar_curve_idx`, maturity `end`, `curve_day_counter`, a generic par-rate
/// `evaluator`, and an optional linear quote transform
/// `market_quote = quote_offset + quote_scale * par_rate` (defaulting to identity `1.0`, `0.0`).
#[derive(Clone)]
pub struct CustomParStressDescriptor {
    pub pillar_curve_idx: usize,
    pub end: Date,
    pub curve_day_counter: DayCounter,
    pub evaluator: Arc<dyn crate::CustomParRateEvaluator>,
    pub quote_scale: f64,
    pub quote_offset: f64,
}

impl fmt::Debug for CustomParStressDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomParStressDescriptor")
            .field("pillar_curve_idx", &self.pillar_curve_idx)
            .field("end", &self.end)
            .field("curve_day_counter", &self.curve_day_counter)
            .field("quote_scale", &self.quote_scale)
            .field("quote_offset", &self.quote_offset)
            .finish()
    }
}

impl CustomParStressDescriptor {
    /// Construct a descriptor with identity quote convention (`market_quote == par_rate`).
    pub fn new(
        pillar_curve_idx: usize,
        end: Date,
        curve_day_counter: DayCounter,
        evaluator: Arc<dyn crate::CustomParRateEvaluator>,
    ) -> Self {
        Self {
            pillar_curve_idx,
            end,
            curve_day_counter,
            evaluator,
            quote_scale: 1.0,
            quote_offset: 0.0,
        }
    }

    /// Construct a descriptor directly from any [`crate::GenericParRateKernel`].
    pub fn from_kernel<K: crate::GenericParRateKernel + 'static>(
        pillar_curve_idx: usize,
        end: Date,
        curve_day_counter: DayCounter,
        kernel: K,
    ) -> Self {
        Self::new(pillar_curve_idx, end, curve_day_counter, Arc::new(kernel))
    }

    /// Set a linear quote-to-par mapping `market_quote = quote_offset + quote_scale * par_rate`
    /// (for example `quote_scale = -100.0, quote_offset = 100.0` for price-quoted rate futures).
    pub fn with_linear_quote_transform(mut self, quote_scale: f64, quote_offset: f64) -> Self {
        self.quote_scale = quote_scale;
        self.quote_offset = quote_offset;
        self
    }
}

struct GenericParRateMultiHelper<K> {
    pillar_curve_idx: usize,
    end: Date,
    curve_day_counter: DayCounter,
    quote: f64,
    quote_scale: f64,
    quote_offset: f64,
    kernel: Arc<K>,
}

impl<K: crate::GenericParRateKernel + 'static> GenericParRateMultiHelper<K> {
    fn eval_generic<T: Real>(&self, curves: &[DiscountCurve<T>], quote: T) -> T {
        match self.kernel.eval_par_rate(curves) {
            Ok(par) => T::from_f64(self.quote_offset) + par * self.quote_scale - quote,
            Err(_) => T::from_f64(f64::NAN),
        }
    }
}

impl<K: crate::GenericParRateKernel + 'static> MultiCurveHelper for GenericParRateMultiHelper<K> {
    fn curve_index(&self) -> usize {
        self.pillar_curve_idx
    }

    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.curve_day_counter
            .year_fraction(reference_date, self.end, None, None)
    }

    fn quote_value(&self) -> f64 {
        self.quote
    }

    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        self.eval_generic(curves, self.quote)
    }

    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        self.eval_generic(curves, Dual::from_value(self.quote))
    }

    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        Some(self.eval_generic(curves, quote))
    }

    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        let kernel = Arc::clone(&self.kernel);
        let quote_scale = self.quote_scale;
        let quote_offset = self.quote_offset;
        Some(Arc::new(move |curves, quote| {
            match kernel.eval_par_rate(curves) {
                Ok(par) => Dual2::from_f64(quote_offset) + par * quote_scale - quote,
                Err(_) => Dual2::from_f64(f64::NAN),
            }
        }))
    }
}

/// Calibration instrument template inside a [`MultiCurveGroupSpec`].
///
/// The live market quote for each instrument is stored in [`MultiCurveGroupSpec::quotes`]
/// at the corresponding index so quote updates and bit-canonical comparisons require
/// no helper reconstruction on cache hits.
#[derive(Clone)]
pub enum MultiCurveInstrument {
    Deposit {
        curve_idx: usize,
        start: Date,
        end: Date,
        day_counter: DayCounter,
    },
    Fra {
        curve_idx: usize,
        fixing_start: Date,
        fixing_end: Date,
        day_counter: DayCounter,
    },
    OisSwap {
        curve_idx: usize,
        start: Date,
        end: Date,
        frequency: Frequency,
        day_counter: DayCounter,
    },
    DiscountedIrs {
        proj_idx: usize,
        disc_idx: usize,
        pillar_curve_idx: usize,
        start: Date,
        end: Date,
        fixed_frequency: Frequency,
        fixed_day_counter: DayCounter,
        float_frequency: Option<Frequency>,
        float_day_counter: Option<DayCounter>,
        curve_day_counter: Option<DayCounter>,
    },
    TenorBasis {
        pillar_curve_idx: usize,
        curve_a: usize,
        curve_b: usize,
        disc_idx: usize,
        start: Date,
        end: Date,
        freq_a: Frequency,
        freq_b: Frequency,
        day_counter_a: DayCounter,
        day_counter_b: DayCounter,
        curve_day_counter: DayCounter,
    },
    /// Dated overnight index future helper (`DatedOvernightFutureRateHelper`), quoted in
    /// futures price points `100 * (1 - R_fut)`.
    OvernightFuture {
        curve_idx: usize,
        helper: DatedOvernightFutureRateHelper,
    },
    /// Cross-currency CSA discount-curve helper calibrated from basis spreads against a
    /// floating index curve in the same group.
    XccyBasisFloat {
        pillar_curve_idx: usize,
        proj_curve_idx: usize,
        start: Date,
        end: Date,
        frequency: Frequency,
        accrual_dc: DayCounter,
        curve_dc: DayCounter,
    },
    /// Custom helper factory identified by `tag` for cache equivalence checks.
    Custom {
        tag: u64,
        builder: CustomMultiCurveHelperBuilder,
    },
}

impl fmt::Debug for MultiCurveInstrument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deposit {
                curve_idx,
                start,
                end,
                day_counter,
            } => f
                .debug_struct("Deposit")
                .field("curve_idx", curve_idx)
                .field("start", start)
                .field("end", end)
                .field("day_counter", day_counter)
                .finish(),
            Self::Fra {
                curve_idx,
                fixing_start,
                fixing_end,
                day_counter,
            } => f
                .debug_struct("Fra")
                .field("curve_idx", curve_idx)
                .field("fixing_start", fixing_start)
                .field("fixing_end", fixing_end)
                .field("day_counter", day_counter)
                .finish(),
            Self::OisSwap {
                curve_idx,
                start,
                end,
                frequency,
                day_counter,
            } => f
                .debug_struct("OisSwap")
                .field("curve_idx", curve_idx)
                .field("start", start)
                .field("end", end)
                .field("frequency", frequency)
                .field("day_counter", day_counter)
                .finish(),
            Self::DiscountedIrs {
                proj_idx,
                disc_idx,
                pillar_curve_idx,
                start,
                end,
                ..
            } => f
                .debug_struct("DiscountedIrs")
                .field("proj_idx", proj_idx)
                .field("disc_idx", disc_idx)
                .field("pillar_curve_idx", pillar_curve_idx)
                .field("start", start)
                .field("end", end)
                .finish(),
            Self::TenorBasis {
                pillar_curve_idx,
                curve_a,
                curve_b,
                disc_idx,
                start,
                end,
                ..
            } => f
                .debug_struct("TenorBasis")
                .field("pillar_curve_idx", pillar_curve_idx)
                .field("curve_a", curve_a)
                .field("curve_b", curve_b)
                .field("disc_idx", disc_idx)
                .field("start", start)
                .field("end", end)
                .finish(),
            Self::OvernightFuture { curve_idx, helper } => f
                .debug_struct("OvernightFuture")
                .field("curve_idx", curve_idx)
                .field("helper", helper)
                .finish(),
            Self::XccyBasisFloat {
                pillar_curve_idx,
                proj_curve_idx,
                start,
                end,
                frequency,
                ..
            } => f
                .debug_struct("XccyBasisFloat")
                .field("pillar_curve_idx", pillar_curve_idx)
                .field("proj_curve_idx", proj_curve_idx)
                .field("start", start)
                .field("end", end)
                .field("frequency", frequency)
                .finish(),
            Self::Custom { tag, .. } => f.debug_struct("Custom").field("tag", tag).finish(),
        }
    }
}

impl MultiCurveInstrument {
    /// Convenience constructor for [`MultiCurveInstrument::Custom`].
    pub fn custom(tag: u64, builder: CustomMultiCurveHelperBuilder) -> Self {
        Self::Custom { tag, builder }
    }

    /// Convenience constructor for [`MultiCurveInstrument::Custom`] with a linear quote transform
    /// `market_quote = quote_offset + quote_scale * par_rate`.
    pub fn custom_with_quote_transform(
        tag: u64,
        builder: CustomMultiCurveHelperBuilder,
        quote_scale: f64,
        quote_offset: f64,
    ) -> Self {
        let guard = Arc::new(CustomParMetaGuard::new());
        let guard_in_closure = Arc::clone(&guard);
        let wrapped: CustomMultiCurveHelperBuilder = Arc::new(move |quote| {
            let _keep_alive = &guard_in_closure;
            if !quote_scale.is_finite() || quote_scale == 0.0 || !quote_offset.is_finite() {
                return Err(
                    "custom helper linear quote transform must be finite and non-zero".into(),
                );
            }
            builder(quote)
        });
        register_custom_par_metadata(
            &wrapped,
            guard,
            CustomParMetadata {
                quote_scale,
                quote_offset,
                evaluator: None,
            },
        );
        Self::Custom {
            tag,
            builder: wrapped,
        }
    }

    /// Linear quote-to-par transform `(quote_scale, quote_offset)` mapping decimal par rates
    /// to market quotes via `market_quote = quote_offset + quote_scale * par_rate`.
    pub fn quote_transform(&self) -> (f64, f64) {
        match self {
            Self::OvernightFuture { .. } => (-100.0, 100.0),
            Self::Custom { builder, .. } => custom_builder_par_metadata(builder)
                .map_or((1.0, 0.0), |m| (m.quote_scale, m.quote_offset)),
            _ => (1.0, 0.0),
        }
    }

    /// Construct a [`MultiCurveInstrument::Custom`] calibration helper directly from a
    /// [`crate::GenericParRateKernel`], automatically supporting full `Dual<1>`/`Dual2<2>`
    /// bootstrap sensitivities and [`crate::ParStressScenarioConverter`] par stressing.
    pub fn custom_from_par_kernel<K: crate::GenericParRateKernel + 'static>(
        tag: u64,
        pillar_curve_idx: usize,
        end: Date,
        curve_day_counter: DayCounter,
        kernel: K,
    ) -> Self {
        Self::custom_from_par_kernel_with_quote_transform(
            tag,
            pillar_curve_idx,
            end,
            curve_day_counter,
            kernel,
            1.0,
            0.0,
        )
    }

    /// Construct a [`MultiCurveInstrument::Custom`] calibration helper from a
    /// [`crate::GenericParRateKernel`] with linear quote transform
    /// `market_quote = quote_offset + quote_scale * par_rate`.
    pub fn custom_from_par_kernel_with_quote_transform<K: crate::GenericParRateKernel + 'static>(
        tag: u64,
        pillar_curve_idx: usize,
        end: Date,
        curve_day_counter: DayCounter,
        kernel: K,
        quote_scale: f64,
        quote_offset: f64,
    ) -> Self {
        let kernel = Arc::new(kernel);
        let evaluator: Arc<dyn crate::CustomParRateEvaluator> = Arc::clone(&kernel) as _;
        let guard = Arc::new(CustomParMetaGuard::new());
        let guard_in_closure = Arc::clone(&guard);
        let builder: CustomMultiCurveHelperBuilder = Arc::new(move |quote| {
            let _keep_alive = &guard_in_closure;
            if !quote.is_finite()
                || !quote_scale.is_finite()
                || quote_scale == 0.0
                || !quote_offset.is_finite()
            {
                return Err("custom par-kernel quote and linear transform must be finite".into());
            }
            Ok(Arc::new(GenericParRateMultiHelper {
                pillar_curve_idx,
                end,
                curve_day_counter: curve_day_counter.clone(),
                quote,
                quote_scale,
                quote_offset,
                kernel: Arc::clone(&kernel),
            }))
        });
        register_custom_par_metadata(
            &builder,
            guard,
            CustomParMetadata {
                quote_scale,
                quote_offset,
                evaluator: Some(evaluator),
            },
        );
        Self::Custom { tag, builder }
    }

    fn validate_terms(&self) -> Result<(), String> {
        match self {
            Self::Deposit { start, end, .. } => {
                if start >= end {
                    return Err("Deposit requires start < end".into());
                }
            }
            Self::Fra {
                fixing_start,
                fixing_end,
                ..
            } => {
                if fixing_start >= fixing_end {
                    return Err("Fra requires fixing_start < fixing_end".into());
                }
            }
            Self::OisSwap {
                start,
                end,
                frequency,
                ..
            } => {
                if start >= end {
                    return Err("OisSwap requires start < end".into());
                }
                if matches!(frequency, Frequency::NoFrequency) {
                    return Err("OisSwap frequency must not be NoFrequency".into());
                }
            }
            Self::DiscountedIrs {
                start,
                end,
                fixed_frequency,
                float_frequency,
                ..
            } => {
                if start >= end {
                    return Err("DiscountedIrs requires start < end".into());
                }
                if matches!(fixed_frequency, Frequency::NoFrequency)
                    || matches!(float_frequency, Some(Frequency::NoFrequency))
                {
                    return Err("DiscountedIrs frequency must not be NoFrequency".into());
                }
            }
            Self::TenorBasis {
                start,
                end,
                freq_a,
                freq_b,
                ..
            } => {
                if start >= end {
                    return Err("TenorBasis requires start < end".into());
                }
                if matches!(freq_a, Frequency::NoFrequency)
                    || matches!(freq_b, Frequency::NoFrequency)
                {
                    return Err("TenorBasis frequencies must not be NoFrequency".into());
                }
            }
            Self::XccyBasisFloat {
                start,
                end,
                frequency,
                ..
            } => {
                if start >= end {
                    return Err("XccyBasisFloat requires start < end".into());
                }
                if matches!(frequency, Frequency::NoFrequency) {
                    return Err("XccyBasisFloat frequency must not be NoFrequency".into());
                }
            }
            Self::OvernightFuture { .. } | Self::Custom { .. } => {}
        }
        Ok(())
    }

    fn instantiate(
        &self,
        quote: f64,
        group: usize,
    ) -> Result<Arc<dyn MultiCurveHelper>, MultiCurvePortfolioError> {
        self.validate_terms()
            .map_err(|message| MultiCurvePortfolioError::CurveCalibration { group, message })?;
        match self {
            Self::Deposit {
                curve_idx,
                start,
                end,
                day_counter,
            } => Ok(Arc::new(SingleCurveMultiAdapter::from_owned(
                *curve_idx,
                DepositInstrument::new(*start, *end, quote, day_counter.clone()),
            ))),
            Self::Fra {
                curve_idx,
                fixing_start,
                fixing_end,
                day_counter,
            } => Ok(Arc::new(SingleCurveMultiAdapter::from_owned(
                *curve_idx,
                FraInstrument {
                    fixing_start: *fixing_start,
                    fixing_end: *fixing_end,
                    quote,
                    day_counter: day_counter.clone(),
                },
            ))),
            Self::OisSwap {
                curve_idx,
                start,
                end,
                frequency,
                day_counter,
            } => Ok(Arc::new(SingleCurveMultiAdapter::from_owned(
                *curve_idx,
                OisSwapInstrument {
                    start: *start,
                    end: *end,
                    fixed_rate: quote,
                    frequency: *frequency,
                    day_counter: day_counter.clone(),
                },
            ))),
            Self::DiscountedIrs {
                proj_idx,
                disc_idx,
                pillar_curve_idx,
                start,
                end,
                fixed_frequency,
                fixed_day_counter,
                float_frequency,
                float_day_counter,
                curve_day_counter,
            } => {
                let mut h = DiscountedIrsMultiHelper::new(
                    *proj_idx,
                    *disc_idx,
                    IrsSwapInstrument {
                        start: *start,
                        end: *end,
                        fixed_rate: quote,
                        frequency: *fixed_frequency,
                        day_counter: fixed_day_counter.clone(),
                    },
                )
                .with_pillar_curve(*pillar_curve_idx);
                if let Some(ff) = *float_frequency {
                    let fdc = float_day_counter
                        .clone()
                        .unwrap_or_else(|| fixed_day_counter.clone());
                    h = h.with_float_leg(ff, fdc);
                } else if let Some(fdc) = float_day_counter.clone() {
                    h = h.with_float_leg(*fixed_frequency, fdc);
                }
                if let Some(cdc) = curve_day_counter.clone() {
                    h = h.with_curve_day_counter(cdc);
                }
                Ok(Arc::new(h))
            }
            Self::TenorBasis {
                pillar_curve_idx,
                curve_a,
                curve_b,
                disc_idx,
                start,
                end,
                freq_a,
                freq_b,
                day_counter_a,
                day_counter_b,
                curve_day_counter,
            } => Ok(Arc::new(
                TenorBasisMultiHelper::new(
                    *pillar_curve_idx,
                    *curve_a,
                    *curve_b,
                    *disc_idx,
                    *start,
                    *end,
                    *freq_a,
                    *freq_b,
                    quote,
                    curve_day_counter.clone(),
                )
                .with_leg_day_counters(day_counter_a.clone(), day_counter_b.clone()),
            )),
            Self::OvernightFuture { curve_idx, helper } => {
                let updated = helper
                    .clone()
                    .with_curve_index(*curve_idx)
                    .with_price_quote(quote)
                    .map_err(|e| MultiCurvePortfolioError::CurveCalibration {
                        group,
                        message: format!("overnight future helper quote error: {e}"),
                    })?;
                Ok(Arc::new(updated))
            }
            Self::XccyBasisFloat {
                pillar_curve_idx,
                proj_curve_idx,
                start,
                end,
                frequency,
                accrual_dc,
                curve_dc,
            } => Ok(Arc::new(XccyBasisFloatMultiHelper::new(
                *pillar_curve_idx,
                *proj_curve_idx,
                *start,
                *end,
                *frequency,
                quote,
                accrual_dc.clone(),
                curve_dc.clone(),
            ))),
            Self::Custom { builder, .. } => builder(quote)
                .map_err(|message| MultiCurvePortfolioError::CurveCalibration { group, message }),
        }
    }
}

fn same_convexity(a: OvernightFutureConvexity<f64>, b: OvernightFutureConvexity<f64>) -> bool {
    match (a, b) {
        (OvernightFutureConvexity::Constant(x), OvernightFutureConvexity::Constant(y)) => {
            same_f64(x, y)
        }
        (
            OvernightFutureConvexity::HullWhite {
                mean_reversion: a1,
                sigma: s1,
            },
            OvernightFutureConvexity::HullWhite {
                mean_reversion: a2,
                sigma: s2,
            },
        ) => same_f64(a1, a2) && same_f64(s1, s2),
        _ => false,
    }
}

pub(crate) fn same_overnight_future_template(
    a: &DatedOvernightFutureRateHelper,
    b: &DatedOvernightFutureRateHelper,
) -> bool {
    a.future() == b.future()
        && a.averaging() == b.averaging()
        && a.as_of() == b.as_of()
        && (Arc::ptr_eq(a.fixings(), b.fixings()) || a.fixings() == b.fixings())
        && a.fixing_policy() == b.fixing_policy()
        && a.today_fixing() == b.today_fixing()
        && a.curve_dc() == b.curve_dc()
        && same_convexity(a.convexity(), b.convexity())
}

fn same_instrument(a: &MultiCurveInstrument, b: &MultiCurveInstrument) -> bool {
    match (a, b) {
        (
            MultiCurveInstrument::Deposit {
                curve_idx: c1,
                start: s1,
                end: e1,
                day_counter: d1,
            },
            MultiCurveInstrument::Deposit {
                curve_idx: c2,
                start: s2,
                end: e2,
                day_counter: d2,
            },
        ) => c1 == c2 && s1 == s2 && e1 == e2 && d1 == d2,
        (
            MultiCurveInstrument::Fra {
                curve_idx: c1,
                fixing_start: s1,
                fixing_end: e1,
                day_counter: d1,
            },
            MultiCurveInstrument::Fra {
                curve_idx: c2,
                fixing_start: s2,
                fixing_end: e2,
                day_counter: d2,
            },
        ) => c1 == c2 && s1 == s2 && e1 == e2 && d1 == d2,
        (
            MultiCurveInstrument::OisSwap {
                curve_idx: c1,
                start: s1,
                end: e1,
                frequency: f1,
                day_counter: d1,
            },
            MultiCurveInstrument::OisSwap {
                curve_idx: c2,
                start: s2,
                end: e2,
                frequency: f2,
                day_counter: d2,
            },
        ) => c1 == c2 && s1 == s2 && e1 == e2 && f1 == f2 && d1 == d2,
        (
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: p1,
                disc_idx: dc1,
                pillar_curve_idx: pc1,
                start: s1,
                end: e1,
                fixed_frequency: ff1,
                fixed_day_counter: fdc1,
                float_frequency: flf1,
                float_day_counter: fldc1,
                curve_day_counter: cdc1,
            },
            MultiCurveInstrument::DiscountedIrs {
                proj_idx: p2,
                disc_idx: dc2,
                pillar_curve_idx: pc2,
                start: s2,
                end: e2,
                fixed_frequency: ff2,
                fixed_day_counter: fdc2,
                float_frequency: flf2,
                float_day_counter: fldc2,
                curve_day_counter: cdc2,
            },
        ) => {
            p1 == p2
                && dc1 == dc2
                && pc1 == pc2
                && s1 == s2
                && e1 == e2
                && ff1 == ff2
                && fdc1 == fdc2
                && flf1 == flf2
                && fldc1 == fldc2
                && cdc1 == cdc2
        }
        (
            MultiCurveInstrument::TenorBasis {
                pillar_curve_idx: pc1,
                curve_a: ca1,
                curve_b: cb1,
                disc_idx: d1,
                start: s1,
                end: e1,
                freq_a: fa1,
                freq_b: fb1,
                day_counter_a: dca1,
                day_counter_b: dcb1,
                curve_day_counter: cdc1,
            },
            MultiCurveInstrument::TenorBasis {
                pillar_curve_idx: pc2,
                curve_a: ca2,
                curve_b: cb2,
                disc_idx: d2,
                start: s2,
                end: e2,
                freq_a: fa2,
                freq_b: fb2,
                day_counter_a: dca2,
                day_counter_b: dcb2,
                curve_day_counter: cdc2,
            },
        ) => {
            pc1 == pc2
                && ca1 == ca2
                && cb1 == cb2
                && d1 == d2
                && s1 == s2
                && e1 == e2
                && fa1 == fa2
                && fb1 == fb2
                && dca1 == dca2
                && dcb1 == dcb2
                && cdc1 == cdc2
        }
        (
            MultiCurveInstrument::OvernightFuture {
                curve_idx: c1,
                helper: h1,
            },
            MultiCurveInstrument::OvernightFuture {
                curve_idx: c2,
                helper: h2,
            },
        ) => c1 == c2 && same_overnight_future_template(h1, h2),
        (
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: pc1,
                proj_curve_idx: p1,
                start: s1,
                end: e1,
                frequency: f1,
                accrual_dc: a1,
                curve_dc: cd1,
            },
            MultiCurveInstrument::XccyBasisFloat {
                pillar_curve_idx: pc2,
                proj_curve_idx: p2,
                start: s2,
                end: e2,
                frequency: f2,
                accrual_dc: a2,
                curve_dc: cd2,
            },
        ) => pc1 == pc2 && p1 == p2 && s1 == s2 && e1 == e2 && f1 == f2 && a1 == a2 && cd1 == cd2,
        (
            MultiCurveInstrument::Custom {
                tag: t1,
                builder: b1,
            },
            MultiCurveInstrument::Custom {
                tag: t2,
                builder: b2,
            },
        ) => t1 == t2 && Arc::ptr_eq(b1, b2),
        _ => false,
    }
}

fn same_bootstrap_options(a: &GlobalBootstrapOptions, b: &GlobalBootstrapOptions) -> bool {
    same_f64(a.accuracy, b.accuracy)
        && a.max_iterations == b.max_iterations
        && same_f64(a.armijo_c1, b.armijo_c1)
        && same_f64_slice(&a.instrument_weights, &b.instrument_weights)
        && a.additional_pillar_times.len() == b.additional_pillar_times.len()
        && a.additional_pillar_times
            .iter()
            .zip(&b.additional_pillar_times)
            .all(|(x, y)| same_f64_slice(x, y))
        && same_f64(a.forward_smoothness_weight, b.forward_smoothness_weight)
        && match (&a.initial_log_discounts, &b.initial_log_discounts) {
            (None, None) => true,
            (Some(x), Some(y)) => same_f64_slice(x, y),
            _ => false,
        }
        && a.allow_least_squares == b.allow_least_squares
}

/// Calibration specification for one independent simultaneous/cyclic [`MultiCurveSystem`]
/// group inside a [`MultiCurveMarketSnapshot`].
#[derive(Clone, Debug)]
pub struct MultiCurveGroupSpec {
    pub name: String,
    pub num_curves: usize,
    /// Optional per-curve reference dates; when empty, `snapshot.ref_date` is used for all curves.
    pub reference_dates: Vec<Date>,
    pub instruments: Vec<MultiCurveInstrument>,
    pub quotes: Vec<f64>,
    pub options: GlobalBootstrapOptions,
}

impl MultiCurveGroupSpec {
    pub fn new(name: impl Into<String>, num_curves: usize) -> Self {
        Self {
            name: name.into(),
            num_curves,
            reference_dates: Vec::new(),
            instruments: Vec::new(),
            quotes: Vec::new(),
            options: GlobalBootstrapOptions::default(),
        }
    }

    pub fn with_instrument(mut self, instrument: MultiCurveInstrument, quote: f64) -> Self {
        self.instruments.push(instrument);
        self.quotes.push(quote);
        self
    }

    pub fn with_options(mut self, options: GlobalBootstrapOptions) -> Self {
        self.options = options;
        self
    }

    pub fn with_reference_dates(mut self, reference_dates: Vec<Date>) -> Self {
        self.reference_dates = reference_dates;
        self
    }

    fn same_effective_ref_dates(&self, ref_a: Date, other: &Self, ref_b: Date) -> bool {
        if self.num_curves != other.num_curves {
            return false;
        }
        let get_ref = |spec: &Self, default_ref: Date, idx: usize| {
            if spec.reference_dates.is_empty() {
                default_ref
            } else {
                spec.reference_dates[idx]
            }
        };
        if (!self.reference_dates.is_empty() && self.reference_dates.len() != self.num_curves)
            || (!other.reference_dates.is_empty()
                && other.reference_dates.len() != other.num_curves)
        {
            return self.reference_dates == other.reference_dates && ref_a == ref_b;
        }
        (0..self.num_curves).all(|i| get_ref(self, ref_a, i) == get_ref(other, ref_b, i))
    }

    fn calibrate(
        &self,
        default_ref_date: Date,
        group_idx: usize,
    ) -> Result<CachedCurveGroup, MultiCurvePortfolioError> {
        if self.num_curves == 0 {
            return Err(MultiCurvePortfolioError::CurveCalibration {
                group: group_idx,
                message: "curve group must contain at least one curve".into(),
            });
        }
        if self.instruments.is_empty() || self.instruments.len() != self.quotes.len() {
            return Err(MultiCurvePortfolioError::CurveCalibration {
                group: group_idx,
                message: "instruments and quotes must be non-empty and equal length".into(),
            });
        }
        if self.quotes.iter().any(|q| !q.is_finite()) {
            return Err(MultiCurvePortfolioError::CurveCalibration {
                group: group_idx,
                message: "curve quotes must be finite".into(),
            });
        }
        if !self.reference_dates.is_empty() && self.reference_dates.len() != self.num_curves {
            return Err(MultiCurvePortfolioError::CurveCalibration {
                group: group_idx,
                message: "reference_dates length must be 0 or equal to num_curves".into(),
            });
        }

        let mut helpers = Vec::with_capacity(self.instruments.len());
        for (inst, &q) in self.instruments.iter().zip(&self.quotes) {
            helpers.push(inst.instantiate(q, group_idx)?);
        }

        let system = if self.reference_dates.is_empty() {
            MultiCurveSystem::from_helpers_with_options(
                default_ref_date,
                self.num_curves,
                &helpers,
                &self.options,
            )
        } else {
            MultiCurveSystem::from_helpers_with_reference_dates(
                &self.reference_dates,
                &helpers,
                &self.options,
            )
        }
        .map_err(|e| MultiCurvePortfolioError::CurveCalibration {
            group: group_idx,
            message: e.to_string(),
        })?;

        let jacobian = if system.is_exact_square {
            system.try_jacobian_dtheta_dq().map_err(|e| {
                MultiCurvePortfolioError::CurveCalibration {
                    group: group_idx,
                    message: e.to_string(),
                }
            })?
        } else {
            system.jacobian_dtheta_dq()
        };
        if jacobian.iter().any(|x| !x.is_finite()) {
            return Err(MultiCurvePortfolioError::CurveCalibration {
                group: group_idx,
                message: "non-finite calibrated curve Jacobian".into(),
            });
        }

        Ok(CachedCurveGroup { system, jacobian })
    }
}

fn same_group_spec(
    ref_a: Date,
    a: &MultiCurveGroupSpec,
    ref_b: Date,
    b: &MultiCurveGroupSpec,
) -> bool {
    a.same_effective_ref_dates(ref_a, b, ref_b)
        && same_f64_slice(&a.quotes, &b.quotes)
        && a.instruments.len() == b.instruments.len()
        && a.instruments
            .iter()
            .zip(&b.instruments)
            .all(|(x, y)| same_instrument(x, y))
        && same_bootstrap_options(&a.options, &b.options)
}

/// Bit-canonical multi-currency market snapshot driving [`MultiCurvePortfolioDag`].
#[derive(Clone, Debug)]
pub struct MultiCurveMarketSnapshot {
    pub ref_date: Date,
    pub curve_groups: Vec<MultiCurveGroupSpec>,
    /// Live FX spot quotes (domestic currency units per 1 unit of foreign currency).
    pub fx_spots: Vec<f64>,
    /// Piecewise-constant/flat LGM1F instantaneous rate volatility parameters `alpha`.
    pub ir_lgm_alphas: Vec<f64>,
    /// LGM1F mean-reversion parameters `kappa` (must match `ir_lgm_alphas.len()`).
    pub ir_lgm_reversions: Vec<f64>,
    /// Black-Scholes FX log-spot volatilities.
    pub fx_vols: Vec<f64>,
    /// Cross-asset instantaneous Brownian correlations in `[-1, 1]`.
    pub correlations: Vec<f64>,
    /// Equity spot prices.
    pub eq_spots: Vec<f64>,
    /// Equity Black-Scholes volatilities (must match `eq_spots.len()`).
    pub eq_vols: Vec<f64>,
}

/// Contiguous risk-factor index map for `quote_deltas` and `quote_hessian`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RiskFactorLayout {
    /// `group_quote_offsets[g]..group_quote_offsets[g + 1]` spans curve group `g`'s quotes.
    pub group_quote_offsets: Vec<usize>,
    pub total_curve_quotes: usize,
    pub fx_spot_offset: usize,
    pub num_fx_spots: usize,
    pub eq_spot_offset: usize,
    pub num_eq_spots: usize,
    pub ir_lgm_alpha_offset: usize,
    pub num_ir_lgm: usize,
    pub fx_vol_offset: usize,
    pub num_fx_vols: usize,
    pub eq_vol_offset: usize,
    pub num_eq_vols: usize,
    pub correlation_offset: usize,
    pub num_correlations: usize,
    pub total_factors: usize,
}

impl RiskFactorLayout {
    #[inline]
    pub fn curve_quote_range(&self, group_idx: usize) -> Range<usize> {
        self.group_quote_offsets[group_idx]..self.group_quote_offsets[group_idx + 1]
    }

    #[inline]
    pub fn curve_quote_index(&self, group_idx: usize, quote_idx: usize) -> usize {
        self.group_quote_offsets[group_idx] + quote_idx
    }

    #[inline]
    pub fn fx_spot_index(&self, fx_idx: usize) -> usize {
        self.fx_spot_offset + fx_idx
    }

    #[inline]
    pub fn eq_spot_index(&self, eq_idx: usize) -> usize {
        self.eq_spot_offset + eq_idx
    }

    #[inline]
    pub fn ir_lgm_alpha_index(&self, lgm_idx: usize) -> usize {
        self.ir_lgm_alpha_offset + lgm_idx
    }

    #[inline]
    pub fn fx_vol_index(&self, fx_vol_idx: usize) -> usize {
        self.fx_vol_offset + fx_vol_idx
    }

    #[inline]
    pub fn eq_vol_index(&self, eq_vol_idx: usize) -> usize {
        self.eq_vol_offset + eq_vol_idx
    }

    #[inline]
    pub fn correlation_index(&self, corr_idx: usize) -> usize {
        self.correlation_offset + corr_idx
    }
}

impl MultiCurveMarketSnapshot {
    /// Compute the deterministic risk-factor index map for this snapshot.
    pub fn risk_factor_layout(&self) -> RiskFactorLayout {
        let mut group_quote_offsets = Vec::with_capacity(self.curve_groups.len() + 1);
        let mut cursor = 0usize;
        group_quote_offsets.push(0);
        for g in &self.curve_groups {
            cursor += g.quotes.len();
            group_quote_offsets.push(cursor);
        }
        let total_curve_quotes = cursor;
        let fx_spot_offset = cursor;
        let num_fx_spots = self.fx_spots.len();
        cursor += num_fx_spots;
        let eq_spot_offset = cursor;
        let num_eq_spots = self.eq_spots.len();
        cursor += num_eq_spots;
        let ir_lgm_alpha_offset = cursor;
        let num_ir_lgm = self.ir_lgm_alphas.len();
        cursor += num_ir_lgm;
        let fx_vol_offset = cursor;
        let num_fx_vols = self.fx_vols.len();
        cursor += num_fx_vols;
        let eq_vol_offset = cursor;
        let num_eq_vols = self.eq_vols.len();
        cursor += num_eq_vols;
        let correlation_offset = cursor;
        let num_correlations = self.correlations.len();
        cursor += num_correlations;
        RiskFactorLayout {
            group_quote_offsets,
            total_curve_quotes,
            fx_spot_offset,
            num_fx_spots,
            eq_spot_offset,
            num_eq_spots,
            ir_lgm_alpha_offset,
            num_ir_lgm,
            fx_vol_offset,
            num_fx_vols,
            eq_vol_offset,
            num_eq_vols,
            correlation_offset,
            num_correlations,
            total_factors: cursor,
        }
    }

    /// Allocation-free bit-canonical comparison of curve group `group_idx`.
    pub fn same_curve_group(&self, other: &Self, group_idx: usize) -> bool {
        match (
            self.curve_groups.get(group_idx),
            other.curve_groups.get(group_idx),
        ) {
            (Some(a), Some(b)) => same_group_spec(self.ref_date, a, other.ref_date, b),
            _ => false,
        }
    }

    /// Allocation-free bit-canonical comparison across the entire market snapshot.
    pub fn same_snapshot(&self, other: &Self) -> bool {
        self.ref_date == other.ref_date
            && self.curve_groups.len() == other.curve_groups.len()
            && self
                .curve_groups
                .iter()
                .zip(&other.curve_groups)
                .all(|(a, b)| same_group_spec(self.ref_date, a, other.ref_date, b))
            && same_f64_slice(&self.fx_spots, &other.fx_spots)
            && same_f64_slice(&self.ir_lgm_alphas, &other.ir_lgm_alphas)
            && same_f64_slice(&self.ir_lgm_reversions, &other.ir_lgm_reversions)
            && same_f64_slice(&self.fx_vols, &other.fx_vols)
            && same_f64_slice(&self.correlations, &other.correlations)
            && same_f64_slice(&self.eq_spots, &other.eq_spots)
            && same_f64_slice(&self.eq_vols, &other.eq_vols)
    }

    /// Validate domain constraints on all quotes, spots, volatilities, and correlations.
    pub fn validate(&self) -> Result<(), MultiCurvePortfolioError> {
        if self.curve_groups.is_empty() {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "snapshot must contain at least one curve group".into(),
            ));
        }
        for (g_idx, g) in self.curve_groups.iter().enumerate() {
            if g.num_curves == 0 {
                return Err(MultiCurvePortfolioError::InvalidMarket(format!(
                    "curve group {g_idx} has zero curves"
                )));
            }
            if !g.reference_dates.is_empty() && g.reference_dates.len() != g.num_curves {
                return Err(MultiCurvePortfolioError::InvalidMarket(format!(
                    "curve group {g_idx} reference_dates length must be 0 or equal to num_curves"
                )));
            }
            if g.instruments.is_empty() || g.instruments.len() != g.quotes.len() {
                return Err(MultiCurvePortfolioError::InvalidMarket(format!(
                    "curve group {g_idx} instruments/quotes length mismatch or empty"
                )));
            }
            if g.quotes.iter().any(|q| !q.is_finite()) {
                return Err(MultiCurvePortfolioError::InvalidMarket(format!(
                    "curve group {g_idx} contains non-finite quote"
                )));
            }
            for (inst_idx, inst) in g.instruments.iter().enumerate() {
                if let Err(msg) = inst.validate_terms() {
                    return Err(MultiCurvePortfolioError::InvalidMarket(format!(
                        "curve group {g_idx} instrument {inst_idx}: {msg}"
                    )));
                }
            }
        }
        if self.fx_spots.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "fx_spots must be finite and strictly positive".into(),
            ));
        }
        if self.ir_lgm_alphas.len() != self.ir_lgm_reversions.len() {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "ir_lgm_alphas and ir_lgm_reversions must have equal length".into(),
            ));
        }
        if self
            .ir_lgm_alphas
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "ir_lgm_alphas must be finite and non-negative".into(),
            ));
        }
        if self.ir_lgm_reversions.iter().any(|x| !x.is_finite()) {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "ir_lgm_reversions must be finite".into(),
            ));
        }
        if self.fx_vols.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "fx_vols must be finite and non-negative".into(),
            ));
        }
        if self
            .correlations
            .iter()
            .any(|x| !x.is_finite() || x.abs() > 1.0)
        {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "correlations must be finite and in [-1, 1]".into(),
            ));
        }
        if self.eq_spots.len() != self.eq_vols.len() {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "eq_spots and eq_vols must have equal length".into(),
            ));
        }
        if self.eq_spots.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "eq_spots must be finite and strictly positive".into(),
            ));
        }
        if self.eq_vols.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(MultiCurvePortfolioError::InvalidMarket(
                "eq_vols must be finite and non-negative".into(),
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Multi-Currency Trade Specifications & Dependency Masks
// ============================================================================

/// Coupon structure for one leg of a [`MultiCurveTrade::ConstNotionalXccyFixedFloat`].
#[derive(Clone, Debug, PartialEq)]
pub enum XccyLegKind {
    Fixed { fixed_rate: f64 },
    Floating { proj_curve_idx: usize, spread: f64 },
}

/// Full contractual leg specification for [`MultiCurveTrade::ConstNotionalXccyFixedFloat`].
#[derive(Clone, Debug, PartialEq)]
pub struct XccyLegSpec {
    pub curve_group: usize,
    pub disc_curve_idx: usize,
    pub notional: f64,
    pub kind: XccyLegKind,
    pub frequency: Frequency,
    pub accrual_dc: DayCounter,
    pub curve_dc: DayCounter,
    /// When `true`, exchanges `-notional * P(start)` at `start` and `+notional * P(end)` at `end`.
    pub exchange_notionals: bool,
}

/// Scenario generator driving a [`MultiCurveTrade::SavineDslNote`].
#[derive(Clone, Debug, PartialEq)]
pub enum DslScenarioSpec {
    /// Antithetic Philox multi-asset GBM Monte Carlo over `snapshot.eq_spots` and `snapshot.eq_vols`.
    GbmMonteCarlo {
        n_paths: usize,
        seed: u64,
        /// Per-asset index into `snapshot.eq_spots` / `snapshot.eq_vols`.
        eq_indices: Vec<usize>,
        /// Per-asset currency index (`0..compiled.num_currencies`) supplying the drift curve.
        asset_currencies: Vec<usize>,
        /// Optional continuous dividend yields per asset (empty defaults to `0.0`).
        dividend_yields: Vec<f64>,
    },
    /// Deterministic weighted scenario table `(weight, multipliers_event_major)` where each
    /// path spot equals `snapshot.eq_spots[eq_indices[a]] * multiplier`.
    DeterministicScenarios {
        eq_indices: Vec<usize>,
        scenarios: Vec<(f64, Vec<f64>)>,
    },
}

/// Exact per-trade bitmask over market risk domains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TradeDependencyMask {
    pub curve_groups_mask: u64,
    pub fx_indices_mask: u64,
    pub eq_indices_mask: u64,
    pub vol_mask: u64,
}

/// Multi-currency derivative trade valued in domestic reporting currency.
#[derive(Clone, Debug)]
pub enum MultiCurveTrade {
    /// Single-currency OIS or multi-curve IRS projecting floating coupons on `proj_curve_idx`
    /// and discounting on `disc_curve_idx`; converted via `fx_spots[fx_idx]` when foreign.
    MultiCurveIrsSwap {
        id: usize,
        curve_group: usize,
        disc_curve_idx: usize,
        proj_curve_idx: usize,
        fx_index: Option<usize>,
        notional: f64,
        fixed_rate: f64,
        start: Date,
        end: Date,
        fixed_frequency: Frequency,
        float_frequency: Frequency,
        fixed_dc: DayCounter,
        float_dc: DayCounter,
        curve_dc: DayCounter,
        swap_type: SwapType,
    },
    /// Constant-notional cross-currency fixed-vs-floating (or basis) swap valued over
    /// domestic and foreign multi-curve groups plus FX spot.
    ConstNotionalXccyFixedFloat {
        id: usize,
        domestic_leg: XccyLegSpec,
        foreign_leg: XccyLegSpec,
        fx_index: usize,
        start: Date,
        end: Date,
        /// `true` receives foreign leg and pays domestic leg; `false` receives domestic and pays foreign.
        receive_foreign: bool,
    },
    /// Outright FX forward exchanging `foreign_notional` against `foreign_notional * strike_rate`
    /// domestic units at `maturity_date`.
    FxForward {
        id: usize,
        dom_curve_group: usize,
        dom_disc_curve_idx: usize,
        for_curve_group: usize,
        for_disc_curve_idx: usize,
        fx_index: usize,
        foreign_notional: f64,
        strike_rate: f64,
        maturity_date: Date,
        curve_dc: DayCounter,
        long_foreign: bool,
    },
    /// European FX option priced analytically via [`AnalyticCcLgmFxOptionEngine`] under
    /// coupled domestic & foreign `IrLgm1fParametrization` and `FxBsComponent`.
    CcLgmFxOption {
        id: usize,
        dom_curve_group: usize,
        dom_disc_curve_idx: usize,
        for_curve_group: usize,
        for_disc_curve_idx: usize,
        fx_index: usize,
        dom_lgm_idx: usize,
        for_lgm_idx: usize,
        fx_vol_idx: usize,
        corr_dom_for_idx: usize,
        corr_dom_fx_idx: usize,
        corr_for_fx_idx: usize,
        notional: f64,
        strike: f64,
        expiry: f64,
        is_call: bool,
    },
    /// Compiled Savine DSL structured note evaluated with smooth fuzzy AD over
    /// multi-asset, multi-currency scenarios.
    SavineDslNote {
        id: usize,
        compiled: CompiledDslProgram,
        /// `(curve_group, disc_curve_idx)` for each script currency `0..compiled.num_currencies`.
        currency_curves: Vec<(usize, usize)>,
        /// `None` for domestic currency `0`; `Some(fx_idx)` for foreign currencies `c >= 1`.
        currency_fx_indices: Vec<Option<usize>>,
        /// Optional explicit discount-rate horizon (defaults to max event/payment time).
        horizon_override: Option<f64>,
        notional: f64,
        scenario: DslScenarioSpec,
    },
}

impl MultiCurveTrade {
    /// Construct a domestic OIS swap projecting and discounting on Group 0, Curve 0.
    #[allow(clippy::too_many_arguments)]
    pub fn domestic_ois_swap(
        id: usize,
        notional: f64,
        fixed_rate: f64,
        start: Date,
        end: Date,
        frequency: Frequency,
        day_counter: DayCounter,
        swap_type: SwapType,
    ) -> Self {
        Self::MultiCurveIrsSwap {
            id,
            curve_group: 0,
            disc_curve_idx: 0,
            proj_curve_idx: 0,
            fx_index: None,
            notional,
            fixed_rate,
            start,
            end,
            fixed_frequency: frequency,
            float_frequency: frequency,
            fixed_dc: day_counter.clone(),
            float_dc: day_counter.clone(),
            curve_dc: day_counter,
            swap_type,
        }
    }

    #[inline]
    pub fn id(&self) -> usize {
        match self {
            Self::MultiCurveIrsSwap { id, .. }
            | Self::ConstNotionalXccyFixedFloat { id, .. }
            | Self::FxForward { id, .. }
            | Self::CcLgmFxOption { id, .. }
            | Self::SavineDslNote { id, .. } => *id,
        }
    }

    /// Compute the exact market-domain dependency mask for this trade under `snapshot`.
    pub fn dependency_mask(&self, snapshot: &MultiCurveMarketSnapshot) -> TradeDependencyMask {
        let active = TradeActiveInputs::from_trade(self);
        active.dependency_mask(snapshot)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct TradeActiveInputs {
    curve_groups: Vec<usize>,
    fx_indices: Vec<usize>,
    eq_indices: Vec<usize>,
    ir_lgm_indices: Vec<usize>,
    fx_vol_indices: Vec<usize>,
    eq_vol_indices: Vec<usize>,
    corr_indices: Vec<usize>,
}

impl TradeActiveInputs {
    fn from_trade(trade: &MultiCurveTrade) -> Self {
        let mut active = Self::default();
        match trade {
            MultiCurveTrade::MultiCurveIrsSwap {
                curve_group,
                fx_index,
                ..
            } => {
                push_unique_sorted(&mut active.curve_groups, *curve_group);
                if let Some(fx) = *fx_index {
                    push_unique_sorted(&mut active.fx_indices, fx);
                }
            }
            MultiCurveTrade::ConstNotionalXccyFixedFloat {
                domestic_leg,
                foreign_leg,
                fx_index,
                ..
            } => {
                push_unique_sorted(&mut active.curve_groups, domestic_leg.curve_group);
                push_unique_sorted(&mut active.curve_groups, foreign_leg.curve_group);
                push_unique_sorted(&mut active.fx_indices, *fx_index);
            }
            MultiCurveTrade::FxForward {
                dom_curve_group,
                for_curve_group,
                fx_index,
                ..
            } => {
                push_unique_sorted(&mut active.curve_groups, *dom_curve_group);
                push_unique_sorted(&mut active.curve_groups, *for_curve_group);
                push_unique_sorted(&mut active.fx_indices, *fx_index);
            }
            MultiCurveTrade::CcLgmFxOption {
                dom_curve_group,
                for_curve_group,
                fx_index,
                dom_lgm_idx,
                for_lgm_idx,
                fx_vol_idx,
                corr_dom_for_idx,
                corr_dom_fx_idx,
                corr_for_fx_idx,
                ..
            } => {
                push_unique_sorted(&mut active.curve_groups, *dom_curve_group);
                push_unique_sorted(&mut active.curve_groups, *for_curve_group);
                push_unique_sorted(&mut active.fx_indices, *fx_index);
                push_unique_sorted(&mut active.ir_lgm_indices, *dom_lgm_idx);
                push_unique_sorted(&mut active.ir_lgm_indices, *for_lgm_idx);
                push_unique_sorted(&mut active.fx_vol_indices, *fx_vol_idx);
                push_unique_sorted(&mut active.corr_indices, *corr_dom_for_idx);
                push_unique_sorted(&mut active.corr_indices, *corr_dom_fx_idx);
                push_unique_sorted(&mut active.corr_indices, *corr_for_fx_idx);
            }
            MultiCurveTrade::SavineDslNote {
                currency_curves,
                currency_fx_indices,
                scenario,
                ..
            } => {
                for &(g, _) in currency_curves {
                    push_unique_sorted(&mut active.curve_groups, g);
                }
                for fx in currency_fx_indices.iter().flatten() {
                    push_unique_sorted(&mut active.fx_indices, *fx);
                }
                match scenario {
                    DslScenarioSpec::GbmMonteCarlo { eq_indices, .. } => {
                        for &eq in eq_indices {
                            push_unique_sorted(&mut active.eq_indices, eq);
                            push_unique_sorted(&mut active.eq_vol_indices, eq);
                        }
                    }
                    DslScenarioSpec::DeterministicScenarios { eq_indices, .. } => {
                        for &eq in eq_indices {
                            push_unique_sorted(&mut active.eq_indices, eq);
                        }
                    }
                }
            }
        }
        active
    }

    fn dependency_mask(&self, snapshot: &MultiCurveMarketSnapshot) -> TradeDependencyMask {
        let mut mask = TradeDependencyMask::default();
        for &g in &self.curve_groups {
            set_mask_bit(&mut mask.curve_groups_mask, g);
        }
        for &fx in &self.fx_indices {
            set_mask_bit(&mut mask.fx_indices_mask, fx);
        }
        for &eq in &self.eq_indices {
            set_mask_bit(&mut mask.eq_indices_mask, eq);
        }
        let n_lgm = snapshot.ir_lgm_alphas.len();
        let n_fv = snapshot.fx_vols.len();
        let n_ev = snapshot.eq_vols.len();
        for &i in &self.ir_lgm_indices {
            set_mask_bit(&mut mask.vol_mask, i);
        }
        for &i in &self.fx_vol_indices {
            set_mask_bit(&mut mask.vol_mask, n_lgm + i);
        }
        for &i in &self.eq_vol_indices {
            set_mask_bit(&mut mask.vol_mask, n_lgm + n_fv + i);
        }
        for &i in &self.corr_indices {
            set_mask_bit(&mut mask.vol_mask, n_lgm + n_fv + n_ev + i);
        }
        mask
    }

    fn direct_count(&self) -> usize {
        self.fx_indices.len()
            + self.eq_indices.len()
            + self.ir_lgm_indices.len()
            + self.fx_vol_indices.len()
            + self.eq_vol_indices.len()
            + self.corr_indices.len()
    }
}

// ============================================================================
// Allocation-Free Bit-Canonical Trade & Dependency Comparisons
// ============================================================================

fn same_xccy_leg_kind(a: &XccyLegKind, b: &XccyLegKind) -> bool {
    match (a, b) {
        (XccyLegKind::Fixed { fixed_rate: r1 }, XccyLegKind::Fixed { fixed_rate: r2 }) => {
            same_f64(*r1, *r2)
        }
        (
            XccyLegKind::Floating {
                proj_curve_idx: p1,
                spread: s1,
            },
            XccyLegKind::Floating {
                proj_curve_idx: p2,
                spread: s2,
            },
        ) => p1 == p2 && same_f64(*s1, *s2),
        _ => false,
    }
}

fn same_xccy_leg(a: &XccyLegSpec, b: &XccyLegSpec) -> bool {
    a.curve_group == b.curve_group
        && a.disc_curve_idx == b.disc_curve_idx
        && same_f64(a.notional, b.notional)
        && same_xccy_leg_kind(&a.kind, &b.kind)
        && a.frequency == b.frequency
        && a.accrual_dc == b.accrual_dc
        && a.curve_dc == b.curve_dc
        && a.exchange_notionals == b.exchange_notionals
}

fn same_dsl_expr(a: &DslExpr, b: &DslExpr) -> bool {
    match (a, b) {
        (DslExpr::Const(x), DslExpr::Const(y)) => same_f64(*x, *y),
        (DslExpr::Var(x), DslExpr::Var(y)) | (DslExpr::Spot(x), DslExpr::Spot(y)) => x == y,
        (
            DslExpr::Fixing {
                asset: a1,
                fixing: f1,
            },
            DslExpr::Fixing {
                asset: a2,
                fixing: f2,
            },
        ) => a1 == a2 && f1 == f2,
        (
            DslExpr::Hist {
                asset: a1,
                time: t1,
                value: v1,
            },
            DslExpr::Hist {
                asset: a2,
                time: t2,
                value: v2,
            },
        ) => a1 == a2 && same_f64(*t1, *t2) && same_f64(*v1, *v2),
        (DslExpr::Neg(x), DslExpr::Neg(y)) => same_dsl_expr(x, y),
        (DslExpr::Add(a1, b1), DslExpr::Add(a2, b2))
        | (DslExpr::Sub(a1, b1), DslExpr::Sub(a2, b2))
        | (DslExpr::Mul(a1, b1), DslExpr::Mul(a2, b2))
        | (DslExpr::Div(a1, b1), DslExpr::Div(a2, b2))
        | (DslExpr::Min(a1, b1), DslExpr::Min(a2, b2))
        | (DslExpr::Max(a1, b1), DslExpr::Max(a2, b2)) => {
            same_dsl_expr(a1, a2) && same_dsl_expr(b1, b2)
        }
        (
            DslExpr::SmoothStep {
                x: x1,
                threshold: t1,
                half_width: h1,
            },
            DslExpr::SmoothStep {
                x: x2,
                threshold: t2,
                half_width: h2,
            },
        ) => same_dsl_expr(x1, x2) && same_dsl_expr(t1, t2) && same_f64(*h1, *h2),
        (
            DslExpr::Barrier {
                x: x1,
                threshold: t1,
                half_width: h1,
            },
            DslExpr::Barrier {
                x: x2,
                threshold: t2,
                half_width: h2,
            },
        ) => same_dsl_expr(x1, x2) && same_f64(*t1, *t2) && same_f64(*h1, *h2),
        _ => false,
    }
}

fn same_dsl_cond(a: &DslCond, b: &DslCond) -> bool {
    match (a, b) {
        (
            DslCond::Compare {
                lhs: l1,
                op: o1,
                rhs: r1,
            },
            DslCond::Compare {
                lhs: l2,
                op: o2,
                rhs: r2,
            },
        ) => o1 == o2 && same_dsl_expr(l1, l2) && same_dsl_expr(r1, r2),
        (DslCond::And(a1, b1), DslCond::And(a2, b2))
        | (DslCond::Or(a1, b1), DslCond::Or(a2, b2)) => {
            same_dsl_cond(a1, a2) && same_dsl_cond(b1, b2)
        }
        (DslCond::Not(x), DslCond::Not(y)) => same_dsl_cond(x, y),
        _ => false,
    }
}

fn same_dsl_stmt(a: &DslStmt, b: &DslStmt) -> bool {
    match (a, b) {
        (DslStmt::Assign { var: v1, expr: e1 }, DslStmt::Assign { var: v2, expr: e2 }) => {
            v1 == v2 && same_dsl_expr(e1, e2)
        }
        (
            DslStmt::If {
                cond: c1,
                then_body: t1,
                else_body: e1,
            },
            DslStmt::If {
                cond: c2,
                then_body: t2,
                else_body: e2,
            },
        ) => {
            same_dsl_cond(c1, c2)
                && t1.len() == t2.len()
                && t1.iter().zip(t2).all(|(x, y)| same_dsl_stmt(x, y))
                && e1.len() == e2.len()
                && e1.iter().zip(e2).all(|(x, y)| same_dsl_stmt(x, y))
        }
        (
            DslStmt::Pay {
                amount: a1,
                currency_index: c1,
                discount_time: d1,
            },
            DslStmt::Pay {
                amount: a2,
                currency_index: c2,
                discount_time: d2,
            },
        ) => c1 == c2 && same_f64(*d1, *d2) && same_dsl_expr(a1, a2),
        (
            DslStmt::Autocall {
                spot_expr: s1,
                barrier: b1,
                half_width: h1,
                redemption: r1,
                discount_time: d1,
            },
            DslStmt::Autocall {
                spot_expr: s2,
                barrier: b2,
                half_width: h2,
                redemption: r2,
                discount_time: d2,
            },
        ) => {
            same_f64(*b1, *b2)
                && same_f64(*h1, *h2)
                && same_f64(*d1, *d2)
                && same_dsl_expr(s1, s2)
                && same_dsl_expr(r1, r2)
        }
        _ => false,
    }
}

fn same_script_program(a: &ScriptDslProgram, b: &ScriptDslProgram) -> bool {
    a.vars.len() == b.vars.len()
        && a.vars
            .iter()
            .zip(&b.vars)
            .all(|(x, y)| x.name == y.name && same_f64(x.initial_value, y.initial_value))
        && a.events.len() == b.events.len()
        && a.events.iter().zip(&b.events).all(|(x, y)| {
            same_f64(x.time, y.time)
                && x.statements.len() == y.statements.len()
                && x.statements
                    .iter()
                    .zip(&y.statements)
                    .all(|(s1, s2)| same_dsl_stmt(s1, s2))
        })
}

fn same_historical(a: &HistoricalFixings, b: &HistoricalFixings) -> bool {
    a.values.len() == b.values.len()
        && a.values
            .iter()
            .zip(&b.values)
            .all(|(x, y)| same_f64_slice(x, y))
}

fn same_compiled_dsl(a: &CompiledDslProgram, b: &CompiledDslProgram) -> bool {
    a.num_assets == b.num_assets
        && a.num_currencies == b.num_currencies
        && same_f64(a.half_width, b.half_width)
        && same_historical(&a.historical, &b.historical)
        && same_script_program(&a.program, &b.program)
}

fn same_scenario_spec(a: &DslScenarioSpec, b: &DslScenarioSpec) -> bool {
    match (a, b) {
        (
            DslScenarioSpec::GbmMonteCarlo {
                n_paths: n1,
                seed: s1,
                eq_indices: e1,
                asset_currencies: c1,
                dividend_yields: d1,
            },
            DslScenarioSpec::GbmMonteCarlo {
                n_paths: n2,
                seed: s2,
                eq_indices: e2,
                asset_currencies: c2,
                dividend_yields: d2,
            },
        ) => n1 == n2 && s1 == s2 && e1 == e2 && c1 == c2 && same_f64_slice(d1, d2),
        (
            DslScenarioSpec::DeterministicScenarios {
                eq_indices: e1,
                scenarios: sc1,
            },
            DslScenarioSpec::DeterministicScenarios {
                eq_indices: e2,
                scenarios: sc2,
            },
        ) => {
            e1 == e2
                && sc1.len() == sc2.len()
                && sc1
                    .iter()
                    .zip(sc2)
                    .all(|((w1, m1), (w2, m2))| same_f64(*w1, *w2) && same_f64_slice(m1, m2))
        }
        _ => false,
    }
}

fn same_trade(a: &MultiCurveTrade, b: &MultiCurveTrade) -> bool {
    match (a, b) {
        (
            MultiCurveTrade::MultiCurveIrsSwap {
                id: i1,
                curve_group: g1,
                disc_curve_idx: d1,
                proj_curve_idx: p1,
                fx_index: fx1,
                notional: n1,
                fixed_rate: r1,
                start: s1,
                end: e1,
                fixed_frequency: ff1,
                float_frequency: flf1,
                fixed_dc: fdc1,
                float_dc: fldc1,
                curve_dc: cdc1,
                swap_type: st1,
            },
            MultiCurveTrade::MultiCurveIrsSwap {
                id: i2,
                curve_group: g2,
                disc_curve_idx: d2,
                proj_curve_idx: p2,
                fx_index: fx2,
                notional: n2,
                fixed_rate: r2,
                start: s2,
                end: e2,
                fixed_frequency: ff2,
                float_frequency: flf2,
                fixed_dc: fdc2,
                float_dc: fldc2,
                curve_dc: cdc2,
                swap_type: st2,
            },
        ) => {
            i1 == i2
                && g1 == g2
                && d1 == d2
                && p1 == p2
                && fx1 == fx2
                && same_f64(*n1, *n2)
                && same_f64(*r1, *r2)
                && s1 == s2
                && e1 == e2
                && ff1 == ff2
                && flf1 == flf2
                && fdc1 == fdc2
                && fldc1 == fldc2
                && cdc1 == cdc2
                && st1 == st2
        }
        (
            MultiCurveTrade::ConstNotionalXccyFixedFloat {
                id: i1,
                domestic_leg: dl1,
                foreign_leg: fl1,
                fx_index: fx1,
                start: s1,
                end: e1,
                receive_foreign: rf1,
            },
            MultiCurveTrade::ConstNotionalXccyFixedFloat {
                id: i2,
                domestic_leg: dl2,
                foreign_leg: fl2,
                fx_index: fx2,
                start: s2,
                end: e2,
                receive_foreign: rf2,
            },
        ) => {
            i1 == i2
                && same_xccy_leg(dl1, dl2)
                && same_xccy_leg(fl1, fl2)
                && fx1 == fx2
                && s1 == s2
                && e1 == e2
                && rf1 == rf2
        }
        (
            MultiCurveTrade::FxForward {
                id: i1,
                dom_curve_group: dg1,
                dom_disc_curve_idx: dd1,
                for_curve_group: fg1,
                for_disc_curve_idx: fd1,
                fx_index: fx1,
                foreign_notional: fn1,
                strike_rate: k1,
                maturity_date: m1,
                curve_dc: dc1,
                long_foreign: lf1,
            },
            MultiCurveTrade::FxForward {
                id: i2,
                dom_curve_group: dg2,
                dom_disc_curve_idx: dd2,
                for_curve_group: fg2,
                for_disc_curve_idx: fd2,
                fx_index: fx2,
                foreign_notional: fn2,
                strike_rate: k2,
                maturity_date: m2,
                curve_dc: dc2,
                long_foreign: lf2,
            },
        ) => {
            i1 == i2
                && dg1 == dg2
                && dd1 == dd2
                && fg1 == fg2
                && fd1 == fd2
                && fx1 == fx2
                && same_f64(*fn1, *fn2)
                && same_f64(*k1, *k2)
                && m1 == m2
                && dc1 == dc2
                && lf1 == lf2
        }
        (
            MultiCurveTrade::CcLgmFxOption {
                id: i1,
                dom_curve_group: dg1,
                dom_disc_curve_idx: dd1,
                for_curve_group: fg1,
                for_disc_curve_idx: fd1,
                fx_index: fx1,
                dom_lgm_idx: dl1,
                for_lgm_idx: fl1,
                fx_vol_idx: fv1,
                corr_dom_for_idx: cdf1,
                corr_dom_fx_idx: cdx1,
                corr_for_fx_idx: cfx1,
                notional: n1,
                strike: k1,
                expiry: t1,
                is_call: c1,
            },
            MultiCurveTrade::CcLgmFxOption {
                id: i2,
                dom_curve_group: dg2,
                dom_disc_curve_idx: dd2,
                for_curve_group: fg2,
                for_disc_curve_idx: fd2,
                fx_index: fx2,
                dom_lgm_idx: dl2,
                for_lgm_idx: fl2,
                fx_vol_idx: fv2,
                corr_dom_for_idx: cdf2,
                corr_dom_fx_idx: cdx2,
                corr_for_fx_idx: cfx2,
                notional: n2,
                strike: k2,
                expiry: t2,
                is_call: c2,
            },
        ) => {
            i1 == i2
                && dg1 == dg2
                && dd1 == dd2
                && fg1 == fg2
                && fd1 == fd2
                && fx1 == fx2
                && dl1 == dl2
                && fl1 == fl2
                && fv1 == fv2
                && cdf1 == cdf2
                && cdx1 == cdx2
                && cfx1 == cfx2
                && same_f64(*n1, *n2)
                && same_f64(*k1, *k2)
                && same_f64(*t1, *t2)
                && c1 == c2
        }
        (
            MultiCurveTrade::SavineDslNote {
                id: i1,
                compiled: cp1,
                currency_curves: cc1,
                currency_fx_indices: fx1,
                horizon_override: h1,
                notional: n1,
                scenario: sc1,
            },
            MultiCurveTrade::SavineDslNote {
                id: i2,
                compiled: cp2,
                currency_curves: cc2,
                currency_fx_indices: fx2,
                horizon_override: h2,
                notional: n2,
                scenario: sc2,
            },
        ) => {
            i1 == i2
                && same_compiled_dsl(cp1, cp2)
                && cc1 == cc2
                && fx1 == fx2
                && same_opt_f64(*h1, *h2)
                && same_f64(*n1, *n2)
                && same_scenario_spec(sc1, sc2)
        }
        _ => false,
    }
}

/// Allocation-free bit-canonical dependency check between two market snapshots for a single trade.
fn same_market_for_trade(
    a: &MultiCurveMarketSnapshot,
    b: &MultiCurveMarketSnapshot,
    trade: &MultiCurveTrade,
) -> bool {
    if a.ref_date != b.ref_date {
        return false;
    }
    let same_slot = |sa: &[f64], sb: &[f64], idx: usize| -> bool {
        match (sa.get(idx), sb.get(idx)) {
            (Some(&x), Some(&y)) => same_f64(x, y),
            _ => false,
        }
    };
    match trade {
        MultiCurveTrade::MultiCurveIrsSwap {
            curve_group,
            fx_index,
            ..
        } => {
            a.same_curve_group(b, *curve_group)
                && fx_index.is_none_or(|fx| same_slot(&a.fx_spots, &b.fx_spots, fx))
        }
        MultiCurveTrade::ConstNotionalXccyFixedFloat {
            domestic_leg,
            foreign_leg,
            fx_index,
            ..
        } => {
            a.same_curve_group(b, domestic_leg.curve_group)
                && a.same_curve_group(b, foreign_leg.curve_group)
                && same_slot(&a.fx_spots, &b.fx_spots, *fx_index)
        }
        MultiCurveTrade::FxForward {
            dom_curve_group,
            for_curve_group,
            fx_index,
            ..
        } => {
            a.same_curve_group(b, *dom_curve_group)
                && a.same_curve_group(b, *for_curve_group)
                && same_slot(&a.fx_spots, &b.fx_spots, *fx_index)
        }
        MultiCurveTrade::CcLgmFxOption {
            dom_curve_group,
            for_curve_group,
            fx_index,
            dom_lgm_idx,
            for_lgm_idx,
            fx_vol_idx,
            corr_dom_for_idx,
            corr_dom_fx_idx,
            corr_for_fx_idx,
            ..
        } => {
            a.same_curve_group(b, *dom_curve_group)
                && a.same_curve_group(b, *for_curve_group)
                && same_slot(&a.fx_spots, &b.fx_spots, *fx_index)
                && same_slot(&a.ir_lgm_alphas, &b.ir_lgm_alphas, *dom_lgm_idx)
                && same_slot(&a.ir_lgm_reversions, &b.ir_lgm_reversions, *dom_lgm_idx)
                && same_slot(&a.ir_lgm_alphas, &b.ir_lgm_alphas, *for_lgm_idx)
                && same_slot(&a.ir_lgm_reversions, &b.ir_lgm_reversions, *for_lgm_idx)
                && same_slot(&a.fx_vols, &b.fx_vols, *fx_vol_idx)
                && same_slot(&a.correlations, &b.correlations, *corr_dom_for_idx)
                && same_slot(&a.correlations, &b.correlations, *corr_dom_fx_idx)
                && same_slot(&a.correlations, &b.correlations, *corr_for_fx_idx)
        }
        MultiCurveTrade::SavineDslNote {
            currency_curves,
            currency_fx_indices,
            scenario,
            ..
        } => {
            let curves_ok = currency_curves
                .iter()
                .all(|&(g, _)| a.same_curve_group(b, g));
            let fx_ok = currency_fx_indices
                .iter()
                .flatten()
                .all(|&fx| same_slot(&a.fx_spots, &b.fx_spots, fx));
            let eq_ok = match scenario {
                DslScenarioSpec::GbmMonteCarlo { eq_indices, .. } => eq_indices.iter().all(|&eq| {
                    same_slot(&a.eq_spots, &b.eq_spots, eq) && same_slot(&a.eq_vols, &b.eq_vols, eq)
                }),
                DslScenarioSpec::DeterministicScenarios { eq_indices, .. } => eq_indices
                    .iter()
                    .all(|&eq| same_slot(&a.eq_spots, &b.eq_spots, eq)),
            };
            curves_ok && fx_ok && eq_ok
        }
    }
}

// ============================================================================
// Generic <T: Real> Trade Pricers (with TapeScope::rollback_on_err)
// ============================================================================

struct ActiveMarketView<'a, T: Real> {
    active: &'a TradeActiveInputs,
    curves: &'a [Vec<DiscountCurve<T>>],
    fx_spots: &'a [T],
    eq_spots: &'a [T],
    ir_lgm_alphas: &'a [T],
    fx_vols: &'a [T],
    eq_vols: &'a [T],
    correlations: &'a [T],
    snapshot: &'a MultiCurveMarketSnapshot,
}

impl<T: Real> ActiveMarketView<'_, T> {
    fn curve(
        &self,
        trade_id: usize,
        group_idx: usize,
        curve_idx: usize,
    ) -> Result<&DiscountCurve<T>, MultiCurvePortfolioError> {
        let g_pos = self
            .active
            .curve_groups
            .binary_search(&group_idx)
            .map_err(|_| MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("curve group {group_idx} out of range"),
            })?;
        self.curves[g_pos]
            .get(curve_idx)
            .ok_or_else(|| MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("curve index {curve_idx} out of range in group {group_idx}"),
            })
    }

    fn fx_spot(&self, trade_id: usize, fx_idx: usize) -> Result<T, MultiCurvePortfolioError> {
        let pos = self.active.fx_indices.binary_search(&fx_idx).map_err(|_| {
            MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("fx_index {fx_idx} out of range"),
            }
        })?;
        Ok(self.fx_spots[pos])
    }

    fn eq_spot(&self, trade_id: usize, eq_idx: usize) -> Result<T, MultiCurvePortfolioError> {
        let pos = self.active.eq_indices.binary_search(&eq_idx).map_err(|_| {
            MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("eq_index {eq_idx} out of range"),
            }
        })?;
        Ok(self.eq_spots[pos])
    }

    fn ir_lgm_alpha(&self, trade_id: usize, idx: usize) -> Result<T, MultiCurvePortfolioError> {
        let pos = self
            .active
            .ir_lgm_indices
            .binary_search(&idx)
            .map_err(|_| MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("ir_lgm index {idx} out of range"),
            })?;
        Ok(self.ir_lgm_alphas[pos])
    }

    fn ir_lgm_reversion(&self, trade_id: usize, idx: usize) -> Result<T, MultiCurvePortfolioError> {
        self.snapshot
            .ir_lgm_reversions
            .get(idx)
            .copied()
            .map(T::from_f64)
            .ok_or_else(|| MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("ir_lgm reversion index {idx} out of range"),
            })
    }

    fn fx_vol(&self, trade_id: usize, idx: usize) -> Result<T, MultiCurvePortfolioError> {
        let pos = self
            .active
            .fx_vol_indices
            .binary_search(&idx)
            .map_err(|_| MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("fx_vol index {idx} out of range"),
            })?;
        Ok(self.fx_vols[pos])
    }

    fn eq_vol(&self, trade_id: usize, idx: usize) -> Result<T, MultiCurvePortfolioError> {
        let pos = self
            .active
            .eq_vol_indices
            .binary_search(&idx)
            .map_err(|_| MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("eq_vol index {idx} out of range"),
            })?;
        Ok(self.eq_vols[pos])
    }

    fn corr(&self, trade_id: usize, idx: usize) -> Result<T, MultiCurvePortfolioError> {
        let pos = self.active.corr_indices.binary_search(&idx).map_err(|_| {
            MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("correlation index {idx} out of range"),
            }
        })?;
        Ok(self.correlations[pos])
    }
}

fn dsl_stmt_max_discount_time(stmt: &DslStmt) -> f64 {
    match stmt {
        DslStmt::Assign { .. } => 0.0,
        DslStmt::Pay { discount_time, .. } | DslStmt::Autocall { discount_time, .. } => {
            *discount_time
        }
        DslStmt::If {
            then_body,
            else_body,
            ..
        } => then_body
            .iter()
            .chain(else_body.iter())
            .map(dsl_stmt_max_discount_time)
            .fold(0.0_f64, f64::max),
    }
}

fn dsl_natural_horizon(prog: &ScriptDslProgram) -> f64 {
    let mut max_t = 0.0_f64;
    for ev in &prog.events {
        max_t = max_t.max(ev.time);
        for st in &ev.statements {
            max_t = max_t.max(dsl_stmt_max_discount_time(st));
        }
    }
    max_t.max(1e-6)
}

fn eval_xccy_leg<T: Real>(
    trade_id: usize,
    leg: &XccyLegSpec,
    start: Date,
    end: Date,
    view: &ActiveMarketView<'_, T>,
) -> Result<T, MultiCurvePortfolioError> {
    TapeScope::rollback_on_err(|| {
        if !leg.notional.is_finite() || leg.notional <= 0.0 {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: "XCCY leg notional must be finite and strictly positive".into(),
            });
        }
        if matches!(leg.frequency, Frequency::NoFrequency) {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: "XCCY leg frequency must be valid".into(),
            });
        }
        let disc = view.curve(trade_id, leg.curve_group, leg.disc_curve_idx)?;
        let ref_date = disc.reference_date();
        let mut pv = T::zero();

        if leg.exchange_notionals {
            if start >= ref_date {
                let t_start = leg
                    .curve_dc
                    .year_fraction(ref_date, start, None, None)
                    .max(0.0);
                pv -= disc.discount_factor(t_start) * leg.notional;
            }
            if end > ref_date {
                let t_end = leg.curve_dc.year_fraction(ref_date, end, None, None);
                pv += disc.discount_factor(t_end) * leg.notional;
            }
        }

        let mut prev = start;
        match leg.kind {
            XccyLegKind::Fixed { fixed_rate } => {
                if !fixed_rate.is_finite() {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "XCCY fixed rate must be finite".into(),
                    });
                }
                while prev < end {
                    let next = next_coupon_end(prev, end, leg.frequency);
                    if next > ref_date {
                        let tau = leg.accrual_dc.year_fraction(prev, next, None, None);
                        let t_pay = leg.curve_dc.year_fraction(ref_date, next, None, None);
                        pv += disc.discount_factor(t_pay) * (leg.notional * fixed_rate * tau);
                    }
                    prev = next;
                }
            }
            XccyLegKind::Floating {
                proj_curve_idx,
                spread,
            } => {
                if !spread.is_finite() {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "XCCY floating spread must be finite".into(),
                    });
                }
                let proj = view.curve(trade_id, leg.curve_group, proj_curve_idx)?;
                while prev < end {
                    let next = next_coupon_end(prev, end, leg.frequency);
                    if next > ref_date {
                        let (fwd_amt, tau_acc) = project_floating_coupon(
                            proj,
                            prev,
                            next,
                            &leg.accrual_dc,
                            &leg.curve_dc,
                        )
                        .ok_or_else(|| MultiCurvePortfolioError::InvalidTrade {
                            trade_id,
                            message:
                                "XCCY floating coupon end must exceed projection curve reference date"
                                    .into(),
                        })?;
                        let t_pay = leg.curve_dc.year_fraction(ref_date, next, None, None);
                        let p_disc = disc.discount_factor(t_pay);
                        pv += p_disc * (fwd_amt + T::from_f64(spread * tau_acc)) * leg.notional;
                    }
                    prev = next;
                }
            }
        }
        if !pv.all_lanes_finite() {
            return Err(MultiCurvePortfolioError::Valuation {
                trade_id,
                message: "non-finite XCCY leg PV".into(),
            });
        }
        Ok(pv)
    })
}

/// Generic `<T: Real>` trade valuation function wrapped in `TapeScope::rollback_on_err`.
fn price_trade_generic<T: Real>(
    trade: &MultiCurveTrade,
    view: &ActiveMarketView<'_, T>,
) -> Result<T, MultiCurvePortfolioError> {
    TapeScope::rollback_on_err(|| {
        let trade_id = trade.id();
        let npv = match trade {
            MultiCurveTrade::MultiCurveIrsSwap {
                curve_group,
                disc_curve_idx,
                proj_curve_idx,
                fx_index,
                notional,
                fixed_rate,
                start,
                end,
                fixed_frequency,
                float_frequency,
                fixed_dc,
                float_dc,
                curve_dc,
                swap_type,
                ..
            } => {
                if !notional.is_finite()
                    || *notional <= 0.0
                    || !fixed_rate.is_finite()
                    || start >= end
                    || matches!(fixed_frequency, Frequency::NoFrequency)
                    || matches!(float_frequency, Frequency::NoFrequency)
                {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "invalid IRS swap terms".into(),
                    });
                }
                let disc = view.curve(trade_id, *curve_group, *disc_curve_idx)?;
                let proj = view.curve(trade_id, *curve_group, *proj_curve_idx)?;
                let ref_date = disc.reference_date();

                let mut fixed_pv = T::zero();
                let mut prev = *start;
                while prev < *end {
                    let next = next_coupon_end(prev, *end, *fixed_frequency);
                    if next > ref_date {
                        let tau = fixed_dc.year_fraction(prev, next, None, None);
                        let t_pay = curve_dc.year_fraction(ref_date, next, None, None);
                        fixed_pv += disc.discount_factor(t_pay) * (*notional * *fixed_rate * tau);
                    }
                    prev = next;
                }

                let mut float_pv = T::zero();
                let mut f_prev = *start;
                while f_prev < *end {
                    let f_next = next_coupon_end(f_prev, *end, *float_frequency);
                    if f_next > ref_date {
                        let (fwd_amt, _tau_flt) =
                            project_floating_coupon(proj, f_prev, f_next, float_dc, curve_dc)
                                .ok_or_else(|| MultiCurvePortfolioError::InvalidTrade {
                                    trade_id,
                                    message:
                                        "IRS floating coupon end must exceed projection curve reference date"
                                            .into(),
                                })?;
                        let t_pay = curve_dc.year_fraction(ref_date, f_next, None, None);
                        let p_disc = disc.discount_factor(t_pay);
                        float_pv += fwd_amt * p_disc * *notional;
                    }
                    f_prev = f_next;
                }

                let native = match swap_type {
                    SwapType::Payer => float_pv - fixed_pv,
                    SwapType::Receiver => fixed_pv - float_pv,
                };
                match fx_index {
                    None => native,
                    Some(fx) => native * view.fx_spot(trade_id, *fx)?,
                }
            }
            MultiCurveTrade::ConstNotionalXccyFixedFloat {
                domestic_leg,
                foreign_leg,
                fx_index,
                start,
                end,
                receive_foreign,
                ..
            } => {
                if start >= end {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "XCCY swap requires start < end".into(),
                    });
                }
                let dom_pv = eval_xccy_leg(trade_id, domestic_leg, *start, *end, view)?;
                let for_pv = eval_xccy_leg(trade_id, foreign_leg, *start, *end, view)?;
                let fx = view.fx_spot(trade_id, *fx_index)?;
                let for_pv_dom = for_pv * fx;
                if *receive_foreign {
                    for_pv_dom - dom_pv
                } else {
                    dom_pv - for_pv_dom
                }
            }
            MultiCurveTrade::FxForward {
                dom_curve_group,
                dom_disc_curve_idx,
                for_curve_group,
                for_disc_curve_idx,
                fx_index,
                foreign_notional,
                strike_rate,
                maturity_date,
                curve_dc,
                long_foreign,
                ..
            } => {
                if !foreign_notional.is_finite()
                    || *foreign_notional <= 0.0
                    || !strike_rate.is_finite()
                    || *strike_rate <= 0.0
                {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "FX forward notional and strike_rate must be finite and positive"
                            .into(),
                    });
                }
                let dom_disc = view.curve(trade_id, *dom_curve_group, *dom_disc_curve_idx)?;
                let for_disc = view.curve(trade_id, *for_curve_group, *for_disc_curve_idx)?;
                if *maturity_date < dom_disc.reference_date()
                    || *maturity_date < for_disc.reference_date()
                {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "FX forward maturity precedes curve reference date".into(),
                    });
                }
                let t_dom =
                    curve_dc.year_fraction(dom_disc.reference_date(), *maturity_date, None, None);
                let t_for =
                    curve_dc.year_fraction(for_disc.reference_date(), *maturity_date, None, None);
                let fx = view.fx_spot(trade_id, *fx_index)?;
                let p_dom = dom_disc.discount_factor(t_dom);
                let p_for = for_disc.discount_factor(t_for);
                let pv_long =
                    fx * p_for * *foreign_notional - p_dom * (*foreign_notional * *strike_rate);
                if *long_foreign { pv_long } else { -pv_long }
            }
            MultiCurveTrade::CcLgmFxOption {
                dom_curve_group,
                dom_disc_curve_idx,
                for_curve_group,
                for_disc_curve_idx,
                fx_index,
                dom_lgm_idx,
                for_lgm_idx,
                fx_vol_idx,
                corr_dom_for_idx,
                corr_dom_fx_idx,
                corr_for_fx_idx,
                notional,
                strike,
                expiry,
                is_call,
                ..
            } => {
                if !notional.is_finite()
                    || *notional <= 0.0
                    || !strike.is_finite()
                    || *strike <= 0.0
                    || !expiry.is_finite()
                    || *expiry < 0.0
                {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "CcLgmFxOption notional, strike must be > 0 and expiry >= 0"
                            .into(),
                    });
                }
                let dom_disc = view.curve(trade_id, *dom_curve_group, *dom_disc_curve_idx)?;
                let for_disc = view.curve(trade_id, *for_curve_group, *for_disc_curve_idx)?;
                let fx_spot = view.fx_spot(trade_id, *fx_index)?;
                let dom_alpha = view.ir_lgm_alpha(trade_id, *dom_lgm_idx)?;
                let dom_rev = view.ir_lgm_reversion(trade_id, *dom_lgm_idx)?;
                let for_alpha = view.ir_lgm_alpha(trade_id, *for_lgm_idx)?;
                let for_rev = view.ir_lgm_reversion(trade_id, *for_lgm_idx)?;
                let fx_vol = view.fx_vol(trade_id, *fx_vol_idx)?;
                let rho_df = view.corr(trade_id, *corr_dom_for_idx)?;
                let rho_dx = view.corr(trade_id, *corr_dom_fx_idx)?;
                let rho_fx = view.corr(trade_id, *corr_for_fx_idx)?;

                let ir_dom = IrLgm1fParametrization::from_lgm_constant(dom_rev, dom_alpha)
                    .map_err(|e| MultiCurvePortfolioError::Valuation {
                        trade_id,
                        message: format!("domestic LGM1F error: {e}"),
                    })?;
                let ir_for = IrLgm1fParametrization::from_lgm_constant(for_rev, for_alpha)
                    .map_err(|e| MultiCurvePortfolioError::Valuation {
                        trade_id,
                        message: format!("foreign LGM1F error: {e}"),
                    })?;
                let fx_comp = FxBsComponent::constant(fx_spot, fx_vol).map_err(|e| {
                    MultiCurvePortfolioError::Valuation {
                        trade_id,
                        message: format!("FX component error: {e}"),
                    }
                })?;
                let engine = AnalyticCcLgmFxOptionEngine::try_new(
                    &ir_dom, &ir_for, &fx_comp, rho_df, rho_dx, rho_fx,
                )
                .map_err(|e| MultiCurvePortfolioError::Valuation {
                    trade_id,
                    message: format!("CcLgmFxOption engine error: {e}"),
                })?;
                let unit_price = engine
                    .price(dom_disc, for_disc, *expiry, T::from_f64(*strike), *is_call)
                    .map_err(|e| MultiCurvePortfolioError::Valuation {
                        trade_id,
                        message: format!("CcLgmFxOption pricing error: {e}"),
                    })?;
                unit_price * *notional
            }
            MultiCurveTrade::SavineDslNote {
                compiled,
                currency_curves,
                currency_fx_indices,
                horizon_override,
                notional,
                scenario,
                ..
            } => {
                if !notional.is_finite() {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "SavineDslNote notional must be finite".into(),
                    });
                }
                let num_ccy = compiled.num_currencies;
                if num_ccy == 0
                    || num_ccy < compiled.program.num_currencies()
                    || compiled.num_assets < compiled.program.num_assets()
                    || !compiled.half_width.is_finite()
                    || compiled.half_width < 0.0
                {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "invalid SavineDslNote compiled program dimensions or half_width"
                            .into(),
                    });
                }
                compile_dsl_fuzzy(
                    &compiled.program,
                    compiled.half_width,
                    compiled.historical.clone(),
                )
                .map_err(|e| MultiCurvePortfolioError::InvalidTrade {
                    trade_id,
                    message: format!("invalid SavineDslNote program structure: {e}"),
                })?;
                if currency_curves.len() != num_ccy || currency_fx_indices.len() != num_ccy {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: format!(
                            "currency_curves and currency_fx_indices must have length {num_ccy}"
                        ),
                    });
                }
                if currency_fx_indices[0].is_some() {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "currency 0 is domestic and must have fx index None".into(),
                    });
                }
                if currency_fx_indices[1..].iter().any(Option::is_none) {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "foreign currencies (c >= 1) must specify Some(fx_idx)".into(),
                    });
                }
                let horizon = match *horizon_override {
                    Some(h) if h.is_finite() && h > 0.0 => h,
                    Some(_) => {
                        return Err(MultiCurvePortfolioError::InvalidTrade {
                            trade_id,
                            message: "horizon_override must be finite and strictly positive".into(),
                        });
                    }
                    None => dsl_natural_horizon(&compiled.program),
                };

                let mut discount_rates = Vec::with_capacity(num_ccy);
                let mut fx_vec = Vec::with_capacity(num_ccy);
                for c in 0..num_ccy {
                    let (g, c_idx) = currency_curves[c];
                    let disc = view.curve(trade_id, g, c_idx)?;
                    let df = disc.discount_factor(horizon);
                    if !df.all_lanes_finite() || df.val() <= 0.0 {
                        return Err(MultiCurvePortfolioError::Valuation {
                            trade_id,
                            message: format!("non-positive discount factor for currency {c}"),
                        });
                    }
                    discount_rates.push(-df.ln() / horizon);
                    let fx_c = match currency_fx_indices[c] {
                        None => T::one(),
                        Some(fx_idx) => view.fx_spot(trade_id, fx_idx)?,
                    };
                    fx_vec.push(fx_c);
                }

                let num_events = compiled.program.events.len();
                let num_assets = compiled.num_assets;
                let slots = num_events * num_assets;

                let avg_payoff = match scenario {
                    DslScenarioSpec::GbmMonteCarlo {
                        n_paths,
                        seed,
                        eq_indices,
                        asset_currencies,
                        dividend_yields,
                    } => {
                        if *n_paths == 0
                            || eq_indices.len() != num_assets
                            || asset_currencies.len() != num_assets
                            || (!dividend_yields.is_empty() && dividend_yields.len() != num_assets)
                        {
                            return Err(MultiCurvePortfolioError::InvalidTrade {
                                trade_id,
                                message: "invalid SavineDslNote GbmMonteCarlo dimensions".into(),
                            });
                        }
                        if dividend_yields.iter().any(|q| !q.is_finite())
                            || asset_currencies.iter().any(|&c| c >= num_ccy)
                        {
                            return Err(MultiCurvePortfolioError::InvalidTrade {
                                trade_id,
                                message:
                                    "invalid SavineDslNote dividend yield or asset currency index"
                                        .into(),
                            });
                        }

                        let mut spots0 = Vec::with_capacity(num_assets);
                        let mut vols = Vec::with_capacity(num_assets);
                        for &eq_idx in eq_indices {
                            spots0.push(view.eq_spot(trade_id, eq_idx)?);
                            vols.push(view.eq_vol(trade_id, eq_idx)?);
                        }

                        // Precompute step drifts and vol*sqrt(dt) per (event, asset).
                        let half = T::from_f64(0.5);
                        let mut step_drift = Vec::with_capacity(slots);
                        let mut step_vol = Vec::with_capacity(slots);
                        let mut prev_t = 0.0_f64;
                        for ev in &compiled.program.events {
                            let dt = (ev.time - prev_t).max(0.0);
                            let sqrt_dt = dt.sqrt();
                            for a in 0..num_assets {
                                let r = discount_rates[asset_currencies[a]];
                                let q = dividend_yields.get(a).copied().unwrap_or(0.0);
                                let sig = vols[a];
                                step_drift.push(((r - q - half * sig * sig) * dt).exp());
                                step_vol.push(sig * sqrt_dt);
                            }
                            prev_t = ev.time;
                        }

                        let rng = PhiloxRng::new(*seed);
                        let mut pos_path = vec![T::zero(); slots];
                        let mut neg_path = vec![T::zero(); slots];
                        let mut cur_pos = vec![T::zero(); num_assets];
                        let mut cur_neg = vec![T::zero(); num_assets];
                        let mut sum = T::zero();

                        for p in 0..*n_paths {
                            cur_pos.copy_from_slice(&spots0);
                            cur_neg.copy_from_slice(&spots0);
                            for e_idx in 0..num_events {
                                for a in 0..num_assets {
                                    let slot = e_idx * num_assets + a;
                                    let draws = rng.normal4(p as u64, slot as u32);
                                    let z = draws[0];
                                    let shock = (step_vol[slot] * z).exp();
                                    let d = step_drift[slot];
                                    cur_pos[a] = cur_pos[a] * d * shock;
                                    cur_neg[a] = cur_neg[a] * d / shock;
                                    pos_path[slot] = cur_pos[a];
                                    neg_path[slot] = cur_neg[a];
                                }
                            }
                            let v_pos = evaluate_compiled_dsl_path(
                                compiled,
                                &pos_path,
                                &discount_rates,
                                &fx_vec,
                            )
                            .map_err(|e| MultiCurvePortfolioError::Valuation {
                                trade_id,
                                message: format!("DSL path evaluation failed: {e}"),
                            })?
                            .domestic_total;
                            let v_neg = evaluate_compiled_dsl_path(
                                compiled,
                                &neg_path,
                                &discount_rates,
                                &fx_vec,
                            )
                            .map_err(|e| MultiCurvePortfolioError::Valuation {
                                trade_id,
                                message: format!("DSL path evaluation failed: {e}"),
                            })?
                            .domestic_total;
                            sum += (v_pos + v_neg) * half;
                        }
                        sum / T::from_f64(*n_paths as f64)
                    }
                    DslScenarioSpec::DeterministicScenarios {
                        eq_indices,
                        scenarios,
                    } => {
                        if eq_indices.len() != num_assets || scenarios.is_empty() {
                            return Err(MultiCurvePortfolioError::InvalidTrade {
                                trade_id,
                                message: "invalid SavineDslNote deterministic scenario dimensions"
                                    .into(),
                            });
                        }
                        let mut spots0 = Vec::with_capacity(num_assets);
                        for &eq_idx in eq_indices {
                            spots0.push(view.eq_spot(trade_id, eq_idx)?);
                        }
                        let mut path_buf = vec![T::zero(); slots];
                        let mut total = T::zero();
                        for (weight, mults) in scenarios {
                            if !weight.is_finite()
                                || mults.len() != slots
                                || mults.iter().any(|m| !m.is_finite() || *m <= 0.0)
                            {
                                return Err(MultiCurvePortfolioError::InvalidTrade {
                                    trade_id,
                                    message: "invalid deterministic scenario weight or multiplier"
                                        .into(),
                                });
                            }
                            for e_idx in 0..num_events {
                                for (a, &s0) in spots0.iter().enumerate() {
                                    let slot = e_idx * num_assets + a;
                                    path_buf[slot] = s0 * mults[slot];
                                }
                            }
                            let val = evaluate_compiled_dsl_path(
                                compiled,
                                &path_buf,
                                &discount_rates,
                                &fx_vec,
                            )
                            .map_err(|e| MultiCurvePortfolioError::Valuation {
                                trade_id,
                                message: format!("DSL scenario evaluation failed: {e}"),
                            })?
                            .domestic_total;
                            total += val * *weight;
                        }
                        total
                    }
                };
                avg_payoff * *notional
            }
        };

        if !npv.all_lanes_finite() {
            return Err(MultiCurvePortfolioError::Valuation {
                trade_id,
                message: "non-finite trade NPV or derivative".into(),
            });
        }
        Ok(npv)
    })
}

// ============================================================================
// Cached Curve Group, Trade Sensitivities, and Portfolio DAG
// ============================================================================

/// Calibrated [`MultiCurveSystem`] plus its cached analytical cross-curve Jacobian
/// $\partial \theta / \partial q$ (`N x M`).
#[derive(Clone, Debug)]
pub struct CachedCurveGroup {
    pub system: MultiCurveSystem,
    pub jacobian: DMatrix<f64>,
}

/// Public summary of one cached trade valuation inside [`MultiCurvePortfolioDag`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCurveTradeValuation {
    pub id: usize,
    pub npv: f64,
    pub mask: TradeDependencyMask,
    pub has_hessian: bool,
}

/// First-order portfolio risk summary returned by [`MultiCurvePortfolioDag::evaluate_portfolio`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCurvePortfolioSummary {
    pub total_npv: f64,
    pub quote_deltas: Vec<f64>,
    pub layout: RiskFactorLayout,
    pub last_curve_groups_rebuilt: usize,
    pub last_trades_recomputed: usize,
    pub total_curve_groups_rebuilt: usize,
    pub total_trades_recomputed: usize,
}

/// First- and second-order portfolio risk summary returned by
/// [`MultiCurvePortfolioDag::evaluate_with_quote_hessian`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCurvePortfolioHessianSummary {
    pub total_npv: f64,
    pub quote_deltas: Vec<f64>,
    pub quote_hessian: DMatrix<f64>,
    pub layout: RiskFactorLayout,
    pub last_curve_groups_rebuilt: usize,
    pub last_trades_recomputed: usize,
    pub total_curve_groups_rebuilt: usize,
    pub total_trades_recomputed: usize,
}

#[derive(Clone)]
struct CachedGroupEntry {
    ref_date: Date,
    spec: MultiCurveGroupSpec,
    calibrated: Arc<CachedCurveGroup>,
}

#[derive(Clone)]
struct CompactTradeResult {
    id: usize,
    npv: f64,
    active: TradeActiveInputs,
    group_quote_lens: Vec<usize>,
    local_quote_deltas: Vec<f64>,
    local_quote_hessian: Option<DMatrix<f64>>,
}

struct CachedTradeEntry {
    trade: MultiCurveTrade,
    market: Arc<MultiCurveMarketSnapshot>,
    mask: TradeDependencyMask,
    result: CompactTradeResult,
}

/// Incremental multi-currency, multi-curve portfolio risk DAG.
///
/// Tracks bit-canonical dependencies per curve group and per trade so unchanged
/// curve groups are never re-bootstrapped and clean trades are never re-priced.
/// Dirty trades are evaluated in parallel with `rayon` and aggregated in
/// deterministic input order.
#[derive(Default)]
pub struct MultiCurvePortfolioDag {
    cached_groups: Vec<Option<CachedGroupEntry>>,
    trade_cache: Vec<CachedTradeEntry>,
    last_curve_groups_rebuilt: usize,
    last_trades_recomputed: usize,
    total_curve_groups_rebuilt: usize,
    total_trades_recomputed: usize,
}

impl MultiCurvePortfolioDag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn last_curve_groups_rebuilt(&self) -> usize {
        self.last_curve_groups_rebuilt
    }

    pub fn last_trades_recomputed(&self) -> usize {
        self.last_trades_recomputed
    }

    pub fn total_curve_groups_rebuilt(&self) -> usize {
        self.total_curve_groups_rebuilt
    }

    pub fn total_trades_recomputed(&self) -> usize {
        self.total_trades_recomputed
    }

    pub fn cached_curve_group(&self, group_idx: usize) -> Option<&CachedCurveGroup> {
        self.cached_groups
            .get(group_idx)
            .and_then(|slot| slot.as_ref())
            .map(|entry| entry.calibrated.as_ref())
    }

    pub fn cached_trade_count(&self) -> usize {
        self.trade_cache.len()
    }

    pub fn cached_trade_valuation(&self, id: usize) -> Option<MultiCurveTradeValuation> {
        self.trade_cache
            .binary_search_by_key(&id, |entry| entry.result.id)
            .ok()
            .map(|idx| {
                let entry = &self.trade_cache[idx];
                MultiCurveTradeValuation {
                    id: entry.result.id,
                    npv: entry.result.npv,
                    mask: entry.mask,
                    has_hessian: entry.result.local_quote_hessian.is_some(),
                }
            })
    }

    /// Clear cached trade valuations while preserving calibrated curve groups.
    pub fn clear_trade_cache(&mut self) {
        self.trade_cache.clear();
    }

    /// Clear all cached curve groups and trade valuations.
    pub fn clear_all_caches(&mut self) {
        self.cached_groups.clear();
        self.trade_cache.clear();
    }

    /// Incrementally calibrate dirty curve groups, price dirty trades in parallel,
    /// and return aggregated domestic NPV and exact first-order quote/market deltas.
    pub fn evaluate_portfolio(
        &mut self,
        trades: &[MultiCurveTrade],
        snapshot: &MultiCurveMarketSnapshot,
    ) -> Result<MultiCurvePortfolioSummary, MultiCurvePortfolioError> {
        let out = self.evaluate_internal(trades, snapshot, false)?;
        Ok(MultiCurvePortfolioSummary {
            total_npv: out.total_npv,
            quote_deltas: out.quote_deltas,
            layout: out.layout,
            last_curve_groups_rebuilt: out.last_curve_groups_rebuilt,
            last_trades_recomputed: out.last_trades_recomputed,
            total_curve_groups_rebuilt: out.total_curve_groups_rebuilt,
            total_trades_recomputed: out.total_trades_recomputed,
        })
    }

    /// Incrementally calibrate dirty curve groups, price dirty trades in parallel,
    /// and return aggregated domestic NPV, exact first-order `quote_deltas`, and
    /// exact second-order `quote_hessian` across all curve quotes, FX spots, equity
    /// spots, LGM/FX/equity volatilities, and correlations.
    pub fn evaluate_with_quote_hessian(
        &mut self,
        trades: &[MultiCurveTrade],
        snapshot: &MultiCurveMarketSnapshot,
    ) -> Result<MultiCurvePortfolioHessianSummary, MultiCurvePortfolioError> {
        self.evaluate_internal(trades, snapshot, true)
    }

    fn evaluate_internal(
        &mut self,
        trades: &[MultiCurveTrade],
        snapshot: &MultiCurveMarketSnapshot,
        with_hessian: bool,
    ) -> Result<MultiCurvePortfolioHessianSummary, MultiCurvePortfolioError> {
        let mut seen_ids = BTreeSet::new();
        for trade in trades {
            let id = trade.id();
            if !seen_ids.insert(id) {
                return Err(MultiCurvePortfolioError::DuplicateTradeId(id));
            }
        }
        snapshot.validate()?;

        // 1. Identify dirty curve groups via allocation-free bit-canonical comparison,
        //    and calibrate only dirty groups in parallel.
        let n_groups = snapshot.curve_groups.len();
        let dirty_group_indices: Vec<usize> = (0..n_groups)
            .filter(|&g| {
                self.cached_groups
                    .get(g)
                    .and_then(|slot| slot.as_ref())
                    .is_none_or(|cached| {
                        !same_group_spec(
                            cached.ref_date,
                            &cached.spec,
                            snapshot.ref_date,
                            &snapshot.curve_groups[g],
                        )
                    })
            })
            .collect();

        let calibrated_dirty: Vec<(usize, Arc<CachedCurveGroup>)> = dirty_group_indices
            .par_iter()
            .map(|&g| {
                snapshot.curve_groups[g]
                    .calibrate(snapshot.ref_date, g)
                    .map(|cal| (g, Arc::new(cal)))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<_, _>>()?;

        let dirty_group_map: BTreeMap<usize, Arc<CachedCurveGroup>> =
            calibrated_dirty.iter().cloned().collect();

        let mut active_groups: Vec<Arc<CachedCurveGroup>> = Vec::with_capacity(n_groups);
        for g in 0..n_groups {
            if let Some(cal) = dirty_group_map.get(&g) {
                active_groups.push(Arc::clone(cal));
            } else if let Some(Some(cached)) = self.cached_groups.get(g) {
                active_groups.push(Arc::clone(&cached.calibrated));
            } else {
                return Err(MultiCurvePortfolioError::CacheUnavailable);
            }
        }

        // 2. Identify dirty trades (clean trades skip valuation completely when their
        //    bit-canonical market dependencies match and Hessian availability suffices).
        let dirty_trades: Vec<&MultiCurveTrade> = trades
            .iter()
            .filter(|t| {
                let id = t.id();
                self.trade_cache
                    .binary_search_by_key(&id, |entry| entry.result.id)
                    .map_or(true, |idx| {
                        let entry = &self.trade_cache[idx];
                        (with_hessian && entry.result.local_quote_hessian.is_none())
                            || !same_trade(&entry.trade, t)
                            || !same_market_for_trade(&entry.market, snapshot, t)
                    })
            })
            .collect();

        // 3. Evaluate dirty trades in parallel via `rayon`.
        let computed_dirty: Vec<(MultiCurveTrade, TradeDependencyMask, CompactTradeResult)> =
            dirty_trades
                .par_iter()
                .map(|&trade| {
                    let mask = trade.dependency_mask(snapshot);
                    let res = evaluate_trade_sensitivities(
                        trade,
                        snapshot,
                        &active_groups,
                        with_hessian,
                    )?;
                    Ok((trade.clone(), mask, res))
                })
                .collect::<Vec<Result<_, MultiCurvePortfolioError>>>()
                .into_iter()
                .collect::<Result<_, _>>()?;

        // 4. Stage ordered portfolio results and aggregate deterministically BEFORE
        //    committing cache updates (keeping prior caches intact on overflow).
        let dirty_result_map: BTreeMap<usize, &CompactTradeResult> = computed_dirty
            .iter()
            .map(|(_, _, res)| (res.id, res))
            .collect();

        let layout = snapshot.risk_factor_layout();
        let total_factors = layout.total_factors;
        let mut total_npv = 0.0_f64;
        let mut quote_deltas = vec![0.0_f64; total_factors];
        let mut quote_hessian = if with_hessian {
            DMatrix::<f64>::zeros(total_factors, total_factors)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let mut global_map_buf = Vec::new();

        for trade in trades {
            let id = trade.id();
            let res = if let Some(&fresh) = dirty_result_map.get(&id) {
                fresh
            } else if let Ok(idx) = self
                .trade_cache
                .binary_search_by_key(&id, |entry| entry.result.id)
            {
                &self.trade_cache[idx].result
            } else {
                return Err(MultiCurvePortfolioError::CacheUnavailable);
            };

            let next_npv = total_npv + res.npv;
            if !next_npv.is_finite() {
                return Err(MultiCurvePortfolioError::Numerical(
                    "aggregated portfolio NPV is non-finite".into(),
                ));
            }
            total_npv = next_npv;

            build_local_to_global_map(
                &res.active,
                &res.group_quote_lens,
                &layout,
                &mut global_map_buf,
            )?;
            if global_map_buf.len() != res.local_quote_deltas.len() {
                return Err(MultiCurvePortfolioError::CacheUnavailable);
            }
            for (l_idx, &g_idx) in global_map_buf.iter().enumerate() {
                let next_d = quote_deltas[g_idx] + res.local_quote_deltas[l_idx];
                if !next_d.is_finite() {
                    return Err(MultiCurvePortfolioError::Numerical(format!(
                        "aggregated delta for factor {g_idx} is non-finite"
                    )));
                }
                quote_deltas[g_idx] = next_d;
            }
            if with_hessian {
                let local_h = res
                    .local_quote_hessian
                    .as_ref()
                    .ok_or(MultiCurvePortfolioError::CacheUnavailable)?;
                let d_loc = global_map_buf.len();
                if local_h.nrows() != d_loc || local_h.ncols() != d_loc {
                    return Err(MultiCurvePortfolioError::CacheUnavailable);
                }
                for li in 0..d_loc {
                    let gi = global_map_buf[li];
                    for lj in 0..d_loc {
                        let gj = global_map_buf[lj];
                        let next_h = quote_hessian[(gi, gj)] + local_h[(li, lj)];
                        if !next_h.is_finite() {
                            return Err(MultiCurvePortfolioError::Numerical(format!(
                                "aggregated Hessian entry ({gi}, {gj}) is non-finite"
                            )));
                        }
                        quote_hessian[(gi, gj)] = next_h;
                    }
                }
            }
        }

        // 5. Commit curve-group and trade caches cleanly.
        self.cached_groups.resize_with(n_groups, || None);
        for (g, calibrated) in calibrated_dirty {
            self.cached_groups[g] = Some(CachedGroupEntry {
                ref_date: snapshot.ref_date,
                spec: snapshot.curve_groups[g].clone(),
                calibrated,
            });
        }

        self.trade_cache
            .retain(|entry| seen_ids.contains(&entry.result.id));
        if !computed_dirty.is_empty() {
            let shared_market = Arc::new(snapshot.clone());
            for (trade, mask, result) in computed_dirty {
                let entry = CachedTradeEntry {
                    trade,
                    market: Arc::clone(&shared_market),
                    mask,
                    result,
                };
                if let Some(existing) = self
                    .trade_cache
                    .iter_mut()
                    .find(|cached| cached.result.id == entry.result.id)
                {
                    *existing = entry;
                } else {
                    self.trade_cache.push(entry);
                }
            }
            self.trade_cache
                .sort_unstable_by_key(|entry| entry.result.id);
        }
        for entry in &mut self.trade_cache {
            entry.mask = entry.result.active.dependency_mask(snapshot);
        }

        let groups_rebuilt = dirty_group_indices.len();
        let trades_recomputed = dirty_trades.len();
        self.last_curve_groups_rebuilt = groups_rebuilt;
        self.last_trades_recomputed = trades_recomputed;
        self.total_curve_groups_rebuilt += groups_rebuilt;
        self.total_trades_recomputed += trades_recomputed;

        Ok(MultiCurvePortfolioHessianSummary {
            total_npv,
            quote_deltas,
            quote_hessian,
            layout,
            last_curve_groups_rebuilt: groups_rebuilt,
            last_trades_recomputed: trades_recomputed,
            total_curve_groups_rebuilt: self.total_curve_groups_rebuilt,
            total_trades_recomputed: self.total_trades_recomputed,
        })
    }
}

fn build_local_to_global_map(
    active: &TradeActiveInputs,
    group_quote_lens: &[usize],
    layout: &RiskFactorLayout,
    out: &mut Vec<usize>,
) -> Result<(), MultiCurvePortfolioError> {
    out.clear();
    if active.curve_groups.len() != group_quote_lens.len() {
        return Err(MultiCurvePortfolioError::CacheUnavailable);
    }
    for (&g, &expected_m) in active.curve_groups.iter().zip(group_quote_lens.iter()) {
        if g + 1 >= layout.group_quote_offsets.len() {
            return Err(MultiCurvePortfolioError::CacheUnavailable);
        }
        let range = layout.curve_quote_range(g);
        if range.len() != expected_m {
            return Err(MultiCurvePortfolioError::CacheUnavailable);
        }
        out.extend(range);
    }
    for &fx in &active.fx_indices {
        if fx >= layout.num_fx_spots {
            return Err(MultiCurvePortfolioError::CacheUnavailable);
        }
        out.push(layout.fx_spot_index(fx));
    }
    for &eq in &active.eq_indices {
        if eq >= layout.num_eq_spots {
            return Err(MultiCurvePortfolioError::CacheUnavailable);
        }
        out.push(layout.eq_spot_index(eq));
    }
    for &i in &active.ir_lgm_indices {
        if i >= layout.num_ir_lgm {
            return Err(MultiCurvePortfolioError::CacheUnavailable);
        }
        out.push(layout.ir_lgm_alpha_index(i));
    }
    for &i in &active.fx_vol_indices {
        if i >= layout.num_fx_vols {
            return Err(MultiCurvePortfolioError::CacheUnavailable);
        }
        out.push(layout.fx_vol_index(i));
    }
    for &i in &active.eq_vol_indices {
        if i >= layout.num_eq_vols {
            return Err(MultiCurvePortfolioError::CacheUnavailable);
        }
        out.push(layout.eq_vol_index(i));
    }
    for &i in &active.corr_indices {
        if i >= layout.num_correlations {
            return Err(MultiCurvePortfolioError::CacheUnavailable);
        }
        out.push(layout.correlation_index(i));
    }
    Ok(())
}

fn validate_active_indices(
    trade_id: usize,
    active: &TradeActiveInputs,
    snapshot: &MultiCurveMarketSnapshot,
    groups: &[Arc<CachedCurveGroup>],
) -> Result<(), MultiCurvePortfolioError> {
    for &g in &active.curve_groups {
        if g >= groups.len() {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("curve group {g} out of range (have {})", groups.len()),
            });
        }
    }
    for &fx in &active.fx_indices {
        if fx >= snapshot.fx_spots.len() {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("fx_index {fx} out of range"),
            });
        }
    }
    for &eq in &active.eq_indices {
        if eq >= snapshot.eq_spots.len() {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("eq_index {eq} out of range"),
            });
        }
    }
    for &i in &active.ir_lgm_indices {
        if i >= snapshot.ir_lgm_alphas.len() {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("ir_lgm index {i} out of range"),
            });
        }
    }
    for &i in &active.fx_vol_indices {
        if i >= snapshot.fx_vols.len() {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("fx_vol index {i} out of range"),
            });
        }
    }
    for &i in &active.eq_vol_indices {
        if i >= snapshot.eq_vols.len() {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("eq_vol index {i} out of range"),
            });
        }
    }
    for &i in &active.corr_indices {
        if i >= snapshot.correlations.len() {
            return Err(MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("correlation index {i} out of range"),
            });
        }
    }
    Ok(())
}

/// Evaluate a single trade's primal NPV, compact analytical quote/market gradient,
/// and (when `with_hessian` is `true`) exact second-order quote + cross-market Hessian.
fn evaluate_trade_sensitivities(
    trade: &MultiCurveTrade,
    snapshot: &MultiCurveMarketSnapshot,
    groups: &[Arc<CachedCurveGroup>],
    with_hessian: bool,
) -> Result<CompactTradeResult, MultiCurvePortfolioError> {
    let trade_id = trade.id();
    let active = TradeActiveInputs::from_trade(trade);
    validate_active_indices(trade_id, &active, snapshot, groups)?;

    let mut group_param_offsets = Vec::with_capacity(active.curve_groups.len() + 1);
    let mut group_quote_offsets = Vec::with_capacity(active.curve_groups.len() + 1);
    let mut group_quote_lens = Vec::with_capacity(active.curve_groups.len());
    let mut p_cursor = 0usize;
    let mut q_cursor = 0usize;
    group_param_offsets.push(0);
    group_quote_offsets.push(0);
    for &g in &active.curve_groups {
        let sys = &groups[g].system;
        p_cursor += sys.parameters.len();
        q_cursor += sys.quotes.len();
        group_param_offsets.push(p_cursor);
        group_quote_offsets.push(q_cursor);
        group_quote_lens.push(sys.quotes.len());
    }
    let n_curve_vars = p_cursor;
    let n_curve_quotes = q_cursor;
    let n_direct_vars = active.direct_count();
    let total_tape_vars = n_curve_vars + n_direct_vars;
    let local_quote_dim = n_curve_quotes + n_direct_vars;

    // Record trade valuation on a thread-local ArenaTape and always clear the tape.
    let guard = if with_hessian {
        TapeScope::guard_with_hessian()
    } else {
        TapeScope::guard()
    };

    let eval_result =
        (|| -> Result<(TapeVar<f64>, Vec<TapeVar<f64>>), MultiCurvePortfolioError> {
            let mut tape_vars = Vec::with_capacity(total_tape_vars);
            let mut ad_curves = Vec::with_capacity(active.curve_groups.len());
            for &g in &active.curve_groups {
                let sys = &groups[g].system;
                let start = tape_vars.len();
                for &x in &sys.parameters {
                    tape_vars.push(TapeScope::with_active(|t| t.input(x)));
                }
                let group_curves = sys.split_ad_curves(&tape_vars[start..]).map_err(|e| {
                    MultiCurvePortfolioError::CurveCalibration {
                        group: g,
                        message: e.to_string(),
                    }
                })?;
                ad_curves.push(group_curves);
            }

            let fx_start = tape_vars.len();
            for &fx in &active.fx_indices {
                tape_vars.push(TapeScope::with_active(|t| t.input(snapshot.fx_spots[fx])));
            }
            let eq_start = tape_vars.len();
            for &eq in &active.eq_indices {
                tape_vars.push(TapeScope::with_active(|t| t.input(snapshot.eq_spots[eq])));
            }
            let lgm_start = tape_vars.len();
            for &i in &active.ir_lgm_indices {
                tape_vars.push(TapeScope::with_active(|t| {
                    t.input(snapshot.ir_lgm_alphas[i])
                }));
            }
            let fv_start = tape_vars.len();
            for &i in &active.fx_vol_indices {
                tape_vars.push(TapeScope::with_active(|t| t.input(snapshot.fx_vols[i])));
            }
            let ev_start = tape_vars.len();
            for &i in &active.eq_vol_indices {
                tape_vars.push(TapeScope::with_active(|t| t.input(snapshot.eq_vols[i])));
            }
            let corr_start = tape_vars.len();
            for &i in &active.corr_indices {
                tape_vars.push(TapeScope::with_active(|t| {
                    t.input(snapshot.correlations[i])
                }));
            }

            let view = ActiveMarketView {
                active: &active,
                curves: &ad_curves,
                fx_spots: &tape_vars[fx_start..eq_start],
                eq_spots: &tape_vars[eq_start..lgm_start],
                ir_lgm_alphas: &tape_vars[lgm_start..fv_start],
                fx_vols: &tape_vars[fv_start..ev_start],
                eq_vols: &tape_vars[ev_start..corr_start],
                correlations: &tape_vars[corr_start..],
                snapshot,
            };
            let out = price_trade_generic(trade, &view)?;
            Ok((out, tape_vars))
        })();

    let (value, raw_grad, raw_hess_opt) = match eval_result {
        Ok((out, tape_vars)) => {
            if with_hessian {
                let mut tape = guard
                    .stop()
                    .ok_or(MultiCurvePortfolioError::CacheUnavailable)?;
                let (val, grad, hess) = tape.value_grad_and_hessian(&out, &tape_vars);
                tape.clear();
                (val, grad, Some(hess))
            } else {
                let adj = TapeScope::gradient_from(out);
                let grad: Vec<f64> = tape_vars.iter().map(|v| adj.gradient(*v)).collect();
                let val = out.val;
                if let Some(mut tape) = guard.stop() {
                    tape.clear();
                }
                (val, grad, None)
            }
        }
        Err(err) => {
            if let Some(mut tape) = guard.stop() {
                tape.clear();
            }
            return Err(err);
        }
    };

    if !value.is_finite() || raw_grad.iter().any(|x| !x.is_finite()) {
        return Err(MultiCurvePortfolioError::Valuation {
            trade_id,
            message: "non-finite trade value or raw tape gradient".into(),
        });
    }

    // Pull back raw pillar gradients to curve quote deltas via cached IFT Jacobians.
    let mut local_quote_deltas = vec![0.0_f64; local_quote_dim];
    for (g_pos, &g) in active.curve_groups.iter().enumerate() {
        let p_range = group_param_offsets[g_pos]..group_param_offsets[g_pos + 1];
        let q_range = group_quote_offsets[g_pos]..group_quote_offsets[g_pos + 1];
        let g_theta = DVector::from_column_slice(&raw_grad[p_range]);
        let g_q = groups[g].jacobian.transpose() * g_theta;
        for (k, q_slot) in q_range.enumerate() {
            let v = g_q[k];
            if !v.is_finite() {
                return Err(MultiCurvePortfolioError::Valuation {
                    trade_id,
                    message: format!("non-finite quote delta for curve group {g}"),
                });
            }
            local_quote_deltas[q_slot] = v;
        }
    }
    local_quote_deltas[n_curve_quotes..].copy_from_slice(&raw_grad[n_curve_vars..]);

    let local_quote_hessian = if let Some(raw_hess) = raw_hess_opt {
        if raw_hess
            .iter()
            .any(|row| row.iter().any(|x| !x.is_finite()))
        {
            return Err(MultiCurvePortfolioError::Valuation {
                trade_id,
                message: "non-finite raw tape Hessian".into(),
            });
        }
        let h_raw = DMatrix::from_fn(total_tape_vars, total_tape_vars, |i, j| raw_hess[i][j]);

        // Block-diagonal pullback Jacobian J = diag(X^(g_0), ..., X^(g_{k-1}), I_direct):
        // captures all intra-group H_{theta,theta}, inter-group H_{theta_g,theta_h},
        // FX x curve cross-gamma, and direct x direct gammas in one matrix triple product.
        let mut j_local = DMatrix::zeros(total_tape_vars, local_quote_dim);
        for (g_pos, &g) in active.curve_groups.iter().enumerate() {
            let p_start = group_param_offsets[g_pos];
            let q_start = group_quote_offsets[g_pos];
            let x_g = &groups[g].jacobian;
            j_local
                .view_mut((p_start, q_start), (x_g.nrows(), x_g.ncols()))
                .copy_from(x_g);
        }
        for d in 0..n_direct_vars {
            j_local[(n_curve_vars + d, n_curve_quotes + d)] = 1.0;
        }

        let mut h_local = j_local.transpose() * &h_raw * &j_local;

        // Add exact Dual2<2> implicit-function calibration curvature for each active curve group:
        // sum_p (dV / d theta_p^(g)) * (d^2 theta_p^(g) / dq^(g)^2).
        for (g_pos, &g) in active.curve_groups.iter().enumerate() {
            if !groups[g].system.is_exact_square {
                return Err(MultiCurvePortfolioError::CurveCalibration {
                    group: g,
                    message: "exact second-order quote Hessian requires square unpenalized curve calibration".into(),
                });
            }
            let p_range = group_param_offsets[g_pos]..group_param_offsets[g_pos + 1];
            let q_start = group_quote_offsets[g_pos];
            let q_len = group_quote_offsets[g_pos + 1] - q_start;
            let g_theta = &raw_grad[p_range];
            if g_theta.iter().any(|&w| w != 0.0) {
                let (_lin_val, _lin_dv, ift_gamma) = groups[g]
                    .system
                    .try_value_par_dv01_and_gamma(|nodes| {
                        let mut acc = TapeVar::zero();
                        for (node, &w) in nodes.iter().zip(g_theta.iter()) {
                            if w != 0.0 {
                                acc += *node * w;
                            }
                        }
                        acc
                    })
                    .map_err(|e| MultiCurvePortfolioError::CurveCalibration {
                        group: g,
                        message: format!("second-order IFT quote Hessian failed: {e}"),
                    })?;
                if ift_gamma.nrows() != q_len || ift_gamma.ncols() != q_len {
                    return Err(MultiCurvePortfolioError::CacheUnavailable);
                }
                for a in 0..q_len {
                    for b in 0..q_len {
                        h_local[(q_start + a, q_start + b)] += ift_gamma[(a, b)];
                    }
                }
            }
        }

        for i in 0..local_quote_dim {
            for j in (i + 1)..local_quote_dim {
                let sym = 0.5 * (h_local[(i, j)] + h_local[(j, i)]);
                h_local[(i, j)] = sym;
                h_local[(j, i)] = sym;
            }
        }
        if h_local.iter().any(|x| !x.is_finite()) {
            return Err(MultiCurvePortfolioError::Valuation {
                trade_id,
                message: "non-finite pulled-back quote Hessian".into(),
            });
        }
        Some(h_local)
    } else {
        None
    };

    Ok(CompactTradeResult {
        id: trade_id,
        npv: value,
        active,
        group_quote_lens,
        local_quote_deltas,
        local_quote_hessian,
    })
}
