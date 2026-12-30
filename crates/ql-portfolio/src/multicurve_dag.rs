//! Multi-currency, multi-curve incremental portfolio risk DAG with bit-canonical
//! market dependency caching, `rayon` parallel trade valuation, analytical IFT
//! quote deltas, and exact `Dual2` second-order quote + cross-currency Hessians.

use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real, ScaledJetCoeff, TapeScope, TapeVar};
use ql_curves::{
    DepositInstrument, DiscountCurve, DiscountedIrsMultiHelper, FraInstrument,
    GlobalBootstrapOptions, IrsSwapInstrument, MultiCurveHelper, MultiCurveJet2Evaluator,
    MultiCurveSystem, OisSwapInstrument, SingleCurveMultiAdapter, TenorBasisMultiHelper,
    YieldTermStructure, curve_time, project_floating_coupon, swap_periods,
};
use ql_instruments::{DatedOvernightFutureRateHelper, OvernightFutureConvexity, SwapType};
use ql_math::PhiloxRng;
use ql_math::sample_moments::{AntitheticMean, OrderedSum};
use ql_models::{AnalyticCcLgmFxOptionEngine, FxBsComponent, IrLgm1fParametrization};
use ql_scripting::{CompiledDslProgram, ScriptDomainError, evaluate_compiled_dsl_path_with_df};
use ql_time::{Date, DayCounter, Frequency};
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
fn set_mask_bit(mask: &mut u64, idx: usize) {
    if idx < 64 {
        *mask |= 1u64 << idx;
    }
}

fn discount_on<T: Real>(curve: &DiscountCurve<T>, dc: &DayCounter, date: Date) -> T {
    curve.discount_factor(curve_time(dc, curve.reference_date(), date))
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
        for (prev, next) in swap_periods(self.start, self.end, self.frequency) {
            let Some((fwd_amt, tau_acc)) =
                project_floating_coupon(proj, prev, next, &self.accrual_dc, &self.curve_dc)
            else {
                return T::from_f64(f64::NAN);
            };
            let p_disc = discount_on(disc, &self.curve_dc, next);
            float_pv += fwd_amt * p_disc;
            annuity += p_disc * tau_acc;
        }
        let p_start = discount_on(disc, &self.curve_dc, self.start);
        let p_end = discount_on(disc, &self.curve_dc, self.end);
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

/// A custom helper reports the supplied market quote unchanged through
/// [`MultiCurveHelper::quote_value`]. Its residual and quote derivatives use those units.
pub type CustomMultiCurveHelperBuilder =
    Arc<dyn Fn(f64) -> Result<Arc<dyn MultiCurveHelper>, String> + Send + Sync>;

pub(crate) fn build_custom_helper(
    builder: &CustomMultiCurveHelperBuilder,
    quote: f64,
) -> Result<Arc<dyn MultiCurveHelper>, String> {
    if !quote.is_finite() {
        return Err("non-finite custom market quote".into());
    }
    let helper = builder(quote)?;
    if helper.quote_value() != quote {
        return Err("custom helper must report the supplied quote in market units".into());
    }
    Ok(helper)
}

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
    /// Cache identity uses both `tag` and the builder allocation. Change the
    /// tag or supply a new builder when captured inputs or behavior change.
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

    /// Attach par-stress metadata `market_quote = quote_offset + quote_scale * par_rate`.
    /// The builder receives the original market quote and handles conversion in its residual.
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
            Self::Custom { builder, .. } => build_custom_helper(builder, quote)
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
        if (!self.reference_dates.is_empty() && self.reference_dates.len() != self.num_curves)
            || (!other.reference_dates.is_empty()
                && other.reference_dates.len() != other.num_curves)
        {
            return self.reference_dates == other.reference_dates && ref_a == ref_b;
        }
        match (
            self.reference_dates.as_slice(),
            other.reference_dates.as_slice(),
        ) {
            ([], []) => self.num_curves == 0 || ref_a == ref_b,
            ([], b) => b.iter().all(|&date| date == ref_a),
            (a, []) => a.iter().all(|&date| date == ref_b),
            (a, b) => a == b,
        }
    }

    fn calibrate(
        &self,
        default_ref_date: Date,
        group_idx: usize,
    ) -> Result<CachedCurveGroup, MultiCurvePortfolioError> {
        // evaluate_internal validates the entire snapshot before any calibration.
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
    same_f64_slice(&a.quotes, &b.quotes) && same_group_template(ref_a, a, ref_b, b)
}

fn same_group_template(
    ref_a: Date,
    a: &MultiCurveGroupSpec,
    ref_b: Date,
    b: &MultiCurveGroupSpec,
) -> bool {
    a.same_effective_ref_dates(ref_a, b, ref_b)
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

    // P&L pairs quotes by position. Names distinguish otherwise identical
    // curves in different currencies, even when calibration can be reused.
    pub(crate) fn same_quote_definitions(&self, other: &Self) -> bool {
        self.curve_groups.len() == other.curve_groups.len()
            && self
                .curve_groups
                .iter()
                .zip(&other.curve_groups)
                .all(|(a, b)| {
                    a.name == b.name && same_group_template(self.ref_date, a, other.ref_date, b)
                })
    }

    // At fixed quotes a desk can stress calibration conventions. Keep
    // the currency groups and their valuation dates aligned.
    pub(crate) fn same_curve_groups(&self, other: &Self) -> bool {
        self.curve_groups.len() == other.curve_groups.len()
            && self
                .curve_groups
                .iter()
                .zip(&other.curve_groups)
                .all(|(a, b)| {
                    a.name == b.name && a.same_effective_ref_dates(self.ref_date, b, other.ref_date)
                })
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
            if g.num_curves > g.instruments.len()
                && g.options.additional_pillar_times.len() != g.num_curves
            {
                return Err(MultiCurvePortfolioError::InvalidMarket(format!(
                    "curve group {g_idx} has too few pillars to cover every curve"
                )));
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

/// Compact view of the first 64 indices in each market risk domain.
/// Cache invalidation uses every active index, including those outside the mask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TradeDependencyMask {
    pub curve_groups_mask: u64,
    pub fx_indices_mask: u64,
    pub eq_indices_mask: u64,
    pub vol_mask: u64,
}

/// Multi-currency derivative trade valued in domestic reporting currency.
#[derive(Clone, Debug, PartialEq)]
pub enum MultiCurveTrade {
    /// Single-currency OIS or multi-curve IRS projecting floating coupons on `proj_curve_idx`
    /// and discounting on `disc_curve_idx`, converted via `fx_spots[fx_idx]` when foreign.
    /// A coupon spanning the projection reference date uses the remaining
    /// period's projected rate on the full index accrual. This projection-only
    /// trade has no historical fixing input.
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
    /// multi-asset, multi-currency scenarios. Each payment must settle at
    /// or after its observation, including inside conditional branches.
    SavineDslNote {
        id: usize,
        compiled: CompiledDslProgram,
        /// `(curve_group, disc_curve_idx)` for each script currency `0..compiled.num_currencies`.
        currency_curves: Vec<(usize, usize)>,
        /// `None` for domestic currency `0`; `Some(fx_idx)` for foreign currencies `c >= 1`.
        currency_fx_indices: Vec<Option<usize>>,
        /// Legacy horizon. If supplied, it must be finite and positive.
        /// Each payment uses its own discount time.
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

    /// Compute this trade’s market-domain dependency mask under `snapshot`.
    pub fn dependency_mask(&self, snapshot: &MultiCurveMarketSnapshot) -> TradeDependencyMask {
        let active = TradeActiveInputs::from_trade(self);
        active.dependency_mask(snapshot)
    }
}

// Variant order matches RiskFactorLayout after the curve quotes. Each
// distinct factor has one tape input, even if several legs reference it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DirectFactor {
    FxSpot(usize),
    EqSpot(usize),
    LgmAlpha(usize),
    FxVol(usize),
    EqVol(usize),
    Correlation(usize),
}

impl DirectFactor {
    fn value(self, market: &MultiCurveMarketSnapshot) -> Option<f64> {
        match self {
            Self::FxSpot(i) => market.fx_spots.get(i),
            Self::EqSpot(i) => market.eq_spots.get(i),
            Self::LgmAlpha(i) => market.ir_lgm_alphas.get(i),
            Self::FxVol(i) => market.fx_vols.get(i),
            Self::EqVol(i) => market.eq_vols.get(i),
            Self::Correlation(i) => market.correlations.get(i),
        }
        .copied()
    }

    fn global_index(self, layout: &RiskFactorLayout) -> Option<usize> {
        match self {
            Self::FxSpot(i) if i < layout.num_fx_spots => Some(layout.fx_spot_index(i)),
            Self::EqSpot(i) if i < layout.num_eq_spots => Some(layout.eq_spot_index(i)),
            Self::LgmAlpha(i) if i < layout.num_ir_lgm => Some(layout.ir_lgm_alpha_index(i)),
            Self::FxVol(i) if i < layout.num_fx_vols => Some(layout.fx_vol_index(i)),
            Self::EqVol(i) if i < layout.num_eq_vols => Some(layout.eq_vol_index(i)),
            Self::Correlation(i) if i < layout.num_correlations => {
                Some(layout.correlation_index(i))
            }
            _ => None,
        }
    }

    fn out_of_range(self, trade_id: usize) -> MultiCurvePortfolioError {
        let (name, i) = match self {
            Self::FxSpot(i) => ("fx_index", i),
            Self::EqSpot(i) => ("eq_index", i),
            Self::LgmAlpha(i) => ("ir_lgm index", i),
            Self::FxVol(i) => ("fx_vol index", i),
            Self::EqVol(i) => ("eq_vol index", i),
            Self::Correlation(i) => ("correlation index", i),
        };
        MultiCurvePortfolioError::InvalidTrade {
            trade_id,
            message: format!("{name} {i} out of range"),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct TradeActiveInputs {
    curve_groups: Vec<usize>,
    direct: Vec<DirectFactor>,
}

impl TradeActiveInputs {
    fn from_trade(trade: &MultiCurveTrade) -> Self {
        use DirectFactor::*;
        let mut active = Self::default();
        match trade {
            MultiCurveTrade::MultiCurveIrsSwap {
                curve_group,
                fx_index,
                ..
            } => {
                active.curve_groups.push(*curve_group);
                active.direct.extend(fx_index.map(FxSpot));
            }
            MultiCurveTrade::ConstNotionalXccyFixedFloat {
                domestic_leg,
                foreign_leg,
                fx_index,
                ..
            } => {
                active
                    .curve_groups
                    .extend([domestic_leg.curve_group, foreign_leg.curve_group]);
                active.direct.push(FxSpot(*fx_index));
            }
            MultiCurveTrade::FxForward {
                dom_curve_group,
                for_curve_group,
                fx_index,
                ..
            } => {
                active
                    .curve_groups
                    .extend([*dom_curve_group, *for_curve_group]);
                active.direct.push(FxSpot(*fx_index));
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
                active
                    .curve_groups
                    .extend([*dom_curve_group, *for_curve_group]);
                active.direct.extend([
                    FxSpot(*fx_index),
                    LgmAlpha(*dom_lgm_idx),
                    LgmAlpha(*for_lgm_idx),
                    FxVol(*fx_vol_idx),
                    Correlation(*corr_dom_for_idx),
                    Correlation(*corr_dom_fx_idx),
                    Correlation(*corr_for_fx_idx),
                ]);
            }
            MultiCurveTrade::SavineDslNote {
                currency_curves,
                currency_fx_indices,
                scenario,
                ..
            } => {
                active
                    .curve_groups
                    .extend(currency_curves.iter().map(|&(g, _)| g));
                active
                    .direct
                    .extend(currency_fx_indices.iter().flatten().copied().map(FxSpot));
                let equities = match scenario {
                    DslScenarioSpec::GbmMonteCarlo { eq_indices, .. } => {
                        active.direct.extend(eq_indices.iter().copied().map(EqVol));
                        eq_indices
                    }
                    DslScenarioSpec::DeterministicScenarios { eq_indices, .. } => eq_indices,
                };
                active.direct.extend(equities.iter().copied().map(EqSpot));
            }
        }
        active.curve_groups.sort_unstable();
        active.curve_groups.dedup();
        active.direct.sort_unstable();
        active.direct.dedup();
        active
    }

    fn dependency_mask(&self, snapshot: &MultiCurveMarketSnapshot) -> TradeDependencyMask {
        use DirectFactor::*;
        let mut mask = TradeDependencyMask::default();
        for &g in &self.curve_groups {
            set_mask_bit(&mut mask.curve_groups_mask, g);
        }
        let fx_start = snapshot.ir_lgm_alphas.len();
        let eq_start = fx_start + snapshot.fx_vols.len();
        let corr_start = eq_start + snapshot.eq_vols.len();
        for &factor in &self.direct {
            let (field, index) = match factor {
                FxSpot(i) => (&mut mask.fx_indices_mask, i),
                EqSpot(i) => (&mut mask.eq_indices_mask, i),
                LgmAlpha(i) => (&mut mask.vol_mask, i),
                FxVol(i) => (&mut mask.vol_mask, fx_start.saturating_add(i)),
                EqVol(i) => (&mut mask.vol_mask, eq_start.saturating_add(i)),
                Correlation(i) => (&mut mask.vol_mask, corr_start.saturating_add(i)),
            };
            set_mask_bit(field, index);
        }
        mask
    }

    fn same_market(&self, a: &MultiCurveMarketSnapshot, b: &MultiCurveMarketSnapshot) -> bool {
        a.ref_date == b.ref_date
            && self.curve_groups.iter().all(|&g| a.same_curve_group(b, g))
            && self.direct.iter().all(|&factor| {
                // LGM reversions affect the price but have no separate quote delta.
                let Some((x, y)) = factor.value(a).zip(factor.value(b)) else {
                    return false;
                };
                same_f64(x, y)
                    && match factor {
                        DirectFactor::LgmAlpha(i) => {
                            same_f64(a.ir_lgm_reversions[i], b.ir_lgm_reversions[i])
                        }
                        _ => true,
                    }
            })
    }
}

// Validated terms are finite. Unused historical fixing slots can contain NaNs,
// which are equivalent regardless of their payload.
fn same_trade(a: &MultiCurveTrade, b: &MultiCurveTrade) -> bool {
    match (a, b) {
        (
            MultiCurveTrade::SavineDslNote {
                id: i1,
                compiled: c1,
                currency_curves: cc1,
                currency_fx_indices: fx1,
                horizon_override: h1,
                notional: n1,
                scenario: s1,
            },
            MultiCurveTrade::SavineDslNote {
                id: i2,
                compiled: c2,
                currency_curves: cc2,
                currency_fx_indices: fx2,
                horizon_override: h2,
                notional: n2,
                scenario: s2,
            },
        ) => {
            i1 == i2
                && cc1 == cc2
                && fx1 == fx2
                && h1 == h2
                && n1 == n2
                && s1 == s2
                && c1.num_assets == c2.num_assets
                && c1.num_currencies == c2.num_currencies
                && c1.half_width == c2.half_width
                && c1.program == c2.program
                && c1.historical.values.len() == c2.historical.values.len()
                && c1
                    .historical
                    .values
                    .iter()
                    .zip(&c2.historical.values)
                    .all(|(x, y)| same_f64_slice(x, y))
        }
        _ => a == b,
    }
}

// ============================================================================
// Generic <T: Real> Trade Pricers (with TapeScope::rollback_on_err)
// ============================================================================

struct ActiveMarketView<'a, T: Real> {
    active: &'a TradeActiveInputs,
    curves: &'a [Vec<DiscountCurve<T>>],
    direct: &'a [T],
    trade_id: usize,
    snapshot: &'a MultiCurveMarketSnapshot,
}

impl<T: Real> ActiveMarketView<'_, T> {
    fn curve(
        &self,
        group_idx: usize,
        curve_idx: usize,
    ) -> Result<&DiscountCurve<T>, MultiCurvePortfolioError> {
        let trade_id = self.trade_id;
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

    fn input(&self, factor: DirectFactor) -> Result<T, MultiCurvePortfolioError> {
        self.active
            .direct
            .binary_search(&factor)
            .map(|pos| self.direct[pos])
            .map_err(|_| factor.out_of_range(self.trade_id))
    }

    fn lgm(&self, i: usize) -> Result<(T, T), MultiCurvePortfolioError> {
        let alpha = self.input(DirectFactor::LgmAlpha(i))?;
        // Snapshot validation pairs every alpha with a reversion.
        Ok((alpha, T::from_f64(self.snapshot.ir_lgm_reversions[i])))
    }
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
        let disc = view.curve(leg.curve_group, leg.disc_curve_idx)?;
        let ref_date = disc.reference_date();
        let mut pv = T::zero();

        if leg.exchange_notionals {
            if start >= ref_date {
                pv -= discount_on(disc, &leg.curve_dc, start) * leg.notional;
            }
            if end > ref_date {
                pv += discount_on(disc, &leg.curve_dc, end) * leg.notional;
            }
        }

        let periods = swap_periods(start, end, leg.frequency);
        match leg.kind {
            XccyLegKind::Fixed { fixed_rate } => {
                if !fixed_rate.is_finite() {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "XCCY fixed rate must be finite".into(),
                    });
                }
                for (prev, next) in periods {
                    if next > ref_date {
                        let tau = leg.accrual_dc.year_fraction(prev, next, None, None);
                        pv += discount_on(disc, &leg.curve_dc, next)
                            * (leg.notional * fixed_rate * tau);
                    }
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
                let proj = view.curve(leg.curve_group, proj_curve_idx)?;
                for (prev, next) in periods {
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
                        let p_disc = discount_on(disc, &leg.curve_dc, next);
                        pv += p_disc * (fwd_amt + T::from_f64(spread * tau_acc)) * leg.notional;
                    }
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
) -> Result<(T, f64), MultiCurvePortfolioError> {
    TapeScope::rollback_on_err(|| {
        let trade_id = trade.id();
        let mut cash_unit = 1.;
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
                let disc = view.curve(*curve_group, *disc_curve_idx)?;
                let proj = view.curve(*curve_group, *proj_curve_idx)?;
                let ref_date = disc.reference_date();

                let mut fixed_pv = T::zero();
                for (prev, next) in swap_periods(*start, *end, *fixed_frequency) {
                    if next > ref_date {
                        let tau = fixed_dc.year_fraction(prev, next, None, None);
                        fixed_pv +=
                            discount_on(disc, curve_dc, next) * (*notional * *fixed_rate * tau);
                    }
                }

                let mut float_pv = T::zero();
                for (f_prev, f_next) in swap_periods(*start, *end, *float_frequency) {
                    if f_next > ref_date {
                        let (fwd_amt, _tau_flt) =
                            project_floating_coupon(proj, f_prev, f_next, float_dc, curve_dc)
                                .ok_or_else(|| MultiCurvePortfolioError::InvalidTrade {
                                    trade_id,
                                    message:
                                        "IRS floating coupon end must exceed projection curve reference date"
                                            .into(),
                                })?;
                        let p_disc = discount_on(disc, curve_dc, f_next);
                        float_pv += fwd_amt * p_disc * *notional;
                    }
                }

                let native = match swap_type {
                    SwapType::Payer => float_pv - fixed_pv,
                    SwapType::Receiver => fixed_pv - float_pv,
                };
                match fx_index {
                    None => native,
                    Some(fx) => native * view.input(DirectFactor::FxSpot(*fx))?,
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
                let fx = view.input(DirectFactor::FxSpot(*fx_index))?;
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
                let dom_disc = view.curve(*dom_curve_group, *dom_disc_curve_idx)?;
                let for_disc = view.curve(*for_curve_group, *for_disc_curve_idx)?;
                if *maturity_date < dom_disc.reference_date()
                    || *maturity_date < for_disc.reference_date()
                {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "FX forward maturity precedes curve reference date".into(),
                    });
                }
                let fx = view.input(DirectFactor::FxSpot(*fx_index))?;
                // Keep extreme gross leg amounts out of the pillar risk until
                // the pullback. Equal discount factors can still have distinct risk.
                cash_unit = crate::allocation::extreme_unit(foreign_notional.max(1.));
                let n = ScaledJetCoeff::from_f64(*foreign_notional / cash_unit);
                let p_dom = discount_on(dom_disc, curve_dc, *maturity_date);
                let pv_long = if std::ptr::eq(dom_disc, for_disc) {
                    T::sum_products(&[(n, [fx - *strike_rate, p_dom])])
                } else {
                    let p_for = discount_on(for_disc, curve_dc, *maturity_date);
                    T::sum_products(&[(n, [fx, p_for]), (-n, [T::from_f64(*strike_rate), p_dom])])
                };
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
                let dom_disc = view.curve(*dom_curve_group, *dom_disc_curve_idx)?;
                let for_disc = view.curve(*for_curve_group, *for_disc_curve_idx)?;
                let fx_spot = view.input(DirectFactor::FxSpot(*fx_index))?;
                let (dom_alpha, dom_rev) = view.lgm(*dom_lgm_idx)?;
                let (for_alpha, for_rev) = view.lgm(*for_lgm_idx)?;
                let fx_vol = view.input(DirectFactor::FxVol(*fx_vol_idx))?;
                let rho_df = view.input(DirectFactor::Correlation(*corr_dom_for_idx))?;
                let rho_dx = view.input(DirectFactor::Correlation(*corr_dom_fx_idx))?;
                let rho_fx = view.input(DirectFactor::Correlation(*corr_for_fx_idx))?;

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
                let (required_assets, required_ccy) = compiled
                    .program
                    .validate_fuzzy(compiled.half_width, &compiled.historical)
                    .map_err(|e| MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: format!("invalid SavineDslNote program structure: {e}"),
                    })?;
                for event in &compiled.program.events {
                    event.validate_payment_times().map_err(|e| {
                        MultiCurvePortfolioError::InvalidTrade {
                            trade_id,
                            message: format!("invalid SavineDslNote settlement: {e}"),
                        }
                    })?;
                }
                if num_ccy < required_ccy || compiled.num_assets < required_assets {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "invalid SavineDslNote compiled program dimensions".into(),
                    });
                }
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
                if horizon_override.is_some_and(|h| !h.is_finite() || h <= 0.) {
                    return Err(MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "horizon_override must be finite and strictly positive".into(),
                    });
                }

                let mut disc_curves = Vec::with_capacity(num_ccy);
                let mut fx_vec = Vec::with_capacity(num_ccy);
                for c in 0..num_ccy {
                    let (g, c_idx) = currency_curves[c];
                    let disc = view.curve(g, c_idx)?;
                    disc_curves.push(disc);
                    let fx_c = match currency_fx_indices[c] {
                        None => T::one(),
                        Some(fx_idx) => view.input(DirectFactor::FxSpot(fx_idx))?,
                    };
                    if !fx_c.all_lanes_finite() || fx_c.val() <= 0.0 {
                        return Err(MultiCurvePortfolioError::Valuation {
                            trade_id,
                            message: format!("invalid FX spot for currency {c}"),
                        });
                    }
                    fx_vec.push(fx_c);
                }

                let num_events = compiled.program.events.len();
                let num_assets = compiled.num_assets;
                let slots = num_events
                    .checked_mul(num_assets)
                    .filter(|&n| std::alloc::Layout::array::<T>(n).is_ok())
                    .ok_or_else(|| MultiCurvePortfolioError::InvalidTrade {
                        trade_id,
                        message: "SavineDslNote path size out of range".into(),
                    })?;

                let evaluate = |path: &[T], kind: &str| {
                    evaluate_compiled_dsl_path_with_curves(compiled, path, &disc_curves, &fx_vec)
                        .map_err(|e| MultiCurvePortfolioError::Valuation {
                            trade_id,
                            message: format!("DSL {kind} evaluation failed: {e}"),
                        })
                };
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
                            spots0.push(view.input(DirectFactor::EqSpot(eq_idx))?);
                            vols.push(view.input(DirectFactor::EqVol(eq_idx))?);
                        }

                        // Precompute step drifts from exact interval forward carry
                        // ln(P(0, t_{k-1}) / P(0, t_k)) / dt and vol*sqrt(dt) per (event, asset).
                        let half = T::from_f64(0.5);
                        let mut step_drift = Vec::with_capacity(slots);
                        let mut step_vol = Vec::with_capacity(slots);
                        let mut prev_t = 0.0_f64;
                        for ev in &compiled.program.events {
                            let dt = (ev.time - prev_t).max(0.0);
                            let sqrt_dt = dt.sqrt();
                            for a in 0..num_assets {
                                let c = asset_currencies[a];
                                let q = dividend_yields.get(a).copied().unwrap_or(0.0);
                                let sig = vols[a];
                                if dt == 0.0 {
                                    step_drift.push(T::one());
                                    step_vol.push(T::zero());
                                } else {
                                    let p_prev = if prev_t == 0.0 {
                                        T::one()
                                    } else {
                                        disc_curves[c].discount_factor(prev_t)
                                    };
                                    let p_curr = disc_curves[c].discount_factor(ev.time);
                                    if !p_prev.all_lanes_finite()
                                        || !p_curr.all_lanes_finite()
                                        || p_prev.val() <= 0.0
                                        || p_curr.val() <= 0.0
                                    {
                                        return Err(MultiCurvePortfolioError::Valuation {
                                            trade_id,
                                            message: format!(
                                                "invalid discount factor on curve {c} over [{prev_t}, {}]",
                                                ev.time
                                            ),
                                        });
                                    }
                                    let fwd_carry = p_prev / p_curr;
                                    step_drift.push(
                                        fwd_carry
                                            * ((-T::from_f64(q) - half * sig * sig) * dt).exp(),
                                    );
                                    step_vol.push(sig * sqrt_dt);
                                }
                            }
                            prev_t = ev.time;
                        }

                        let rng = PhiloxRng::new(*seed);
                        let mut pos_path = vec![T::zero(); slots];
                        let mut neg_path = vec![T::zero(); slots];
                        let mut cur_pos = vec![T::zero(); num_assets];
                        let mut cur_neg = vec![T::zero(); num_assets];
                        let mut mean = AntitheticMean::new(true);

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
                            let v_pos = evaluate(&pos_path, "path")?;
                            let v_neg = evaluate(&neg_path, "path")?;
                            mean.push(v_pos);
                            mean.push(v_neg);
                        }
                        mean.finish()
                            .map_err(|e| MultiCurvePortfolioError::Valuation {
                                trade_id,
                                message: e.to_string(),
                            })?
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
                            spots0.push(view.input(DirectFactor::EqSpot(eq_idx))?);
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
                            let val = evaluate(&path_buf, "scenario")?;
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
        Ok((npv, cash_unit))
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

struct CompactTradeResult {
    npv: f64,
    active: TradeActiveInputs,
    group_quote_lens: Vec<usize>,
    local_quote_deltas: Vec<f64>,
    local_quote_hessian: Option<DMatrix<f64>>,
}

struct CachedTradeEntry {
    trade: MultiCurveTrade,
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
    // Every retained trade is valid on the last successfully evaluated market.
    market: Option<MultiCurveMarketSnapshot>,
    cached_groups: Vec<Arc<CachedCurveGroup>>,
    trade_cache: BTreeMap<usize, CachedTradeEntry>,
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
        self.cached_groups.get(group_idx).map(Arc::as_ref)
    }

    pub fn cached_trade_count(&self) -> usize {
        self.trade_cache.len()
    }

    pub(crate) fn cached_trade_npv(&self, id: usize) -> Option<f64> {
        self.trade_cache.get(&id).map(|entry| entry.result.npv)
    }

    pub fn cached_trade_valuation(&self, id: usize) -> Option<MultiCurveTradeValuation> {
        let result = &self.trade_cache.get(&id)?.result;
        Some(MultiCurveTradeValuation {
            id,
            npv: result.npv,
            mask: result.active.dependency_mask(self.market.as_ref()?),
            has_hessian: result.local_quote_hessian.is_some(),
        })
    }

    /// Expand a compact trade result in the current portfolio's factor order.
    pub(crate) fn cached_quote_risk(
        &self,
        id: usize,
        layout: &RiskFactorLayout,
    ) -> Result<(f64, Vec<f64>, DMatrix<f64>), MultiCurvePortfolioError> {
        let missing = MultiCurvePortfolioError::CacheUnavailable;
        let result = &self.trade_cache.get(&id).ok_or(missing.clone())?.result;
        let hessian = result.local_quote_hessian.as_ref().ok_or(missing)?;
        let mut map = Vec::new();
        build_local_to_global_map(&result.active, &result.group_quote_lens, layout, &mut map)?;
        let mut deltas = vec![0.; layout.total_factors];
        let mut gamma = DMatrix::zeros(layout.total_factors, layout.total_factors);
        for (i, &row) in map.iter().enumerate() {
            deltas[row] = result.local_quote_deltas[i];
            for (j, &col) in map.iter().enumerate() {
                gamma[(row, col)] = hessian[(i, j)];
            }
        }
        Ok((result.npv, deltas, gamma))
    }

    /// Clear cached trade valuations while preserving calibrated curve groups.
    pub fn clear_trade_cache(&mut self) {
        self.trade_cache.clear();
    }

    /// Clear all cached curve groups and trade valuations.
    pub fn clear_all_caches(&mut self) {
        self.market = None;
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

        let previous = self.market.as_ref();
        let same_snapshot = previous.is_some_and(|m| m.same_snapshot(snapshot));
        let n_groups = snapshot.curve_groups.len();
        let dirty_groups: Vec<_> = (0..n_groups)
            .filter(|&g| {
                !same_snapshot && previous.is_none_or(|m| !m.same_curve_group(snapshot, g))
            })
            .collect();

        // Stage calibrations and trades. Collect parallel results in caller order
        // so simultaneous failures report the first failing input.
        let calibrated: Vec<_> = dirty_groups
            .par_iter()
            .map(|&g| snapshot.curve_groups[g].calibrate(snapshot.ref_date, g))
            .collect();
        let mut active_groups = self.cached_groups.clone();
        active_groups.truncate(n_groups);
        for (&g, result) in dirty_groups.iter().zip(calibrated) {
            let group = Arc::new(result?);
            if let Some(slot) = active_groups.get_mut(g) {
                *slot = group;
            } else {
                // All new groups are dirty and arrive in ascending order.
                active_groups.push(group);
            }
        }

        let dirty_trades: Vec<_> = trades
            .iter()
            .filter(|trade| {
                self.trade_cache.get(&trade.id()).is_none_or(|entry| {
                    (with_hessian && entry.result.local_quote_hessian.is_none())
                        || !same_trade(&entry.trade, trade)
                        || (!same_snapshot
                            && previous
                                .is_none_or(|m| !entry.result.active.same_market(m, snapshot)))
                })
            })
            .collect();

        let updates: BTreeMap<_, _> = dirty_trades
            .par_iter()
            .map(|&trade| {
                let result =
                    evaluate_trade_sensitivities(trade, snapshot, &active_groups, with_hessian)?;
                Ok((
                    trade.id(),
                    CachedTradeEntry {
                        trade: trade.clone(),
                        result,
                    },
                ))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<_, MultiCurvePortfolioError>>()?;

        let layout = snapshot.risk_factor_layout();
        let total_factors = layout.total_factors;
        let mut total_npv = OrderedSum::default();
        let mut quote_deltas = vec![OrderedSum::default(); total_factors];
        // Local Hessians are already symmetric. Accumulate each pair once,
        // keeping the round-off residual until opposing trades have netted.
        let dim = if with_hessian { total_factors } else { 0 };
        let triangle = |n: usize| n * (n + 1) / 2;
        let mut gamma = vec![OrderedSum::default(); triangle(dim)];
        let mut global_map_buf = Vec::new();

        for trade in trades {
            let id = trade.id();
            let res = &updates
                .get(&id)
                .or_else(|| self.trade_cache.get(&id))
                .ok_or(MultiCurvePortfolioError::CacheUnavailable)?
                .result;
            total_npv.add(res.npv);
            if !total_npv.value().is_finite() {
                return Err(MultiCurvePortfolioError::Numerical(
                    "aggregated portfolio NPV is non-finite".into(),
                ));
            }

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
                quote_deltas[g_idx].add(res.local_quote_deltas[l_idx]);
                if !quote_deltas[g_idx].value().is_finite() {
                    return Err(MultiCurvePortfolioError::Numerical(format!(
                        "aggregated delta for factor {g_idx} is non-finite"
                    )));
                }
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
                    for (lj, &gj) in global_map_buf.iter().enumerate().skip(li) {
                        let sum = &mut gamma[triangle(gj) + gi];
                        sum.add(local_h[(li, lj)]);
                        if !sum.value().is_finite() {
                            return Err(MultiCurvePortfolioError::Numerical(format!(
                                "aggregated Hessian entry ({gi}, {gj}) is non-finite"
                            )));
                        }
                    }
                }
            }
        }

        // Only commit after every aggregate and counter update has passed.
        let groups_rebuilt = dirty_groups.len();
        let trades_recomputed = updates.len();
        let total_curve_groups_rebuilt = self
            .total_curve_groups_rebuilt
            .checked_add(groups_rebuilt)
            .ok_or_else(|| {
                MultiCurvePortfolioError::Numerical("curve group rebuild count".into())
            })?;
        let total_trades_recomputed = self
            .total_trades_recomputed
            .checked_add(trades_recomputed)
            .ok_or_else(|| {
                MultiCurvePortfolioError::Numerical("trade recomputation count".into())
            })?;
        if !same_snapshot {
            self.market = Some(snapshot.clone());
            self.cached_groups = active_groups;
        }
        self.trade_cache.retain(|id, _| seen_ids.contains(id));
        self.trade_cache.extend(updates);
        self.last_curve_groups_rebuilt = groups_rebuilt;
        self.last_trades_recomputed = trades_recomputed;
        self.total_curve_groups_rebuilt = total_curve_groups_rebuilt;
        self.total_trades_recomputed = total_trades_recomputed;

        Ok(MultiCurvePortfolioHessianSummary {
            total_npv: total_npv.value(),
            quote_deltas: quote_deltas.iter().map(OrderedSum::value).collect(),
            quote_hessian: DMatrix::from_fn(dim, dim, |i, j| {
                gamma[triangle(i.max(j)) + i.min(j)].value()
            }),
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
    for &factor in &active.direct {
        out.push(
            factor
                .global_index(layout)
                .ok_or(MultiCurvePortfolioError::CacheUnavailable)?,
        );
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

    let mut group_param_offsets = Vec::with_capacity(active.curve_groups.len() + 1);
    let mut group_quote_offsets = Vec::with_capacity(active.curve_groups.len() + 1);
    let mut group_quote_lens = Vec::with_capacity(active.curve_groups.len());
    let mut p_cursor = 0usize;
    let mut q_cursor = 0usize;
    group_param_offsets.push(0);
    group_quote_offsets.push(0);
    for &g in &active.curve_groups {
        let group = groups
            .get(g)
            .ok_or_else(|| MultiCurvePortfolioError::InvalidTrade {
                trade_id,
                message: format!("curve group {g} out of range (have {})", groups.len()),
            })?;
        let sys = &group.system;
        p_cursor += sys.parameters.len();
        q_cursor += sys.quotes.len();
        group_param_offsets.push(p_cursor);
        group_quote_offsets.push(q_cursor);
        group_quote_lens.push(sys.quotes.len());
    }
    let n_curve_vars = p_cursor;
    let n_curve_quotes = q_cursor;
    let n_direct_vars = active.direct.len();
    let total_tape_vars = n_curve_vars + n_direct_vars;
    let local_quote_dim = n_curve_quotes + n_direct_vars;

    // The guard restores the caller's tape on every exit.
    let (value, raw_grad, raw_hess_opt, cash_unit) = {
        let _scope = if with_hessian {
            TapeScope::guard_with_hessian_capacity(total_tape_vars)
        } else {
            TapeScope::guard_with_capacity(total_tape_vars)
        };
        let mut vars = Vec::with_capacity(total_tape_vars);
        let mut curves = Vec::with_capacity(active.curve_groups.len());
        for &g in &active.curve_groups {
            let sys = &groups[g].system;
            let start = vars.len();
            TapeScope::with_active(|t| vars.extend(sys.parameters.iter().map(|&x| t.input(x))));
            curves.push(sys.split_ad_curves(&vars[start..]).map_err(|e| {
                MultiCurvePortfolioError::CurveCalibration {
                    group: g,
                    message: e.to_string(),
                }
            })?);
        }
        TapeScope::with_active(|t| {
            for &factor in &active.direct {
                let x = factor
                    .value(snapshot)
                    .ok_or_else(|| factor.out_of_range(trade_id))?;
                vars.push(t.input(x));
            }
            Ok::<_, MultiCurvePortfolioError>(())
        })?;
        let view = ActiveMarketView {
            active: &active,
            curves: &curves,
            direct: &vars[n_curve_vars..],
            trade_id,
            snapshot,
        };
        let (out, cash_unit) = price_trade_generic(trade, &view)?;
        if with_hessian {
            let (value, grad, hess) =
                TapeScope::with_active(|t| t.value_grad_and_hessian(&out, &vars));
            (value, grad, Some(hess), cash_unit)
        } else {
            let adj = TapeScope::gradient_from(out);
            let grad = vars.iter().map(|&v| adj.gradient(v)).collect();
            (out.val, grad, None, cash_unit)
        }
    };

    let value = value * cash_unit;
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
    if cash_unit != 1. {
        for delta in &mut local_quote_deltas {
            *delta *= cash_unit;
            if !delta.is_finite() {
                return Err(MultiCurvePortfolioError::Valuation {
                    trade_id,
                    message: "non-finite scaled quote delta".into(),
                });
            }
        }
    }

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
                let sym = h_local[(i, j)].midpoint(h_local[(j, i)]);
                h_local[(i, j)] = sym;
                h_local[(j, i)] = sym;
            }
        }
        if cash_unit != 1. {
            h_local *= cash_unit;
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
        npv: value,
        active,
        group_quote_lens,
        local_quote_deltas,
        local_quote_hessian,
    })
}

/// Evaluates a compiled Savine DSL path using exact per-event curve discount factors
/// $P_c(0, t_{\text{pay}})$ rather than collapsing each currency curve to one terminal zero rate.
fn evaluate_compiled_dsl_path_with_curves<T: Real>(
    compiled: &CompiledDslProgram,
    path_spots: &[T],
    curves: &[&DiscountCurve<T>],
    fx_spots: &[T],
) -> Result<T, ScriptDomainError> {
    let res = evaluate_compiled_dsl_path_with_df(compiled, path_spots, fx_spots, |ccy, dt| {
        if dt == 0.0 {
            return Ok(T::one());
        }
        let df = curves[ccy].discount_factor(dt);
        if !df.all_lanes_finite() || df.val() <= 0.0 {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "non-finite or non-positive discount factor for currency {ccy} at t={dt}"
            )));
        }
        Ok(df)
    })?;
    Ok(res.domestic_total)
}

#[test]
fn lifetime_counter_overflow_leaves_calibration_and_marks_intact() {
    let start = Date::from_ymd(2026, 2, 2).unwrap();
    let end = start.add_days(365);
    let group = MultiCurveGroupSpec::new("discount", 1).with_instrument(
        MultiCurveInstrument::Deposit {
            curve_idx: 0,
            start,
            end,
            day_counter: DayCounter::Act365Fixed,
        },
        0.04,
    );
    let market = MultiCurveMarketSnapshot {
        ref_date: start,
        curve_groups: vec![group],
        fx_spots: vec![1.2],
        ir_lgm_alphas: vec![],
        ir_lgm_reversions: vec![],
        fx_vols: vec![],
        correlations: vec![],
        eq_spots: vec![],
        eq_vols: vec![],
    };
    let trades = [MultiCurveTrade::FxForward {
        id: 1,
        dom_curve_group: 0,
        dom_disc_curve_idx: 0,
        for_curve_group: 0,
        for_disc_curve_idx: 0,
        fx_index: 0,
        foreign_notional: 100.,
        strike_rate: 1.1,
        maturity_date: end,
        curve_dc: DayCounter::Act365Fixed,
        long_foreign: true,
    }];
    let mut bumped = market.clone();
    bumped.curve_groups[0].quotes[0] += 0.01;
    for (groups, marks) in [(usize::MAX, 1), (1, usize::MAX)] {
        let mut dag = MultiCurvePortfolioDag::new();
        let original = dag.evaluate_portfolio(&trades, &market).unwrap();
        let curve = Arc::clone(&dag.cached_groups[0]);
        dag.total_curve_groups_rebuilt = groups;
        dag.total_trades_recomputed = marks;
        assert!(matches!(
            dag.evaluate_portfolio(&trades, &bumped),
            Err(MultiCurvePortfolioError::Numerical(_))
        ));
        assert!(Arc::ptr_eq(&dag.cached_groups[0], &curve));
        assert_eq!(dag.cached_trade_npv(1), Some(original.total_npv));
        let cached = dag.evaluate_portfolio(&trades, &market).unwrap();
        assert_eq!(
            (
                cached.last_curve_groups_rebuilt,
                cached.last_trades_recomputed
            ),
            (0, 0)
        );
        assert_eq!(
            (
                cached.total_curve_groups_rebuilt,
                cached.total_trades_recomputed
            ),
            (groups, marks)
        );
    }
}
