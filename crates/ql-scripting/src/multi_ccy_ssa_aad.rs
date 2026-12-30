//! Multi-currency curve/FX SSA lowering, 8-lane `F64x8` forward + reverse SoA AAD,
//! and differentiable Longstaff-Schwartz American Monte Carlo (`FullRegressionVjp`
//! and `FrozenPolicyDanskin`).

use crate::domain_passes::{
    AmcTargetKind, CompiledMultiAssetScript, ScriptDomainError, ScriptLoweringConfig,
    lower_to_compiled_multi_asset, scaled_divisor_adjoint, simd_smooth_barrier,
};
use crate::parser::{DslStmt, ScriptDslProgram, normalize_zero};
use crate::ssa_soa_amc::{
    Adjoints, AmcAadMode, RidgeFit, RidgeSeed, ScriptingCompileError, SsaOpcode,
    checked_simd_reduction, fit_ridge,
};
use core::simd::Select;
use core::simd::prelude::{SimdFloat, SimdPartialEq, SimdPartialOrd};
use ql_ad::F64x8;
use std::collections::HashSet;

/// Deterministic discount curve attached to a single currency during multi-currency SSA lowering.
#[derive(Clone, Debug, PartialEq)]
pub enum CurrencyDiscountCurve {
    /// Flat continuously compounded zero rate `r`, yielding `DF(t) = exp(-r * t)`.
    FlatRate(f64),
    /// Deterministic discount-factor pillar curve interpolated log-linearly in `time`
    /// with anchor `DF(0) = 1.0` and flat-forward extrapolation past the last pillar.
    LogLinearDfs { times: Vec<f64>, dfs: Vec<f64> },
}

impl CurrencyDiscountCurve {
    /// Validate curve pillars and finiteness.
    pub fn validate(&self) -> Result<(), ScriptDomainError> {
        match self {
            Self::FlatRate(r) => {
                if !r.is_finite() {
                    return Err(ScriptDomainError::InvalidEvaluationInput(
                        "currency discount rate must be finite".into(),
                    ));
                }
                Ok(())
            }
            Self::LogLinearDfs { times, dfs } => {
                if times.is_empty() || times.len() != dfs.len() {
                    return Err(ScriptDomainError::InvalidEvaluationInput(
                        "discount curve times and dfs must be non-empty and equally long".into(),
                    ));
                }
                let mut prev_t: Option<f64> = None;
                for (&t, &df) in times.iter().zip(dfs.iter()) {
                    if !t.is_finite() || t < 0.0 || prev_t.is_some_and(|p| t <= p) {
                        return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                            "discount curve times must be finite, non-negative, strictly increasing (got {t})"
                        )));
                    }
                    if !df.is_finite() || df <= 0.0 {
                        return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                            "discount factor must be finite and strictly positive, got {df}"
                        )));
                    }
                    prev_t = Some(t);
                }
                if times[0] == 0.0 && (dfs[0] - 1.0).abs() > 1e-12 {
                    return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                        "discount factor at t = 0 must be 1.0, got {}",
                        dfs[0]
                    )));
                }
                Ok(())
            }
        }
    }

    /// Evaluate the deterministic discount factor `DF(0, time)`.
    pub fn df(&self, time: f64) -> Result<f64, ScriptDomainError> {
        self.validate()?;
        if !time.is_finite() || time < 0.0 {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "discount time must be finite and non-negative, got {time}"
            )));
        }
        if time == 0.0 {
            return Ok(1.0);
        }
        let val = match self {
            Self::FlatRate(r) => (-r * time).exp(),
            Self::LogLinearDfs { times, dfs } => {
                let m = times.len();
                if time < times[0] {
                    (dfs[0].ln() * (time / times[0])).exp()
                } else if time == times[0] {
                    dfs[0]
                } else if time >= times[m - 1] {
                    if time == times[m - 1] {
                        dfs[m - 1]
                    } else if m == 1 {
                        if times[0] == 0.0 || dfs[0] == 1.0 {
                            1.0
                        } else {
                            (dfs[0].ln() * (time / times[0])).exp()
                        }
                    } else {
                        let (a, b) = (dfs[m - 2], dfs[m - 1]);
                        if a == b {
                            return Ok(b);
                        }
                        let last = b.ln();
                        // The last forward can magnify a lost ulp across many periods.
                        let diff = if (b - a).abs() <= 0.5 * a {
                            ((b - a) / a).ln_1p()
                        } else {
                            last - a.ln()
                        };
                        let dt = times[m - 1] - times[m - 2];
                        let extra = time - times[m - 1];
                        let slope = diff / dt;
                        let change = if slope.is_normal() {
                            slope * extra
                        } else {
                            diff * (extra / dt)
                        };
                        (last + change).exp()
                    }
                } else {
                    let hi = times.partition_point(|&tk| tk < time);
                    if times[hi] == time {
                        dfs[hi]
                    } else {
                        let lo = hi - 1;
                        let alpha = (time - times[lo]) / (times[hi] - times[lo]);
                        ((1.0 - alpha) * dfs[lo].ln() + alpha * dfs[hi].ln()).exp()
                    }
                }
            }
        };
        if !val.is_finite() || val <= 0.0 {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "evaluated non-finite or non-positive discount factor {val} at t={time}"
            )));
        }
        Ok(val)
    }
}

/// FX conversion binding for a currency (reporting currency per unit of that currency).
#[derive(Clone, Debug, PartialEq)]
pub enum FxRateSpec {
    /// Static spot FX conversion bound to one SSA slot per currency.
    Static(f64),
    /// Pathwise simulated FX conversion bound to one SSA slot per `(event_idx, currency_index)`.
    Pathwise { default_spot: f64 },
}

impl FxRateSpec {
    fn needs_slot(&self, currency: usize) -> bool {
        currency != 0 || !matches!(self, Self::Static(1.0))
    }

    #[inline]
    pub fn default_spot(&self) -> f64 {
        match *self {
            Self::Static(x) | Self::Pathwise { default_spot: x } => x,
        }
    }

    #[inline]
    pub fn is_pathwise(&self) -> bool {
        matches!(self, Self::Pathwise { .. })
    }

    pub fn validate(&self) -> Result<(), ScriptDomainError> {
        let spot = self.default_spot();
        if !spot.is_finite() || spot <= 0.0 {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "FX spot must be finite and strictly positive, got {spot}"
            )));
        }
        Ok(())
    }
}

/// Discounting convention for foreign cashflows converted via [`FxRateSpec::Pathwise`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PathwiseFxDiscounting {
    /// Convert foreign cashflows at event date `t_e` using pathwise `FX_c(t_e)` and
    /// discount foreign delay `T - t_e` on currency `c`'s curve and `[0, t_e]` on the base curve:
    /// `P_0(0, t_e) * (P_c(0, T) / P_c(0, t_e)) * FX_c(t_e)` (reduces to `P_0(0, T) * FX_c(T)`
    /// when `T == t_e`).
    #[default]
    DomesticAtEventDate,
    /// Multiply foreign-curve discounted cashflow `P_c(0, T)` directly by pathwise `FX_c(t_e)`.
    ForeignCurveDirect,
}

/// Environment supplying per-currency discount curves and FX conversion rules for
/// multi-currency SSA lowering.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCurrencyLoweringEnv {
    pub discount_curves: Vec<CurrencyDiscountCurve>,
    pub fx_specs: Vec<FxRateSpec>,
    pub pathwise_fx_discounting: PathwiseFxDiscounting,
}

impl MultiCurrencyLoweringEnv {
    pub fn new(
        discount_curves: Vec<CurrencyDiscountCurve>,
        fx_specs: Vec<FxRateSpec>,
    ) -> Result<Self, ScriptDomainError> {
        let env = Self {
            discount_curves,
            fx_specs,
            pathwise_fx_discounting: PathwiseFxDiscounting::default(),
        };
        env.validate()?;
        Ok(env)
    }

    /// Construct from flat continuous zero rates and static FX spots
    /// (`fx_spots[c]` = base/reporting currency per unit of currency `c`, with `fx_spots[0] = 1.0`).
    pub fn from_flat_rates_and_fx(
        discount_rates: &[f64],
        fx_spots: &[f64],
    ) -> Result<Self, ScriptDomainError> {
        let curves = discount_rates
            .iter()
            .copied()
            .map(CurrencyDiscountCurve::FlatRate)
            .collect();
        let fx_specs = fx_spots.iter().copied().map(FxRateSpec::Static).collect();
        Self::new(curves, fx_specs)
    }

    /// Construct from arbitrary discount curves and static FX spots.
    pub fn from_curves_and_static_fx(
        discount_curves: Vec<CurrencyDiscountCurve>,
        fx_spots: &[f64],
    ) -> Result<Self, ScriptDomainError> {
        let fx_specs = fx_spots.iter().copied().map(FxRateSpec::Static).collect();
        Self::new(discount_curves, fx_specs)
    }

    /// Mark `currency_index` as using per-event pathwise FX slots.
    pub fn with_pathwise_fx(mut self, currency_index: usize) -> Result<Self, ScriptDomainError> {
        let Some(spec) = self.fx_specs.get_mut(currency_index) else {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "currency_index {currency_index} out of range (num_currencies = {})",
                self.fx_specs.len()
            )));
        };
        *spec = FxRateSpec::Pathwise {
            default_spot: spec.default_spot(),
        };
        Ok(self)
    }

    pub fn with_pathwise_fx_discounting(mut self, convention: PathwiseFxDiscounting) -> Self {
        self.pathwise_fx_discounting = convention;
        self
    }

    #[inline]
    pub fn num_currencies(&self) -> usize {
        self.discount_curves.len()
    }

    pub fn validate(&self) -> Result<(), ScriptDomainError> {
        if self.discount_curves.is_empty() || self.discount_curves.len() != self.fx_specs.len() {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "MultiCurrencyLoweringEnv requires non-empty, equally sized curves and fx_specs"
                    .into(),
            ));
        }
        for curve in &self.discount_curves {
            curve.validate()?;
        }
        for fx in &self.fx_specs {
            fx.validate()?;
        }
        Ok(())
    }
}

/// Bound SSA input slot representing `DF(currency_index, discount_time)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscountFactorSlot {
    pub slot: usize,
    pub currency_index: usize,
    pub discount_time: f64,
    pub default_df: f64,
}

/// Bound SSA input slot representing an FX conversion rate (`event_idx = None` for static FX,
/// `Some(event_idx)` for pathwise FX at that event date).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxConversionSlot {
    pub slot: usize,
    pub currency_index: usize,
    pub event_idx: Option<usize>,
    pub default_fx: f64,
}

/// Deterministic layout of extra discount-factor and FX-conversion SSA slots appended after
/// the `num_events * num_assets` spot/fixing slots.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCurrencySlotLayout {
    pub num_currencies: usize,
    pub spot_slot_count: usize,
    pub df_slot_offset: usize,
    pub fx_slot_offset: usize,
    pub df_slots: Vec<DiscountFactorSlot>,
    pub fx_slots: Vec<FxConversionSlot>,
    pub pathwise_fx_discounting: PathwiseFxDiscounting,
}

impl MultiCurrencySlotLayout {
    #[inline]
    pub fn extra_slot_count(&self) -> usize {
        self.df_slots.len() + self.fx_slots.len()
    }

    #[inline]
    pub fn total_slot_count(&self) -> usize {
        self.spot_slot_count.saturating_add(self.extra_slot_count())
    }

    pub fn df_slot_index(&self, currency_index: usize, discount_time: f64) -> Option<usize> {
        let bits = normalize_zero(discount_time).to_bits();
        self.df_slots
            .iter()
            .find(|s| s.currency_index == currency_index && s.discount_time.to_bits() == bits)
            .map(|s| s.slot)
    }

    pub fn fx_slot_index(&self, event_idx: usize, currency_index: usize) -> Option<usize> {
        self.fx_slots
            .iter()
            .find(|s| {
                s.currency_index == currency_index
                    && (s.event_idx == Some(event_idx) || s.event_idx.is_none())
            })
            .map(|s| s.slot)
    }

    pub fn is_pathwise_fx(&self, currency_index: usize) -> bool {
        self.fx_slots
            .iter()
            .any(|s| s.currency_index == currency_index && s.event_idx.is_some())
    }

    // Both AAD entry points use the bound discount factors. A scalar path
    // supplies one-element rows, while a batch supplies one row per slot.
    // For pathwise FX slots (`event_idx.is_some()`), spot-FX delta scales each
    // pathwise slot adjoint by `fx_val / default_fx` so proportional spot bumps
    // `FX_c(t_e; X_0) = X_0 * (FX_c(t_e) / default_fx)` match `fx_currency_grads`.
    fn currency_grads<Row: AsRef<[f64]> + AsMut<[f64]> + Clone>(
        &self,
        grads: &[Row],
        inputs: &[Row],
        zero: Row,
    ) -> Result<(Vec<Row>, Vec<Row>), ScriptingCompileError> {
        let mut rates = vec![zero.clone(); self.num_currencies];
        let mut fx = vec![zero; self.num_currencies];
        for s in &self.df_slots {
            let dst = rates[s.currency_index].as_mut();
            let scale = -s.discount_time * s.default_df;
            for (out, &g) in dst.iter_mut().zip(grads[s.slot].as_ref()) {
                *out += if scale.is_normal() || s.discount_time == 0. {
                    g * scale
                } else {
                    let t = ql_ad::ScaledJetCoeff::from_f64(-s.discount_time);
                    ql_ad::sum_products(&[(t, [s.default_df, g])])
                };
            }
        }
        for s in &self.fx_slots {
            let dst = fx[s.currency_index].as_mut();
            if s.event_idx.is_some() {
                for ((out, &g), &fx_val) in dst
                    .iter_mut()
                    .zip(grads[s.slot].as_ref())
                    .zip(inputs[s.slot].as_ref())
                {
                    if fx_val == s.default_fx {
                        *out += g;
                    } else {
                        let ratio = fx_val / s.default_fx;
                        *out += if ratio.is_normal() {
                            g * ratio
                        } else {
                            (ql_ad::ScaledJetCoeff::from_f64(fx_val) * g / s.default_fx).to_f64()
                        };
                    }
                }
            } else {
                for (out, &g) in dst.iter_mut().zip(grads[s.slot].as_ref()) {
                    *out += g;
                }
            }
        }
        if rates
            .iter()
            .chain(&fx)
            .flat_map(AsRef::as_ref)
            .any(|g| !g.is_finite())
        {
            return Err(ScriptingCompileError::NonFinite("currency gradient"));
        }
        Ok((rates, fx))
    }
}

/// Structured single-path AAD result for a multi-currency compiled SSA script.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCurrencyPathAadResult {
    pub pv: f64,
    pub spot_grads: Vec<f64>,
    pub df_grads: Vec<f64>,
    pub zero_rate_grads: Vec<f64>,
    pub fx_grads: Vec<f64>,
    pub fx_currency_grads: Vec<f64>,
}

/// Structured SoA batch AAD result for a multi-currency compiled SSA script.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCurrencySoaAadResult {
    pub pvs: Vec<f64>,
    pub mean_pv: f64,
    pub spot_grads: Vec<Vec<f64>>,
    pub df_grads: Vec<Vec<f64>>,
    pub zero_rate_grads: Vec<Vec<f64>>,
    pub fx_grads: Vec<Vec<f64>>,
    pub fx_currency_grads: Vec<Vec<f64>>,
}

/// Deterministic row-major SIMD reduction of batch SoA AAD values and per-slot gradients.
#[derive(Clone, Debug, PartialEq)]
pub struct SimdSoaAadSummary {
    pub mean_pv: f64,
    pub mean_slot_grads: Vec<f64>,
}

/// Lower a multi-currency [`ScriptDslProgram`] into a [`CompiledMultiAssetScript`] using `env`.
pub fn lower_to_compiled_multi_currency(
    prog: &ScriptDslProgram,
    cfg: &ScriptLoweringConfig,
    env: &MultiCurrencyLoweringEnv,
) -> Result<CompiledMultiAssetScript, ScriptDomainError> {
    lower_to_compiled_multi_asset(prog, &cfg.clone().with_multi_currency(env.clone()))
}

pub(crate) fn collect_multi_currency_layout(
    prog: &ScriptDslProgram,
    env: &MultiCurrencyLoweringEnv,
    spot_slot_count: usize,
) -> Result<MultiCurrencySlotLayout, ScriptDomainError> {
    env.validate()?;
    let prog_ccy = prog.num_currencies();
    if env.num_currencies() < prog_ccy {
        return Err(ScriptDomainError::InvalidEvaluationInput(format!(
            "script references {prog_ccy} currencies, but MultiCurrencyLoweringEnv defines only {}",
            env.num_currencies()
        )));
    }

    let mut collector = SlotCollector::default();
    for (event_idx, ev) in prog.events.iter().enumerate() {
        collector.collect_stmts(&ev.statements, event_idx, ev.time, env)?;
    }

    let df_slot_offset = spot_slot_count;
    let mut df_slots = Vec::with_capacity(collector.df_keys.len());
    for (idx, (ccy, time)) in collector.df_keys.into_iter().enumerate() {
        df_slots.push(DiscountFactorSlot {
            slot: df_slot_offset + idx,
            currency_index: ccy,
            discount_time: time,
            default_df: env.discount_curves[ccy].df(time)?,
        });
    }

    let fx_slot_offset = df_slot_offset + df_slots.len();
    let fx_slots = collector
        .fx_keys
        .into_iter()
        .enumerate()
        .map(|(idx, (ev_opt, ccy))| FxConversionSlot {
            slot: fx_slot_offset + idx,
            currency_index: ccy,
            event_idx: ev_opt,
            default_fx: env.fx_specs[ccy].default_spot(),
        })
        .collect();

    Ok(MultiCurrencySlotLayout {
        num_currencies: env.num_currencies(),
        spot_slot_count,
        df_slot_offset,
        fx_slot_offset,
        df_slots,
        fx_slots,
        pathwise_fx_discounting: env.pathwise_fx_discounting,
    })
}

#[derive(Default)]
struct SlotCollector {
    df_keys: Vec<(usize, f64)>,
    df_seen: HashSet<(usize, u64)>,
    fx_keys: Vec<(Option<usize>, usize)>,
    fx_seen: HashSet<(Option<usize>, usize)>,
}

impl SlotCollector {
    fn push_df(&mut self, ccy: usize, t: f64) {
        let tn = normalize_zero(t);
        if self.df_seen.insert((ccy, tn.to_bits())) {
            self.df_keys.push((ccy, tn));
        }
    }

    fn push_fx(&mut self, event: usize, ccy: usize, spec: &FxRateSpec) {
        let key = (spec.is_pathwise().then_some(event), ccy);
        if spec.needs_slot(ccy) && self.fx_seen.insert(key) {
            self.fx_keys.push(key);
        }
    }

    fn collect_stmts(
        &mut self,
        stmts: &[DslStmt],
        event_idx: usize,
        event_time: f64,
        env: &MultiCurrencyLoweringEnv,
    ) -> Result<(), ScriptDomainError> {
        for stmt in stmts {
            match stmt {
                DslStmt::Assign { .. } => {}
                DslStmt::Pay {
                    currency_index,
                    discount_time,
                    ..
                }
                | DslStmt::Exercise {
                    currency_index,
                    discount_time,
                    ..
                } => {
                    let ccy = *currency_index;
                    if ccy >= env.num_currencies() {
                        return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                            "pay references currency_index {ccy}, available {}",
                            env.num_currencies()
                        )));
                    }
                    let fx_spec = &env.fx_specs[ccy];
                    self.push_fx(event_idx, ccy, fx_spec);
                    if ccy != 0
                        && fx_spec.is_pathwise()
                        && env.pathwise_fx_discounting == PathwiseFxDiscounting::DomesticAtEventDate
                    {
                        let pay_t = normalize_zero(*discount_time);
                        let ev_t = normalize_zero(event_time);
                        if pay_t.to_bits() == ev_t.to_bits() {
                            self.push_df(0, pay_t);
                        } else {
                            self.push_df(0, ev_t);
                            self.push_df(ccy, pay_t);
                            self.push_df(ccy, ev_t);
                        }
                    } else {
                        self.push_df(ccy, *discount_time);
                    }
                }
                DslStmt::Autocall { discount_time, .. } => {
                    self.push_df(0, *discount_time);
                    self.push_fx(event_idx, 0, &env.fx_specs[0]);
                }
                DslStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.collect_stmts(then_body, event_idx, event_time, env)?;
                    self.collect_stmts(else_body, event_idx, event_time, env)?;
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn load_lane_chunk(slice: &[f64], base: usize, lane_count: usize) -> F64x8 {
    if lane_count == 8 {
        F64x8::from_slice(&slice[base..base + 8])
    } else {
        let mut buf = [slice[base]; 8];
        buf[..lane_count].copy_from_slice(&slice[base..base + lane_count]);
        F64x8::from_array(buf)
    }
}

#[inline]
fn simd_exercise_pair(diff: F64x8, half_width: f64) -> (F64x8, F64x8) {
    let zero = F64x8::splat(0.);
    let w = simd_smooth_barrier(diff, zero, half_width);
    let no = F64x8::splat(1.) - w;
    if half_width == 0. {
        return (w, no);
    }
    let tail = diff.simd_gt(F64x8::splat(0.5 * half_width));
    (
        w,
        tail.select(simd_smooth_barrier(zero, diff, half_width), no),
    )
}

#[inline]
fn simd_smooth_barrier_vjp(diff: F64x8, half_width: f64, seed: F64x8) -> F64x8 {
    let zero = F64x8::splat(0.0);
    if half_width == 0.0 {
        return zero;
    }
    let hw = F64x8::splat(half_width);
    let in_band = diff.abs().simd_lt(hw);
    let g = ql_ad::smooth_c2_simd(diff, half_width).1 / hw;
    let mut result = in_band.select(g * seed, zero);
    let retry = in_band & !g.is_normal();
    if retry.any() {
        for (i, active) in retry.to_array().into_iter().enumerate() {
            if active {
                result[i] = crate::ssa_soa_amc::smooth_barrier_vjp(diff[i], half_width, seed[i]);
            }
        }
    }
    result
}

impl CompiledMultiAssetScript {
    fn require_mc_layout(&self) -> Result<&MultiCurrencySlotLayout, ScriptDomainError> {
        self.multi_currency.as_ref().ok_or_else(|| {
            ScriptDomainError::InvalidEvaluationInput(
                "script was not lowered with MultiCurrencyLoweringEnv".into(),
            )
        })
    }

    fn resolve_mc_defaults(
        &self,
        layout: &MultiCurrencySlotLayout,
        env: Option<&MultiCurrencyLoweringEnv>,
    ) -> Result<(Vec<f64>, Vec<f64>), ScriptDomainError> {
        // Assembly and adjoint unpacking both rely on contiguous spot, DF and FX blocks.
        if layout.num_currencies == 0
            || std::alloc::Layout::array::<Vec<f64>>(layout.num_currencies).is_err()
            || layout.spot_slot_count != self.num_spot_slots()
            || layout.df_slot_offset != layout.spot_slot_count
            || layout.fx_slot_offset != layout.df_slot_offset + layout.df_slots.len()
            || layout.df_slots.iter().enumerate().any(|(i, s)| {
                s.slot != layout.df_slot_offset + i
                    || s.currency_index >= layout.num_currencies
                    || !s.discount_time.is_finite()
                    || s.discount_time < 0.
                    || !s.default_df.is_finite()
                    || s.default_df <= 0.
            })
            || layout.fx_slots.iter().enumerate().any(|(i, s)| {
                s.slot != layout.fx_slot_offset + i
                    || s.currency_index >= layout.num_currencies
                    || s.event_idx.is_some_and(|event| event >= self.num_events)
                    || !s.default_fx.is_finite()
                    || s.default_fx <= 0.
            })
        {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "inconsistent multi-currency slot layout".into(),
            ));
        }
        if let Some(e) = env {
            e.validate()?;
            if e.num_currencies() < layout.num_currencies {
                return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                    "env defines {} currencies, script requires {}",
                    e.num_currencies(),
                    layout.num_currencies
                )));
            }
            // Domestic unit conversion was folded away during lowering.
            let missing_base = e.fx_specs[0].needs_slot(0)
                && layout.df_slots.iter().any(|s| s.currency_index == 0)
                && !layout.fx_slots.iter().any(|s| s.currency_index == 0);
            if missing_base
                || layout.fx_slots.iter().any(|slot| {
                    let pathwise = slot.event_idx.is_some();
                    pathwise != e.fx_specs[slot.currency_index].is_pathwise()
                        || pathwise
                            && slot.currency_index != 0
                            && layout.pathwise_fx_discounting != e.pathwise_fx_discounting
                })
            {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "changed FX bindings or discounting require recompiling the script".into(),
                ));
            }
        }
        let mut dfs = Vec::with_capacity(layout.df_slots.len());
        for s in &layout.df_slots {
            dfs.push(match env {
                Some(e) => e.discount_curves[s.currency_index].df(s.discount_time)?,
                None => s.default_df,
            });
        }
        let fxs = layout
            .fx_slots
            .iter()
            .map(|s| match env {
                Some(e) => e.fx_specs[s.currency_index].default_spot(),
                None => s.default_fx,
            })
            .collect();
        Ok((dfs, fxs))
    }

    fn assemble_path_inputs_inner(
        &self,
        spot_path: &[f64],
        env: Option<&MultiCurrencyLoweringEnv>,
        fx_overrides: Option<&[f64]>,
    ) -> Result<Vec<f64>, ScriptDomainError> {
        let spot_slots = self.num_spot_slots();
        if spot_path.len() != spot_slots || spot_path.iter().any(|x| !x.is_finite()) {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "spot_path must contain {spot_slots} finite values"
            )));
        }
        let Some(layout) = &self.multi_currency else {
            if env.is_some() || fx_overrides.is_some_and(|f| !f.is_empty()) {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "multi-currency overrides provided for single-currency compiled script".into(),
                ));
            }
            return Ok(spot_path.to_vec());
        };
        let (dfs, default_fxs) = self.resolve_mc_defaults(layout, env)?;
        let mut inputs = Vec::with_capacity(layout.total_slot_count());
        inputs.extend_from_slice(spot_path);
        inputs.extend_from_slice(&dfs);
        if let Some(fxs) = fx_overrides {
            if fxs.len() != layout.fx_slots.len() || fxs.iter().any(|x| !x.is_finite() || *x <= 0.0)
            {
                return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                    "fx_overrides must contain {} finite positive values",
                    layout.fx_slots.len()
                )));
            }
            inputs.extend_from_slice(fxs);
        } else {
            inputs.extend_from_slice(&default_fxs);
        }
        Ok(inputs)
    }

    fn assemble_soa_inputs_inner(
        &self,
        spot_slices: &[&[f64]],
        env: Option<&MultiCurrencyLoweringEnv>,
        fx_slices: Option<&[&[f64]]>,
    ) -> Result<Vec<Vec<f64>>, ScriptDomainError> {
        let spot_slots = self.num_spot_slots();
        let n_paths = spot_slices.first().map_or(0, |s| s.len());
        if n_paths == 0
            || spot_slices.len() != spot_slots
            || spot_slices.iter().any(|s| s.len() != n_paths)
            || spot_slices.iter().any(|s| s.iter().any(|v| !v.is_finite()))
        {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "spot_slices must be non-empty, finite, equally long, and match num_spot_slots"
                    .into(),
            ));
        }
        let Some(layout) = &self.multi_currency else {
            if env.is_some() || fx_slices.is_some_and(|f| !f.is_empty()) {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "multi-currency overrides provided for single-currency compiled script".into(),
                ));
            }
            return Ok(spot_slices.iter().map(|s| s.to_vec()).collect());
        };
        let (dfs, default_fxs) = self.resolve_mc_defaults(layout, env)?;
        let mut out = Vec::with_capacity(layout.total_slot_count());
        out.extend(spot_slices.iter().map(|s| s.to_vec()));
        out.extend(dfs.into_iter().map(|df| vec![df; n_paths]));
        if let Some(fxs) = fx_slices {
            if fxs.len() != layout.fx_slots.len()
                || fxs.iter().any(|s| s.len() != n_paths)
                || fxs
                    .iter()
                    .any(|s| s.iter().any(|v| !v.is_finite() || *v <= 0.0))
            {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "fx_slices must match bound fx_slots count, path length, and be finite positive"
                        .into(),
                ));
            }
            out.extend(fxs.iter().map(|s| s.to_vec()));
        } else {
            out.extend(default_fxs.into_iter().map(|fx| vec![fx; n_paths]));
        }
        Ok(out)
    }

    /// Assemble a full single-path slot vector (`[spots..., dfs..., fxs...]`) using bound defaults.
    pub fn assemble_path_inputs(
        &self,
        spot_path: &[f64],
        fx_overrides: Option<&[f64]>,
    ) -> Result<Vec<f64>, ScriptDomainError> {
        self.assemble_path_inputs_inner(spot_path, None, fx_overrides)
    }

    /// Assemble a full single-path slot vector using updated curves/FX from `env` without re-lowering.
    pub fn assemble_path_inputs_with_env(
        &self,
        spot_path: &[f64],
        env: &MultiCurrencyLoweringEnv,
        fx_overrides: Option<&[f64]>,
    ) -> Result<Vec<f64>, ScriptDomainError> {
        self.assemble_path_inputs_inner(spot_path, Some(env), fx_overrides)
    }

    /// Assemble owned SoA slot buffers (`[spots..., dfs..., fxs...]`) for batch SIMD evaluation.
    pub fn assemble_soa_inputs(
        &self,
        spot_slices: &[&[f64]],
        fx_slices: Option<&[&[f64]]>,
    ) -> Result<Vec<Vec<f64>>, ScriptDomainError> {
        self.assemble_soa_inputs_inner(spot_slices, None, fx_slices)
    }

    /// Assemble owned SoA slot buffers using updated curves/FX from `env`.
    pub fn assemble_soa_inputs_with_env(
        &self,
        spot_slices: &[&[f64]],
        env: &MultiCurrencyLoweringEnv,
        fx_slices: Option<&[&[f64]]>,
    ) -> Result<Vec<Vec<f64>>, ScriptDomainError> {
        self.assemble_soa_inputs_inner(spot_slices, Some(env), fx_slices)
    }

    /// Evaluate a single path of a multi-currency compiled SSA script in reporting currency.
    pub fn eval_multi_ccy_path(
        &self,
        spot_path: &[f64],
        fx_overrides: Option<&[f64]>,
    ) -> Result<f64, ScriptDomainError> {
        let inputs = self.assemble_path_inputs(spot_path, fx_overrides)?;
        Ok(self.eval_path(&inputs)?)
    }

    /// Evaluate a single path and unpack spot, discount-factor, continuous zero-rate, and FX AAD.
    pub fn eval_multi_ccy_path_aad(
        &self,
        spot_path: &[f64],
        fx_overrides: Option<&[f64]>,
    ) -> Result<MultiCurrencyPathAadResult, ScriptDomainError> {
        let layout = self.require_mc_layout()?;
        let inputs = self.assemble_path_inputs(spot_path, fx_overrides)?;
        let (pv, mut spot_grads) = self.eval_path_aad(&inputs)?;
        let (rates, fx) = layout.currency_grads(
            spot_grads.as_chunks::<1>().0,
            inputs.as_chunks::<1>().0,
            [0.],
        )?;
        let fx_grads = spot_grads.split_off(layout.fx_slot_offset);
        let df_grads = spot_grads.split_off(layout.df_slot_offset);
        Ok(MultiCurrencyPathAadResult {
            pv,
            spot_grads,
            df_grads,
            zero_rate_grads: rates.into_flattened(),
            fx_grads,
            fx_currency_grads: fx.into_flattened(),
        })
    }

    /// Evaluate an SoA batch via 8-lane `F64x8` AAD and unpack structured multi-currency sensitivities.
    pub fn eval_multi_ccy_soa_aad(
        &self,
        spot_slices: &[&[f64]],
        fx_slices: Option<&[&[f64]]>,
    ) -> Result<MultiCurrencySoaAadResult, ScriptDomainError> {
        let layout = self.require_mc_layout()?;
        let inputs = self.assemble_soa_inputs(spot_slices, fx_slices)?;
        let refs: Vec<&[f64]> = inputs.iter().map(Vec::as_slice).collect();
        let (pvs, mut spot_grads) = self.eval_f64x8_aad(&refs)?;
        let n_paths = pvs.len();
        let mean_pv = checked_simd_reduction(&pvs, |sum| sum / n_paths as f64)?;
        let (zero_rate_grads, fx_currency_grads) =
            layout.currency_grads(&spot_grads, &inputs, vec![0.; n_paths])?;
        let fx_grads = spot_grads.split_off(layout.fx_slot_offset);
        let df_grads = spot_grads.split_off(layout.df_slot_offset);
        Ok(MultiCurrencySoaAadResult {
            pvs,
            mean_pv,
            spot_grads,
            df_grads,
            zero_rate_grads,
            fx_grads,
            fx_currency_grads,
        })
    }

    /// 8-lane portable-SIMD (`F64x8`) forward + reverse SoA AAD over all SSA input slots
    /// (spot/fixing, and bound DF/FX slots for multi-currency scripts), handling arbitrary
    /// `n_paths` including tail remainders (`n_paths % 8 != 0`).
    pub fn eval_f64x8_aad(
        &self,
        asset_slices: &[&[f64]],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), ScriptingCompileError> {
        self.eval_f64x8_aad_core(asset_slices, None)
    }

    /// 8-lane portable-SIMD (`F64x8`) forward + reverse SoA AAD seeded with per-path
    /// upstream output adjoints `upstream_adjoints[path]`.
    pub fn eval_f64x8_aad_with_adjoints(
        &self,
        asset_slices: &[&[f64]],
        upstream_adjoints: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), ScriptingCompileError> {
        self.eval_f64x8_aad_core(asset_slices, Some(upstream_adjoints))
    }

    /// Evaluate batch SoA AAD via [`Self::eval_f64x8_aad`] and apply deterministic row-major
    /// SIMD reductions to compute `(mean_pv, mean_slot_grads)`.
    pub fn eval_f64x8_aad_mean(
        &self,
        asset_slices: &[&[f64]],
    ) -> Result<SimdSoaAadSummary, ScriptingCompileError> {
        let (pvs, grads) = self.eval_f64x8_aad(asset_slices)?;
        let inv_n = 1.0 / (pvs.len() as f64);
        let normalize = |sum| sum * inv_n;
        Ok(SimdSoaAadSummary {
            mean_pv: checked_simd_reduction(&pvs, normalize)?,
            mean_slot_grads: grads
                .iter()
                .map(|g| checked_simd_reduction(g, normalize))
                .collect::<Result<_, _>>()?,
        })
    }

    pub(crate) fn forward_simd_registers(
        &self,
        asset_slices: &[&[f64]],
        base: usize,
        lane_count: usize,
        regs: &mut [F64x8],
    ) -> Result<F64x8, ScriptingCompileError> {
        self.forward_simd_registers_amc(asset_slices, base, lane_count, regs, None, None)
    }

    fn forward_simd_registers_amc(
        &self,
        asset_slices: &[&[f64]],
        base: usize,
        lane_count: usize,
        regs: &mut [F64x8],
        amc_betas: Option<&[Option<Vec<f64>>]>,
        exercise_mask: Option<&[bool]>,
    ) -> Result<F64x8, ScriptingCompileError> {
        let zero = F64x8::splat(0.0);
        for (pc, op) in self.ssa.instructions.iter().enumerate() {
            match *op {
                SsaOpcode::Const(v) => regs[pc] = F64x8::splat(v),
                SsaOpcode::Asset(i) => {
                    regs[pc] = load_lane_chunk(asset_slices[i], base, lane_count);
                }
                SsaOpcode::Fixing { asset, fixing } => {
                    let slot = self.slot_index(fixing, asset);
                    regs[pc] = load_lane_chunk(asset_slices[slot], base, lane_count);
                }
                SsaOpcode::Var(_) => regs[pc] = zero,
                SsaOpcode::Continuation { dst, continuation } => {
                    let id = continuation as usize;
                    let Some(betas) = amc_betas else {
                        if !self.amc_nodes.is_empty() {
                            return Err(ScriptingCompileError::InvalidInput(
                                "Continuation opcode requires fitted AmcCg betas (use eval_amc_cg_aad / eval_amc_cg_with_betas)"
                                    .into(),
                            ));
                        }
                        regs[dst as usize] = zero;
                        continue;
                    };
                    let Some(node) = self.amc_nodes.get(id) else {
                        return Err(ScriptingCompileError::InvalidInput(format!(
                            "unknown AMC continuation node {id}"
                        )));
                    };
                    if let Some(Some(beta)) = betas.get(id) {
                        if beta.len() != node.basis_regs.len() {
                            return Err(ScriptingCompileError::InvalidInput(format!(
                                "AMC node {id} expects {} basis coefficients, got {}",
                                node.basis_regs.len(),
                                beta.len()
                            )));
                        }
                        let mut acc = zero;
                        for (&b_reg, &coef) in node.basis_regs.iter().zip(beta.iter()) {
                            acc += regs[b_reg as usize] * F64x8::splat(coef);
                        }
                        regs[dst as usize] = acc;
                    } else if matches!(node.target_kind, AmcTargetKind::DirectReg(_)) {
                        // This pass only needs the target and basis of the next fit.
                        // Consumers of an unfitted expectation may not be defined at zero.
                        break;
                    } else {
                        regs[dst as usize] = zero;
                    }
                }
                SsaOpcode::Add { dst, a, b } => {
                    regs[dst as usize] = if exercise_mask.is_some_and(|fz| fz[dst as usize]) {
                        zero
                    } else {
                        regs[a as usize] + regs[b as usize]
                    };
                }
                SsaOpcode::Sub { dst, a, b } => {
                    regs[dst as usize] = if exercise_mask.is_some_and(|mask| mask[dst as usize]) {
                        // Disable exercise for training by forcing the margin
                        // below the band for both the payment and survival.
                        F64x8::splat(-f64::MAX)
                    } else {
                        let diff = regs[a as usize] - regs[b as usize];
                        if !diff.is_finite().all()
                            && self.amc_nodes.iter().any(|node| {
                                self.exercise_registers(node.target_kind)
                                    .is_some_and(|(m, _)| m == dst as usize)
                            })
                        {
                            diff.simd_clamp(F64x8::splat(-f64::MAX), F64x8::splat(f64::MAX))
                        } else {
                            diff
                        }
                    };
                }
                SsaOpcode::Mul { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize] * regs[b as usize];
                }
                SsaOpcode::Div { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize] / regs[b as usize];
                }
                SsaOpcode::Max { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].simd_max(regs[b as usize]);
                }
                SsaOpcode::Min { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].simd_min(regs[b as usize]);
                }
                SsaOpcode::Ln { dst, x } => {
                    regs[dst as usize] =
                        F64x8::from_array(regs[x as usize].to_array().map(f64::ln));
                }
                SsaOpcode::Exp { dst, x } => {
                    regs[dst as usize] =
                        F64x8::from_array(regs[x as usize].to_array().map(f64::exp));
                }
                SsaOpcode::Sqrt { dst, x } => {
                    regs[dst as usize] =
                        F64x8::from_array(regs[x as usize].to_array().map(f64::sqrt));
                }
                SsaOpcode::Abs { dst, x } => {
                    regs[dst as usize] = regs[x as usize].abs();
                }
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] =
                        simd_smooth_barrier(regs[x as usize], F64x8::splat(threshold), half_width);
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] =
                        simd_smooth_barrier(regs[x as usize], regs[threshold as usize], half_width);
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    let iv = regs[intrinsic as usize];
                    let cv = regs[continuation as usize];
                    let (w, survive) = simd_exercise_pair(iv - cv, half_width);
                    regs[dst as usize] = w * iv + survive * cv;
                }
            }
        }

        // A later min/max can mask a non-finite register. Exclude padding lanes.
        let live_lanes = (1_u64 << lane_count) - 1;
        if regs
            .iter()
            .any(|r| (!r.is_finite()).to_bitmask() & live_lanes != 0)
        {
            return Err(ScriptingCompileError::NonFinite("SSA register"));
        }
        Ok(regs[self.ssa.outputs[0] as usize])
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_simd_chunk_amc(
        &self,
        regs: &[F64x8],
        bar_regs: &mut Adjoints<F64x8>,
        bar_slots: &mut [F64x8],
        lane_count: usize,
        amc_betas: Option<&[Option<Vec<f64>>]>,
        exercise_mask: Option<&[bool]>,
        mut caches: Option<&mut [Option<CachedAmcNodeFit>]>,
    ) {
        let zero = F64x8::splat(0.0);
        let one = F64x8::splat(1.0);
        let neg_one = F64x8::splat(-1.0);
        let half = F64x8::splat(0.5);

        for (pc, op) in self.ssa.instructions.iter().enumerate().rev() {
            match *op {
                SsaOpcode::Const(_) | SsaOpcode::Var(_) => {}
                SsaOpcode::Continuation { dst, continuation } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    let id = continuation as usize;
                    if let (Some(node), Some(Some(beta))) =
                        (self.amc_nodes.get(id), amc_betas.and_then(|b| b.get(id)))
                    {
                        let bar_arr = bar.to_array();
                        for (j, (&b_reg, &coef)) in
                            node.basis_regs.iter().zip(beta.iter()).enumerate()
                        {
                            bar_regs.add(
                                b_reg as usize,
                                active.select(bar * F64x8::splat(coef), zero),
                            );
                            if let Some(ref mut caches) = caches {
                                let cache = caches[id].as_mut().unwrap();
                                let phi_arr = regs[b_reg as usize].to_array();
                                let mut acc = 0.0;
                                for lane in 0..lane_count {
                                    acc += cache.regression.coefficient_seed(
                                        j,
                                        bar_arr[lane],
                                        phi_arr[lane],
                                    );
                                }
                                cache.bar_beta[j] += acc;
                            }
                        }
                    }
                }
                SsaOpcode::Asset(i) => bar_slots[i] += bar_regs.value(pc),
                SsaOpcode::Fixing { asset, fixing } => {
                    bar_slots[self.slot_index(fixing, asset)] += bar_regs.value(pc);
                }
                SsaOpcode::Add { dst, a, b } => {
                    if exercise_mask.is_some_and(|fz| fz[dst as usize]) {
                        continue;
                    }
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    bar_regs.add(a as usize, bar);
                    bar_regs.add(b as usize, bar);
                }
                SsaOpcode::Sub { dst, a, b } => {
                    if a == b || exercise_mask.is_some_and(|fz| fz[dst as usize]) {
                        continue;
                    }
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    bar_regs.add(a as usize, bar);
                    bar_regs.add(b as usize, -bar);
                }
                SsaOpcode::Mul { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    let ra = regs[a as usize];
                    let rb = regs[b as usize];
                    bar_regs.add(a as usize, active.select(bar * rb, zero));
                    bar_regs.add(b as usize, active.select(bar * ra, zero));
                }
                SsaOpcode::Div { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if a == b || !active.any() {
                        continue;
                    }
                    let ra = regs[a as usize];
                    let rb = regs[b as usize];
                    bar_regs.add(a as usize, active.select(bar / rb, zero));
                    let active_b = active & ra.simd_ne(zero);
                    let rb2 = rb * rb;
                    let wb = -ra / rb2;
                    let mut update = bar * wb;
                    let retry = active_b & !(rb2.is_normal() & wb.is_normal());
                    if retry.any() {
                        for (lane, retry) in retry.to_array().into_iter().enumerate() {
                            if retry {
                                update[lane] =
                                    scaled_divisor_adjoint(bar[lane], ra[lane], rb[lane]);
                            }
                        }
                    }
                    bar_regs.add(b as usize, active_b.select(update, zero));
                }
                SsaOpcode::Max { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    let take_a = regs[a as usize].simd_ge(regs[b as usize]);
                    bar_regs.add(a as usize, take_a.select(bar, zero));
                    bar_regs.add(b as usize, take_a.select(zero, bar));
                }
                SsaOpcode::Min { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    let take_a = regs[a as usize].simd_le(regs[b as usize]);
                    bar_regs.add(a as usize, take_a.select(bar, zero));
                    bar_regs.add(b as usize, take_a.select(zero, bar));
                }
                SsaOpcode::Ln { dst, x } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    bar_regs.add(x as usize, active.select(bar / regs[x as usize], zero));
                }
                SsaOpcode::Exp { dst, x } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    bar_regs.add(x as usize, active.select(bar * regs[dst as usize], zero));
                }
                SsaOpcode::Sqrt { dst, x } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    let root = regs[dst as usize];
                    let inv = root.simd_eq(zero).select(zero, half / root);
                    bar_regs.add(x as usize, active.select(bar * inv, zero));
                }
                SsaOpcode::Abs { dst, x } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    let rx = regs[x as usize];
                    let sgn = rx.simd_ge(zero).select(one, neg_one);
                    bar_regs.add(x as usize, active.select(bar * sgn, zero));
                }
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if half_width == 0.0 || !active.any() {
                        continue;
                    }
                    let diff = regs[x as usize] - F64x8::splat(threshold);
                    let bg = simd_smooth_barrier_vjp(diff, half_width, bar);
                    bar_regs.add(x as usize, active.select(bg, zero));
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if x == threshold || half_width == 0.0 || !active.any() {
                        continue;
                    }
                    let diff = regs[x as usize] - regs[threshold as usize];
                    let bg = simd_smooth_barrier_vjp(diff, half_width, bar);
                    bar_regs.add(x as usize, active.select(bg, zero));
                    bar_regs.add(threshold as usize, active.select(-bg, zero));
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    let bar = bar_regs.value(dst as usize);
                    let active = bar.simd_ne(zero);
                    if !active.any() {
                        continue;
                    }
                    let diff = regs[intrinsic as usize] - regs[continuation as usize];
                    let (w, survive) = simd_exercise_pair(diff, half_width);
                    let dw_diff = simd_smooth_barrier_vjp(diff, half_width, diff);
                    bar_regs.add(intrinsic as usize, active.select(bar * (w + dw_diff), zero));
                    bar_regs.add(
                        continuation as usize,
                        active.select(bar * (survive - dw_diff), zero),
                    );
                }
            }
        }
    }

    fn eval_f64x8_aad_core(
        &self,
        asset_slices: &[&[f64]],
        upstream_adjoints: Option<&[f64]>,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), ScriptingCompileError> {
        let (slots, n_paths) = self.validate_soa(asset_slices)?;
        if let Some(adj) = upstream_adjoints {
            if adj.len() != n_paths {
                return Err(ScriptingCompileError::InvalidInput(
                    "upstream adjoint length must match path count".into(),
                ));
            }
            if adj.iter().any(|v| !v.is_finite()) {
                return Err(ScriptingCompileError::NonFinite("upstream adjoint"));
            }
        }

        let zero = F64x8::splat(0.0);
        let one = F64x8::splat(1.0);
        let out_reg = self.ssa.outputs[0] as usize;
        let mut pvs = vec![0.0; n_paths];
        let mut grads_by_slot = vec![vec![0.0; n_paths]; slots];
        let mut regs = vec![zero; self.ssa.registers];
        let mut bar_regs = Adjoints::<F64x8>::new(self);
        let mut bar_slots = vec![zero; slots];

        let mut base = 0usize;
        while base < n_paths {
            let lane_count = (n_paths - base).min(8);
            let out_arr = self
                .forward_simd_registers(asset_slices, base, lane_count, &mut regs)?
                .to_array();
            pvs[base..base + lane_count].copy_from_slice(&out_arr[..lane_count]);

            bar_regs.clear();
            bar_slots.fill(zero);
            bar_regs.add(
                out_reg,
                match upstream_adjoints {
                    Some(adj) => load_lane_chunk(adj, base, lane_count),
                    None => one,
                },
            );

            self.reverse_simd_chunk_amc(
                &regs,
                &mut bar_regs,
                &mut bar_slots,
                lane_count,
                None,
                None,
                None,
            );

            for slot in 0..slots {
                let g_arr = bar_slots[slot].to_array();
                if g_arr[..lane_count].iter().any(|g| !g.is_finite()) {
                    return Err(ScriptingCompileError::NonFinite("SSA reverse gradient"));
                }
                grads_by_slot[slot][base..base + lane_count].copy_from_slice(&g_arr[..lane_count]);
            }
            base += lane_count;
        }
        Ok((pvs, grads_by_slot))
    }
}

/// Output of two-pass out-of-sample `AmcCg` LSMC valuation and 8-lane `F64x8` AAD for a
/// [`CompiledMultiAssetScript`] containing `DslExpr::CondExp` and/or `DslStmt::Exercise`.
#[derive(Clone, Debug, PartialEq)]
pub struct AmcCgAadResult {
    pub eval_pvs: Vec<f64>,
    pub mean_pv: f64,
    pub std_err: f64,
    pub regression_betas: Vec<Vec<f64>>,
    pub d_eval_slots: Vec<Vec<f64>>,
    pub d_train_slots: Vec<Vec<f64>>,
    pub d_eval_slots_total: Vec<f64>,
    pub d_train_slots_total: Vec<f64>,
}

struct CachedAmcNodeFit {
    phi_train: Vec<f64>,
    y_train: Vec<f64>,
    regression: RidgeFit<f64>,
    bar_beta: Vec<f64>,
    alive_train: Vec<f64>,
}

type FittedAmcCache = (Vec<Option<Vec<f64>>>, Vec<Option<CachedAmcNodeFit>>);

impl CompiledMultiAssetScript {
    // Conditional expectations follow expression order. Exercise dates roll backward.
    fn amc_fit_order(&self) -> impl DoubleEndedIterator<Item = usize> + '_ {
        let ids = 0..self.amc_nodes.len();
        let direct =
            |&i: &usize| matches!(self.amc_nodes[i].target_kind, AmcTargetKind::DirectReg(_));
        ids.clone()
            .filter(direct)
            .chain(ids.rev().filter(move |i| !direct(i)))
    }

    // valid_amc_target verifies the exercise barrier and its dedicated
    // payoff-minus-continuation subtraction before any training or replay.
    fn exercise_registers(&self, target: AmcTargetKind) -> Option<(usize, usize)> {
        let AmcTargetKind::ExerciseFuture {
            pv_before_reg,
            weight_reg,
            ..
        } = target
        else {
            return None;
        };
        let SsaOpcode::SmoothBarrier { x, .. } = self.ssa.instructions[weight_reg as usize] else {
            unreachable!("validated exercise weight");
        };
        Some((x as usize, pv_before_reg as usize))
    }

    fn exercise_mask(&self, reset_prior_cash: bool) -> Vec<bool> {
        let mut mask = vec![false; self.ssa.registers];
        for node in &self.amc_nodes {
            if let Some((margin, cash)) = self.exercise_registers(node.target_kind) {
                mask[margin] = true;
                mask[cash] = reset_prior_cash;
            }
        }
        mask
    }

    fn fit_amc_cg_cached(
        &self,
        train_slices: &[&[f64]],
        ridge: f64,
        cache_vjp: bool,
    ) -> Result<FittedAmcCache, ScriptingCompileError> {
        let (_, n_train) = self.validate_soa(train_slices)?;
        if !ridge.is_finite() || ridge < 0.0 {
            return Err(ScriptingCompileError::InvalidInput(
                "AMC ridge regularization must be finite and non-negative".into(),
            ));
        }
        let n_nodes = self.amc_nodes.len();
        let mut betas = vec![None; n_nodes];
        let mut caches: Vec<_> = (0..n_nodes).map(|_| None).collect();
        if n_nodes == 0 {
            return Ok((betas, caches));
        }

        let mut mask = self.exercise_mask(true);
        let mut regs = vec![F64x8::splat(0.0); self.ssa.registers];
        for id in self.amc_fit_order() {
            let node = &self.amc_nodes[id];
            let k = node.basis_regs.len();
            let len = n_train.checked_mul(k).ok_or_else(|| {
                ScriptingCompileError::InvalidInput("AMC design matrix too large".into())
            })?;
            let mut phi = Vec::new();
            phi.try_reserve_exact(len).map_err(|_| {
                ScriptingCompileError::InvalidInput("AMC design matrix too large".into())
            })?;
            phi.resize(len, 0.);
            let mut y = vec![0.0; n_train];
            let mut alive_train = Vec::new();
            for base in (0..n_train).step_by(8) {
                let lanes = (n_train - base).min(8);
                let total = self.forward_simd_registers_amc(
                    train_slices,
                    base,
                    lanes,
                    &mut regs,
                    Some(&betas),
                    Some(&mask),
                )?;
                // Regress surviving cash on the survival-weighted basis, without dividing
                // by survival on knocked-out or nearly knocked-out paths.
                let (target, alive) = match node.target_kind {
                    AmcTargetKind::DirectReg(target) => (regs[target as usize], F64x8::splat(1.)),
                    AmcTargetKind::ExerciseFuture {
                        alive_before_reg, ..
                    } => {
                        let alive = regs[alive_before_reg as usize];
                        if cache_vjp {
                            alive_train.extend_from_slice(&alive.as_array()[..lanes]);
                        }
                        (total, alive)
                    }
                };
                y[base..base + lanes].copy_from_slice(&target.as_array()[..lanes]);
                for (j, &b_reg) in node.basis_regs.iter().enumerate() {
                    let feature = alive * regs[b_reg as usize];
                    for lane in 0..lanes {
                        phi[(base + lane) * k + j] = feature[lane];
                    }
                }
            }
            let fit = fit_ridge(&phi, &y, n_train, k, ridge)?;
            let beta = fit.coefficients()?;
            if cache_vjp {
                caches[id] = Some(CachedAmcNodeFit {
                    phi_train: phi,
                    y_train: y,
                    regression: fit,
                    bar_beta: vec![0.; k],
                    alive_train,
                });
            }
            betas[id] = Some(beta);
            if let Some((margin, cash)) = self.exercise_registers(node.target_kind) {
                mask[margin] = false;
                mask[cash] = false;
            }
        }
        Ok((betas, caches))
    }

    /// Pass 1 (training): fit LSMC continuation regression coefficients for all
    /// `DslExpr::CondExp` and `DslStmt::Exercise` nodes on `train_slices`.
    pub fn fit_amc_cg(
        &self,
        train_slices: &[&[f64]],
        ridge: f64,
    ) -> Result<Vec<Vec<f64>>, ScriptingCompileError> {
        let (betas, _) = self.fit_amc_cg_cached(train_slices, ridge, false)?;
        Ok(betas.into_iter().map(|b| b.unwrap_or_default()).collect())
    }

    /// Pass 2 (primal pricing): evaluate an out-of-sample batch `eval_slices` in 8-lane
    /// `F64x8` SIMD using previously fitted continuation coefficients `betas`.
    pub fn eval_amc_cg_with_betas(
        &self,
        eval_slices: &[&[f64]],
        betas: &[Vec<f64>],
    ) -> Result<Vec<f64>, ScriptingCompileError> {
        let (_, n_eval) = self.validate_soa(eval_slices)?;
        if betas.len() != self.amc_nodes.len() {
            return Err(ScriptingCompileError::InvalidInput(format!(
                "expected {} AMC beta vectors, got {}",
                self.amc_nodes.len(),
                betas.len()
            )));
        }
        let opt_betas: Vec<Option<Vec<f64>>> = betas.iter().cloned().map(Some).collect();
        let mut pvs = vec![0.0; n_eval];
        let mut regs = vec![F64x8::splat(0.0); self.ssa.registers];
        let mut base = 0usize;
        while base < n_eval {
            let lane_count = (n_eval - base).min(8);
            let out_arr = self
                .forward_simd_registers_amc(
                    eval_slices,
                    base,
                    lane_count,
                    &mut regs,
                    Some(&opt_betas),
                    None,
                )?
                .to_array();
            pvs[base..base + lane_count].copy_from_slice(&out_arr[..lane_count]);
            base += lane_count;
        }
        Ok(pvs)
    }

    /// Two-pass out-of-sample `AmcCg` LSMC valuation and 8-lane `F64x8` AAD for scripts
    /// containing `DslExpr::CondExp` (`E(expr | b1, ...)`) and/or `DslStmt::Exercise`:
    ///
    /// - Pass 1 fits ridge regression continuation coefficients on `train_slices`.
    /// - Pass 2 prices `eval_slices` out-of-sample in 8-lane `F64x8` SIMD and computes
    ///   reverse-mode AAD sensitivities in either [`AmcAadMode::FrozenPolicyDanskin`]
    ///   or [`AmcAadMode::FullRegressionVjp`].
    pub fn eval_amc_cg_aad(
        &self,
        train_slices: &[&[f64]],
        eval_slices: &[&[f64]],
        ridge: f64,
        mode: AmcAadMode,
    ) -> Result<AmcCgAadResult, ScriptingCompileError> {
        let (slots, n_train) = self.validate_soa(train_slices)?;
        let (eval_slots, n_eval) = self.validate_soa(eval_slices)?;
        if slots != eval_slots {
            return Err(ScriptingCompileError::InvalidPath(
                "train and eval SoA slot counts must match".into(),
            ));
        }

        let (mut betas, mut caches) =
            self.fit_amc_cg_cached(train_slices, ridge, mode == AmcAadMode::FullRegressionVjp)?;
        let n_nodes = self.amc_nodes.len();
        let zero = F64x8::splat(0.0);
        let out_reg = self.ssa.outputs[0] as usize;
        let inv_n_eval = 1.0 / (n_eval as f64);

        let freeze_exercise_barriers =
            (mode == AmcAadMode::FrozenPolicyDanskin).then(|| self.exercise_mask(false));

        // Pass 2: out-of-sample forward + reverse 8-lane SIMD sweep on eval_slices.
        let mut eval_pvs = vec![0.0; n_eval];
        let mut d_eval_slots = vec![vec![0.0; n_eval]; slots];
        let mut regs = vec![zero; self.ssa.registers];
        let mut bar_regs = Adjoints::<F64x8>::new(self);
        let mut bar_slots = vec![zero; slots];

        let mut base = 0usize;
        while base < n_eval {
            let lane_count = (n_eval - base).min(8);
            let out_arr = self
                .forward_simd_registers_amc(
                    eval_slices,
                    base,
                    lane_count,
                    &mut regs,
                    Some(&betas),
                    None,
                )?
                .to_array();
            eval_pvs[base..base + lane_count].copy_from_slice(&out_arr[..lane_count]);

            bar_regs.clear();
            bar_slots.fill(zero);
            bar_regs.add(out_reg, F64x8::splat(inv_n_eval));

            self.reverse_simd_chunk_amc(
                &regs,
                &mut bar_regs,
                &mut bar_slots,
                lane_count,
                Some(&betas),
                freeze_exercise_barriers.as_deref(),
                (mode == AmcAadMode::FullRegressionVjp).then_some(&mut caches[..]),
            );

            for slot in 0..slots {
                let g_arr = bar_slots[slot].to_array();
                if g_arr[..lane_count].iter().any(|g| !g.is_finite()) {
                    return Err(ScriptingCompileError::NonFinite("AmcCg eval gradient"));
                }
                d_eval_slots[slot][base..base + lane_count].copy_from_slice(&g_arr[..lane_count]);
            }
            base += lane_count;
        }

        let mut d_train_slots = vec![vec![0.0; n_train]; slots];
        let regression_betas = if mode == AmcAadMode::FullRegressionVjp && n_nodes > 0 {
            // Undo each fit in reverse order. This recreates its active coefficients
            // and exercise mask without saving a full snapshot per node.
            let mut result = vec![Vec::new(); n_nodes];
            let mut mask = vec![false; self.ssa.registers];
            for id in self.amc_fit_order().rev() {
                result[id] = betas[id].take().unwrap();
                let node = &self.amc_nodes[id];
                if let Some((margin, cash)) = self.exercise_registers(node.target_kind) {
                    mask[margin] = true;
                    mask[cash] = true;
                }
                let fit = caches[id].take().unwrap();
                if fit.bar_beta.iter().all(|&v| v == 0.0) {
                    continue;
                }
                let k = node.basis_regs.len();
                let (bar_phi, bar_y) = fit.regression.pullback(
                    &fit.phi_train,
                    &fit.y_train,
                    RidgeSeed::ScaledCoefficients(&fit.bar_beta),
                )?;

                let mut base = 0usize;
                while base < n_train {
                    let lane_count = (n_train - base).min(8);
                    let _ = self.forward_simd_registers_amc(
                        train_slices,
                        base,
                        lane_count,
                        &mut regs,
                        Some(&betas),
                        Some(&mask),
                    )?;

                    bar_regs.clear();
                    bar_slots.fill(zero);

                    match node.target_kind {
                        AmcTargetKind::DirectReg(target_reg) => {
                            for (j, &b_reg) in node.basis_regs.iter().enumerate() {
                                let mut buf = [0.0; 8];
                                for lane in 0..lane_count {
                                    buf[lane] = bar_phi[(base + lane) * k + j];
                                }
                                bar_regs.add(b_reg as usize, F64x8::from_array(buf));
                            }
                            let mut buf = [0.0; 8];
                            buf[..lane_count].copy_from_slice(&bar_y[base..base + lane_count]);
                            bar_regs.add(target_reg as usize, F64x8::from_array(buf));
                        }
                        AmcTargetKind::ExerciseFuture {
                            alive_before_reg, ..
                        } => {
                            let mut b_tot = [0.0; 8];
                            let mut b_alive = [0.0; 8];
                            for (j, &b_reg) in node.basis_regs.iter().enumerate() {
                                let b_arr = regs[b_reg as usize].to_array();
                                let mut buf = [0.0; 8];
                                for lane in 0..lane_count {
                                    let p = base + lane;
                                    let bp = bar_phi[p * k + j];
                                    buf[lane] = fit.alive_train[p] * bp;
                                    b_alive[lane] += bp * b_arr[lane];
                                }
                                bar_regs.add(b_reg as usize, F64x8::from_array(buf));
                            }
                            b_tot[..lane_count].copy_from_slice(&bar_y[base..base + lane_count]);
                            bar_regs.add(out_reg, F64x8::from_array(b_tot));
                            bar_regs.add(alive_before_reg as usize, F64x8::from_array(b_alive));
                        }
                    }

                    self.reverse_simd_chunk_amc(
                        &regs,
                        &mut bar_regs,
                        &mut bar_slots,
                        lane_count,
                        Some(&betas),
                        Some(&mask),
                        Some(&mut caches[..]),
                    );

                    for slot in 0..slots {
                        let g_arr = bar_slots[slot].to_array();
                        if g_arr[..lane_count].iter().any(|g| !g.is_finite()) {
                            return Err(ScriptingCompileError::NonFinite("AmcCg train gradient"));
                        }
                        for lane in 0..lane_count {
                            d_train_slots[slot][base + lane] += g_arr[lane];
                        }
                    }
                    base += lane_count;
                }
            }
            result
        } else {
            betas.into_iter().map(|b| b.unwrap_or_default()).collect()
        };

        let mean_pv = checked_simd_reduction(&eval_pvs, |sum| sum * inv_n_eval)?;
        let std_err = if n_eval > 1 {
            let mut moments = ql_mc::MonteCarloMoments::default();
            let err = |_| ScriptingCompileError::NonFinite("AMC sampling error");
            for &pv in &eval_pvs {
                moments.push(pv).map_err(err)?;
            }
            moments.estimate().map_err(err)?.1
        } else {
            0.0
        };
        let d_eval_slots_total = d_eval_slots
            .iter()
            .map(|g| checked_simd_reduction(g, std::convert::identity))
            .collect::<Result<Vec<_>, _>>()?;
        let d_train_slots_total = d_train_slots
            .iter()
            .map(|g| checked_simd_reduction(g, std::convert::identity))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(AmcCgAadResult {
            eval_pvs,
            mean_pv,
            std_err,
            regression_betas,
            d_eval_slots,
            d_train_slots,
            d_eval_slots_total,
            d_train_slots_total,
        })
    }

    /// Multi-currency convenience wrapper for [`Self::eval_amc_cg_aad`] assembling bound
    /// discount-factor and FX slots automatically for both training and evaluation batches.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_multi_ccy_amc_cg_aad(
        &self,
        train_spots: &[&[f64]],
        train_fx: Option<&[&[f64]]>,
        eval_spots: &[&[f64]],
        eval_fx: Option<&[&[f64]]>,
        ridge: f64,
        mode: AmcAadMode,
    ) -> Result<AmcCgAadResult, ScriptDomainError> {
        let train_inputs = self.assemble_soa_inputs(train_spots, train_fx)?;
        let eval_inputs = self.assemble_soa_inputs(eval_spots, eval_fx)?;
        let train_refs: Vec<&[f64]> = train_inputs.iter().map(Vec::as_slice).collect();
        let eval_refs: Vec<&[f64]> = eval_inputs.iter().map(Vec::as_slice).collect();
        Ok(self.eval_amc_cg_aad(&train_refs, &eval_refs, ridge, mode)?)
    }
}
