//! Multi-currency curve/FX SSA lowering, 8-lane `F64x8` forward + reverse SoA AAD,
//! and differentiable Longstaff-Schwartz American Monte Carlo (`FullRegressionVjp`
//! and `FrozenPolicyDanskin`).

use crate::domain_passes::{
    CompiledMultiAssetScript, ScriptDomainError, ScriptLoweringConfig,
    lower_to_compiled_multi_asset, simd_smooth_barrier,
};
use crate::parser::{DslStmt, ScriptDslProgram};
use crate::ssa_soa_amc::{ScriptingCompileError, SsaOpcode, checked_simd_reduction};
use core::simd::Select;
use core::simd::prelude::{SimdFloat, SimdPartialEq, SimdPartialOrd};
use ql_ad::F64x8;
use std::collections::HashSet;

#[inline]
fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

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
                        if times[0] == 0.0 {
                            1.0
                        } else {
                            (dfs[0].ln() * (time / times[0])).exp()
                        }
                    } else {
                        let slope =
                            (dfs[m - 1].ln() - dfs[m - 2].ln()) / (times[m - 1] - times[m - 2]);
                        (dfs[m - 1].ln() + slope * (time - times[m - 1])).exp()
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
    fn currency_grads<Row: AsRef<[f64]> + AsMut<[f64]> + Clone>(
        &self,
        grads: &[Row],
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
            for (out, &g) in dst.iter_mut().zip(grads[s.slot].as_ref()) {
                *out += g;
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
fn simd_smooth_barrier_grad(x: F64x8, threshold: F64x8, half_width: f64) -> F64x8 {
    let zero = F64x8::splat(0.0);
    if half_width <= 0.0 {
        return zero;
    }
    let hw = F64x8::splat(half_width);
    let one = F64x8::splat(1.0);
    let neg_one = F64x8::splat(-1.0);
    let u = (x - threshold) / hw;
    let in_band = u.simd_gt(neg_one) & u.simd_lt(one);
    let uc = u.simd_clamp(neg_one, one);
    let one_minus_u2 = one - uc * uc;
    in_band.select(
        F64x8::splat(15.0 / 16.0) * one_minus_u2 * one_minus_u2 / hw,
        zero,
    )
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
        let (rates, fx) = layout.currency_grads(spot_grads.as_chunks::<1>().0, [0.])?;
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
            layout.currency_grads(&spot_grads, vec![0.; n_paths])?;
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
        let zero = F64x8::splat(0.0);
        let one = F64x8::splat(1.0);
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
                SsaOpcode::Continuation { dst, .. } => regs[dst as usize] = zero,
                SsaOpcode::Add { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize] + regs[b as usize];
                }
                SsaOpcode::Sub { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize] - regs[b as usize];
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
                    let w = simd_smooth_barrier(iv - cv, zero, half_width);
                    regs[dst as usize] = w * iv + (one - w) * cv;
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
        let mut bar_regs = vec![zero; self.ssa.registers];
        let mut bar_slots = vec![zero; slots];

        let mut base = 0usize;
        while base < n_paths {
            let lane_count = (n_paths - base).min(8);
            let out_arr = self
                .forward_simd_registers(asset_slices, base, lane_count, &mut regs)?
                .to_array();
            pvs[base..base + lane_count].copy_from_slice(&out_arr[..lane_count]);

            bar_regs.fill(zero);
            bar_slots.fill(zero);
            bar_regs[out_reg] = match upstream_adjoints {
                Some(adj) => load_lane_chunk(adj, base, lane_count),
                None => one,
            };

            for (pc, op) in self.ssa.instructions.iter().enumerate().rev() {
                match *op {
                    SsaOpcode::Const(_) | SsaOpcode::Var(_) | SsaOpcode::Continuation { .. } => {}
                    SsaOpcode::Asset(i) => bar_slots[i] += bar_regs[pc],
                    SsaOpcode::Fixing { asset, fixing } => {
                        bar_slots[self.slot_index(fixing, asset)] += bar_regs[pc];
                    }
                    SsaOpcode::Add { dst, a, b } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if !active.any() {
                            continue;
                        }
                        bar_regs[a as usize] += bar;
                        bar_regs[b as usize] += bar;
                    }
                    SsaOpcode::Sub { dst, a, b } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if !active.any() {
                            continue;
                        }
                        bar_regs[a as usize] += bar;
                        bar_regs[b as usize] -= bar;
                    }
                    SsaOpcode::Mul { dst, a, b } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if !active.any() {
                            continue;
                        }
                        let ra = regs[a as usize];
                        let rb = regs[b as usize];
                        bar_regs[a as usize] =
                            active.select(bar_regs[a as usize] + bar * rb, bar_regs[a as usize]);
                        bar_regs[b as usize] =
                            active.select(bar_regs[b as usize] + bar * ra, bar_regs[b as usize]);
                    }
                    SsaOpcode::Div { dst, a, b } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if !active.any() {
                            continue;
                        }
                        let ra = regs[a as usize];
                        let rb = regs[b as usize];
                        bar_regs[a as usize] =
                            active.select(bar_regs[a as usize] + bar / rb, bar_regs[a as usize]);
                        let safe_zero = ra.simd_eq(zero) & rb.simd_ne(zero) & rb.is_finite();
                        let rb2 = rb * rb;
                        let wb = safe_zero.select(
                            zero,
                            (rb2.simd_ne(zero) & rb2.is_finite())
                                .select(-ra / rb2, -(ra / rb) / rb),
                        );
                        let active_b = active & wb.simd_ne(zero);
                        bar_regs[b as usize] =
                            active_b.select(bar_regs[b as usize] + bar * wb, bar_regs[b as usize]);
                    }
                    SsaOpcode::Max { dst, a, b } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if !active.any() {
                            continue;
                        }
                        let take_a = regs[a as usize].simd_ge(regs[b as usize]);
                        bar_regs[a as usize] += take_a.select(bar, zero);
                        bar_regs[b as usize] += take_a.select(zero, bar);
                    }
                    SsaOpcode::Min { dst, a, b } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if !active.any() {
                            continue;
                        }
                        let take_a = regs[a as usize].simd_le(regs[b as usize]);
                        bar_regs[a as usize] += take_a.select(bar, zero);
                        bar_regs[b as usize] += take_a.select(zero, bar);
                    }
                    SsaOpcode::SmoothBarrier {
                        dst,
                        x,
                        threshold,
                        half_width,
                    } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if half_width == 0.0 || !active.any() {
                            continue;
                        }
                        let g = simd_smooth_barrier_grad(
                            regs[x as usize],
                            F64x8::splat(threshold),
                            half_width,
                        );
                        bar_regs[x as usize] =
                            active.select(bar_regs[x as usize] + bar * g, bar_regs[x as usize]);
                    }
                    SsaOpcode::SmoothStep {
                        dst,
                        x,
                        threshold,
                        half_width,
                    } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if half_width == 0.0 || !active.any() {
                            continue;
                        }
                        let g = simd_smooth_barrier_grad(
                            regs[x as usize],
                            regs[threshold as usize],
                            half_width,
                        );
                        let bg = bar * g;
                        bar_regs[x as usize] =
                            active.select(bar_regs[x as usize] + bg, bar_regs[x as usize]);
                        bar_regs[threshold as usize] = active.select(
                            bar_regs[threshold as usize] - bg,
                            bar_regs[threshold as usize],
                        );
                    }
                    SsaOpcode::Exercise {
                        dst,
                        intrinsic,
                        continuation,
                        half_width,
                    } => {
                        let bar = bar_regs[dst as usize];
                        let active = bar.simd_ne(zero);
                        if !active.any() {
                            continue;
                        }
                        let diff = regs[intrinsic as usize] - regs[continuation as usize];
                        let w = simd_smooth_barrier(diff, zero, half_width);
                        let dw_diff = simd_smooth_barrier_grad(diff, zero, half_width) * diff;
                        bar_regs[intrinsic as usize] = active.select(
                            bar_regs[intrinsic as usize] + bar * (w + dw_diff),
                            bar_regs[intrinsic as usize],
                        );
                        bar_regs[continuation as usize] = active.select(
                            bar_regs[continuation as usize] + bar * ((one - w) - dw_diff),
                            bar_regs[continuation as usize],
                        );
                    }
                }
            }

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
