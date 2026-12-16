use crate::multi_ccy_ssa_aad::{
    MultiCurrencyLoweringEnv, MultiCurrencySlotLayout, PathwiseFxDiscounting,
    collect_multi_currency_layout,
};
use crate::parser::{CmpOp, DslCond, DslEvent, DslExpr, DslStmt, ScriptDslProgram};
use crate::ssa_soa_amc::{
    HistoricalFixings, ScriptingCompileError, SsaOpcode, SsaProgram,
    continuation_exercise_decision, ridge_regression,
};
use core::simd::Select;
use core::simd::prelude::{SimdFloat, SimdPartialOrd};
use ql_ad::{F64x8, Real};
use std::collections::HashMap;
use thiserror::Error;

/// Errors produced during static domain analysis, dead-branch folding, SSA lowering,
/// or generic `<T: Real>` path evaluation.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum ScriptDomainError {
    #[error("invalid interval bounds [{lo}, {hi}]")]
    InvalidBounds { lo: f64, hi: f64 },
    #[error("invalid asset domain specification for asset {asset}: {reason}")]
    InvalidAssetSpec { asset: usize, reason: String },
    #[error("script references asset {asset}, but domain environment only specifies {available}")]
    MissingAssetDomain { asset: usize, available: usize },
    #[error("division by interval [{lo}, {hi}] straddling 0.0")]
    DivisionByZeroInterval { lo: f64, hi: f64 },
    #[error("interval arithmetic overflowed to non-finite bounds")]
    NonFiniteInterval,
    #[error("invalid fuzzy half-width {0}: must be finite and non-negative")]
    InvalidHalfWidth(f64),
    #[error("invalid fixing({asset}, {fixing}): {reason}")]
    InvalidFixingReference {
        asset: usize,
        fixing: usize,
        reason: String,
    },
    #[error("unknown variable index {index} (num_vars = {num_vars})")]
    InvalidVariableIndex { index: usize, num_vars: usize },
    #[error(
        "multi-currency payment (currency_index = {currency_index}) cannot be lowered to single-currency CompiledMultiAssetScript; use compile_dsl_fuzzy / evaluate_compiled_dsl_path"
    )]
    MultiCurrencyUnsupportedInSsa { currency_index: usize },
    #[error("SSA compile error: {0}")]
    CompileError(#[from] ScriptingCompileError),
    #[error("invalid evaluation input: {0}")]
    InvalidEvaluationInput(String),
}

/// Closed real interval `[lo, hi]` with sound outward IEEE-754 interval operations.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct IntervalBounds {
    pub lo: f64,
    pub hi: f64,
}

impl IntervalBounds {
    pub fn new(lo: f64, hi: f64) -> Result<Self, ScriptDomainError> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(ScriptDomainError::InvalidBounds { lo, hi });
        }
        Ok(Self {
            lo: normalize_zero(lo),
            hi: normalize_zero(hi),
        })
    }

    pub fn point(x: f64) -> Result<Self, ScriptDomainError> {
        Self::new(x, x)
    }

    #[inline]
    pub fn contains(self, x: f64) -> bool {
        self.lo <= x && x <= self.hi
    }

    #[inline]
    pub fn contains_zero(self) -> bool {
        self.lo <= 0.0 && 0.0 <= self.hi
    }

    #[inline]
    pub fn is_singleton(self) -> bool {
        self.lo == self.hi
    }

    #[inline]
    pub fn width(self) -> f64 {
        self.hi - self.lo
    }

    #[inline]
    pub fn join(self, other: Self) -> Self {
        Self {
            lo: normalize_zero(self.lo.min(other.lo)),
            hi: normalize_zero(self.hi.max(other.hi)),
        }
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        (lo <= hi).then_some(Self {
            lo: normalize_zero(lo),
            hi: normalize_zero(hi),
        })
    }

    #[inline]
    pub fn checked_neg(self) -> Self {
        Self {
            lo: normalize_zero(-self.hi),
            hi: normalize_zero(-self.lo),
        }
    }

    pub fn checked_add(self, rhs: Self) -> Result<Self, ScriptDomainError> {
        let lo = add_down(self.lo, rhs.lo);
        let hi = add_up(self.hi, rhs.hi);
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }
        Ok(Self {
            lo: normalize_zero(lo),
            hi: normalize_zero(hi),
        })
    }

    pub fn checked_sub(self, rhs: Self) -> Result<Self, ScriptDomainError> {
        self.checked_add(rhs.checked_neg())
    }

    pub fn checked_mul(self, rhs: Self) -> Result<Self, ScriptDomainError> {
        if (self.lo == 0.0 && self.hi == 0.0) || (rhs.lo == 0.0 && rhs.hi == 0.0) {
            return Ok(Self { lo: 0.0, hi: 0.0 });
        }
        let pairs = [
            (self.lo, rhs.lo),
            (self.lo, rhs.hi),
            (self.hi, rhs.lo),
            (self.hi, rhs.hi),
        ];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (a, b) in pairs {
            lo = lo.min(mul_down(a, b));
            hi = hi.max(mul_up(a, b));
        }
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }
        Ok(Self {
            lo: normalize_zero(lo),
            hi: normalize_zero(hi),
        })
    }

    pub fn checked_div(self, rhs: Self) -> Result<Self, ScriptDomainError> {
        if rhs.contains_zero() {
            return Err(ScriptDomainError::DivisionByZeroInterval {
                lo: rhs.lo,
                hi: rhs.hi,
            });
        }
        let pairs = [
            (self.lo, rhs.lo),
            (self.lo, rhs.hi),
            (self.hi, rhs.lo),
            (self.hi, rhs.hi),
        ];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (a, b) in pairs {
            lo = lo.min(div_down(a, b));
            hi = hi.max(div_up(a, b));
        }
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }
        Ok(Self {
            lo: normalize_zero(lo),
            hi: normalize_zero(hi),
        })
    }

    #[inline]
    pub fn min_bounds(self, rhs: Self) -> Self {
        Self {
            lo: normalize_zero(self.lo.min(rhs.lo)),
            hi: normalize_zero(self.hi.min(rhs.hi)),
        }
    }

    #[inline]
    pub fn max_bounds(self, rhs: Self) -> Self {
        Self {
            lo: normalize_zero(self.lo.max(rhs.lo)),
            hi: normalize_zero(self.hi.max(rhs.hi)),
        }
    }

    pub fn smooth_step_bounds(
        self,
        threshold: Self,
        half_width: f64,
    ) -> Result<Self, ScriptDomainError> {
        if !half_width.is_finite() || half_width < 0.0 {
            return Err(ScriptDomainError::InvalidHalfWidth(half_width));
        }
        let diff = self.checked_sub(threshold)?;
        if half_width == 0.0 {
            let lo = if diff.lo >= 0.0 { 1.0 } else { 0.0 };
            let hi = if diff.hi >= 0.0 { 1.0 } else { 0.0 };
            return Self::new(lo, hi);
        }
        let u_lo = div_down(diff.lo, half_width);
        let u_hi = div_up(diff.hi, half_width);
        let lo = smooth_barrier_f64(u_lo, 0.0, 1.0);
        let hi = smooth_barrier_f64(u_hi, 0.0, 1.0);
        // The degree-5 Hermite polynomial sums O(1) terms with <= 3.1 * f64::EPSILON rounding
        // error, so interior endpoints strictly inside (-half_width, half_width) are padded
        // outward by 8 * f64::EPSILON (covering both 4+ ULPs near 1.0 and O(1e-16) cancellation
        // noise near u = -1.0 even when lo == 1.0 or hi == 0.0).
        let pad = 8.0 * f64::EPSILON;
        let lo_out = if diff.lo > -half_width && diff.lo < half_width {
            add_down(lo, -pad).clamp(0.0, 1.0)
        } else {
            lo
        };
        let hi_out = if diff.hi > -half_width && diff.hi < half_width {
            add_up(hi, pad).clamp(0.0, 1.0)
        } else {
            hi
        };
        Self::new(lo_out, hi_out)
    }
}

#[inline]
fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Directed IEEE-754 addition rounded toward $-\infty$ using exact Knuth `two_sum` error.
#[inline]
fn add_down(a: f64, b: f64) -> f64 {
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    if err < 0.0 { s.next_down() } else { s }
}

/// Directed IEEE-754 addition rounded toward $+\infty$ using exact Knuth `two_sum` error.
#[inline]
fn add_up(a: f64, b: f64) -> f64 {
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    if err > 0.0 { s.next_up() } else { s }
}

/// Directed IEEE-754 multiplication rounded toward $-\infty$ via FMA residual.
#[inline]
fn mul_down(a: f64, b: f64) -> f64 {
    let p = a * b;
    if !p.is_finite() {
        return p;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if p == 0.0 {
        return if (a > 0.0) == (b > 0.0) {
            0.0
        } else {
            (-0.0_f64).next_down()
        };
    }
    let err = if p.abs() < f64::from_bits(0x0370_0000_0000_0000) {
        let s54 = f64::from_bits(0x4350_0000_0000_0000);
        let s108 = f64::from_bits(0x46b0_0000_0000_0000);
        (a * s54).mul_add(b * s54, -(p * s108))
    } else {
        a.mul_add(b, -p)
    };
    if err < 0.0 { p.next_down() } else { p }
}

/// Directed IEEE-754 multiplication rounded toward $+\infty$ via FMA residual.
#[inline]
fn mul_up(a: f64, b: f64) -> f64 {
    let p = a * b;
    if !p.is_finite() {
        return p;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if p == 0.0 {
        return if (a > 0.0) == (b > 0.0) {
            0.0_f64.next_up()
        } else {
            0.0
        };
    }
    let err = if p.abs() < f64::from_bits(0x0370_0000_0000_0000) {
        let s54 = f64::from_bits(0x4350_0000_0000_0000);
        let s108 = f64::from_bits(0x46b0_0000_0000_0000);
        (a * s54).mul_add(b * s54, -(p * s108))
    } else {
        a.mul_add(b, -p)
    };
    if err > 0.0 { p.next_up() } else { p }
}

/// Directed IEEE-754 division residual `a - q * b`, scaled by `2^108` near subnormal `a`
/// so tiny remainders retain their exact sign without underflowing to zero.
#[inline]
fn div_rem(a: f64, b: f64, q: f64) -> f64 {
    if a.abs() < f64::from_bits(0x0370_0000_0000_0000) {
        let s108 = f64::from_bits(0x46b0_0000_0000_0000);
        if q.abs() >= f64::from_bits(0x3c90_0000_0000_0000) {
            (-q).mul_add(b * s108, a * s108)
        } else {
            (-(q * s108)).mul_add(b, a * s108)
        }
    } else {
        (-q).mul_add(b, a)
    }
}

/// Directed IEEE-754 division rounded toward $-\infty$ (`b != 0`).
#[inline]
fn div_down(a: f64, b: f64) -> f64 {
    let q = a / b;
    if !q.is_finite() {
        return q;
    }
    if a == 0.0 {
        return 0.0;
    }
    if q == 0.0 {
        return if (a > 0.0) == (b > 0.0) {
            0.0
        } else {
            (-0.0_f64).next_down()
        };
    }
    let rem = div_rem(a, b, q);
    if (rem > 0.0 && b < 0.0) || (rem < 0.0 && b > 0.0) {
        q.next_down()
    } else {
        q
    }
}

/// Directed IEEE-754 division rounded toward $+\infty$ (`b != 0`).
#[inline]
fn div_up(a: f64, b: f64) -> f64 {
    let q = a / b;
    if !q.is_finite() {
        return q;
    }
    if a == 0.0 {
        return 0.0;
    }
    if q == 0.0 {
        return if (a > 0.0) == (b > 0.0) {
            0.0_f64.next_up()
        } else {
            0.0
        };
    }
    let rem = div_rem(a, b, q);
    if (rem > 0.0 && b > 0.0) || (rem < 0.0 && b < 0.0) {
        q.next_up()
    } else {
        q
    }
}

/// Plausible interval domain for a single underlying asset's spot and fixings.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AssetDomainSpec {
    pub bounds: IntervalBounds,
}

impl AssetDomainSpec {
    pub fn from_range(spot_min: f64, spot_max: f64) -> Result<Self, ScriptDomainError> {
        Ok(Self {
            bounds: IntervalBounds::new(spot_min, spot_max)?,
        })
    }

    /// Sound lognormal $k$-sigma envelope over $t \in [0, T]$:
    /// $\ln S_t \in [\ln S_0 + \mu t - k \sigma \sqrt{t},\; \ln S_0 + \mu t + k \sigma \sqrt{t}]$
    /// with $\mu = r - q - \tfrac{1}{2}\sigma^2$.
    pub fn lognormal_envelope(
        spot: f64,
        rate: f64,
        div: f64,
        vol: f64,
        horizon: f64,
        k_sigma: f64,
    ) -> Result<Self, ScriptDomainError> {
        if !spot.is_finite()
            || spot <= 0.0
            || !rate.is_finite()
            || !div.is_finite()
            || !vol.is_finite()
            || vol < 0.0
            || !horizon.is_finite()
            || horizon < 0.0
            || !k_sigma.is_finite()
            || k_sigma < 0.0
        {
            return Err(ScriptDomainError::InvalidAssetSpec {
                asset: 0,
                reason:
                    "lognormal envelope requires finite spot > 0 and vol, horizon, k_sigma >= 0"
                        .into(),
            });
        }
        if horizon == 0.0 {
            return Ok(Self {
                bounds: IntervalBounds::point(spot)?,
            });
        }
        let rq_lo = add_down(rate, -div);
        let rq_hi = add_up(rate, -div);
        let vol_sq_lo = mul_down(vol, vol);
        let vol_sq_hi = mul_up(vol, vol);
        let half_vol_sq_lo = mul_down(0.5, vol_sq_lo);
        let half_vol_sq_hi = mul_up(0.5, vol_sq_hi);
        let mu_lo = add_down(rq_lo, -half_vol_sq_hi);
        let mu_hi = add_up(rq_hi, -half_vol_sq_lo);
        let u_max = horizon.sqrt().next_up();
        let ks_up = mul_up(k_sigma, vol);
        if !mu_lo.is_finite() || !mu_hi.is_finite() || !u_max.is_finite() || !ks_up.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }

        // Pointwise lower envelope over u in [0, sqrt(T)]: mu * u^2 - ks * u >= mu_lo * u^2 - ks_up * u.
        let mut min_log_shift = add_down(mul_down(mu_lo, horizon), -mul_up(ks_up, u_max)).min(0.0);
        if mu_lo > 0.0 && ks_up < mul_up(mul_up(2.0, mu_lo), u_max) {
            let crit_min = -div_up(mul_up(ks_up, ks_up), mul_down(4.0, mu_lo));
            min_log_shift = min_log_shift.min(crit_min);
        }

        // Pointwise upper envelope over u in [0, sqrt(T)]: mu * u^2 + ks * u <= mu_hi * u^2 + ks_up * u.
        let mut max_log_shift = add_up(mul_up(mu_hi, horizon), mul_up(ks_up, u_max)).max(0.0);
        if mu_hi < 0.0 {
            let neg_mu_hi = -mu_hi;
            if ks_up < mul_up(mul_up(2.0, neg_mu_hi), u_max) {
                let crit_max = div_up(mul_up(ks_up, ks_up), mul_down(4.0, neg_mu_hi));
                max_log_shift = max_log_shift.max(crit_max);
            }
        }

        if !min_log_shift.is_finite() || !max_log_shift.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }

        let lo = if min_log_shift == 0.0 {
            spot
        } else {
            let exp_lo = min_log_shift.exp().next_down().next_down().max(0.0);
            mul_down(spot, exp_lo).max(0.0)
        };
        let hi = if max_log_shift == 0.0 {
            spot
        } else {
            let raw_exp_hi = max_log_shift.exp();
            if !raw_exp_hi.is_finite() {
                return Err(ScriptDomainError::NonFiniteInterval);
            }
            let exp_hi = raw_exp_hi.next_up().next_up();
            mul_up(spot, exp_hi)
        };
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }
        Ok(Self {
            bounds: IntervalBounds::new(lo, hi)?,
        })
    }
}

/// Environment supplying per-asset plausible spot envelopes, optional historical
/// fixings, and the default fuzzy boundary half-width.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptDomainEnv {
    pub assets: Vec<AssetDomainSpec>,
    pub historical: HistoricalFixings,
    pub default_half_width: f64,
}

impl ScriptDomainEnv {
    pub fn new(assets: Vec<AssetDomainSpec>) -> Self {
        Self {
            assets,
            historical: HistoricalFixings::default(),
            default_half_width: 0.0,
        }
    }

    pub fn single_asset(spot_min: f64, spot_max: f64) -> Result<Self, ScriptDomainError> {
        Ok(Self::new(vec![AssetDomainSpec::from_range(
            spot_min, spot_max,
        )?]))
    }

    pub fn with_half_width(mut self, half_width: f64) -> Self {
        self.default_half_width = half_width;
        self
    }

    pub fn with_historical(mut self, historical: HistoricalFixings) -> Self {
        self.historical = historical;
        self
    }
}

/// Static classification of a conditional `if` node over the domain envelope.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ConditionStatus {
    AlwaysTrue,
    AlwaysFalse,
    FuzzyBoundary { margin_lo: f64, margin_hi: f64 },
}

/// Recorded domain classification for one conditional block in pre-order.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ConditionAnalysis {
    pub event_index: usize,
    pub condition_index: usize,
    pub status: ConditionStatus,
}

/// Output of static interval abstract interpretation [`analyze_script_domains`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptDomainReport {
    pub final_var_bounds: Vec<IntervalBounds>,
    pub conditions: Vec<ConditionAnalysis>,
    pub undiscounted_payoff_bounds: Vec<IntervalBounds>,
}

impl ScriptDomainReport {
    pub fn always_true_count(&self) -> usize {
        self.conditions
            .iter()
            .filter(|c| c.status == ConditionStatus::AlwaysTrue)
            .count()
    }

    pub fn always_false_count(&self) -> usize {
        self.conditions
            .iter()
            .filter(|c| c.status == ConditionStatus::AlwaysFalse)
            .count()
    }

    pub fn fuzzy_count(&self) -> usize {
        self.conditions
            .iter()
            .filter(|c| matches!(c.status, ConditionStatus::FuzzyBoundary { .. }))
            .count()
    }
}

/// Output of [`fold_constant_conditions`] after pruning provably unreachable branches.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldedScriptProgram {
    pub program: ScriptDslProgram,
    pub report: ScriptDomainReport,
    pub eliminated_branches: usize,
}

#[derive(Clone)]
struct AbstractState {
    vars: Vec<IntervalBounds>,
    spots: Vec<IntervalBounds>,
    fixing_history: Vec<Vec<IntervalBounds>>,
    alive: IntervalBounds,
    payoffs: Vec<IntervalBounds>,
}

impl AbstractState {
    fn join_with(&mut self, other: &Self) {
        for (a, b) in self.vars.iter_mut().zip(&other.vars) {
            *a = a.join(*b);
        }
        self.alive = self.alive.join(other.alive);
        for (a, b) in self.payoffs.iter_mut().zip(&other.payoffs) {
            *a = a.join(*b);
        }
    }
}

#[derive(Clone, Debug)]
struct CondEvalInfo {
    status: ConditionStatus,
    margin: IntervalBounds,
    simplified: Option<DslCond>,
}

/// Run Savine's static domain abstract interpretation (`DomainProc`) across a DSL program.
pub fn analyze_script_domains(
    prog: &ScriptDslProgram,
    env: &ScriptDomainEnv,
) -> Result<ScriptDomainReport, ScriptDomainError> {
    let folded = run_domain_and_fold_pass(prog, env, false)?;
    Ok(folded.report)
}

/// Run `DomainProc` followed by `ConstCondProc` dead-branch folding, pruning
/// provably unreachable `then` or `else` subtrees and counting `eliminated_branches`.
pub fn fold_constant_conditions(
    prog: &ScriptDslProgram,
    env: &ScriptDomainEnv,
) -> Result<FoldedScriptProgram, ScriptDomainError> {
    run_domain_and_fold_pass(prog, env, true)
}

fn run_domain_and_fold_pass(
    prog: &ScriptDslProgram,
    env: &ScriptDomainEnv,
    emit_folded: bool,
) -> Result<FoldedScriptProgram, ScriptDomainError> {
    if !env.default_half_width.is_finite() || env.default_half_width < 0.0 {
        return Err(ScriptDomainError::InvalidHalfWidth(env.default_half_width));
    }
    if let Some(asset) = first_missing_asset(prog, env.assets.len()) {
        return Err(ScriptDomainError::MissingAssetDomain {
            asset,
            available: env.assets.len(),
        });
    }
    for (idx, spec) in env.assets.iter().enumerate() {
        let _ = IntervalBounds::new(spec.bounds.lo, spec.bounds.hi).map_err(|_| {
            ScriptDomainError::InvalidAssetSpec {
                asset: idx,
                reason: format!("invalid bounds [{}, {}]", spec.bounds.lo, spec.bounds.hi),
            }
        })?;
    }

    let mut init_vars = Vec::with_capacity(prog.vars.len());
    for v in &prog.vars {
        init_vars.push(IntervalBounds::point(v.initial_value)?);
    }
    let num_ccy = prog.num_currencies();
    let base_spots: Vec<IntervalBounds> = env.assets.iter().map(|a| a.bounds).collect();

    let mut state = AbstractState {
        vars: init_vars,
        spots: base_spots.clone(),
        fixing_history: Vec::with_capacity(prog.events.len()),
        alive: IntervalBounds { lo: 1.0, hi: 1.0 },
        payoffs: vec![IntervalBounds { lo: 0.0, hi: 0.0 }; num_ccy],
    };

    let mut conditions = Vec::new();
    let mut eliminated_branches = 0usize;
    let mut folded_events = Vec::with_capacity(if emit_folded { prog.events.len() } else { 0 });

    for (event_idx, ev) in prog.events.iter().enumerate() {
        state.spots.clone_from(&base_spots);
        state.fixing_history.push(base_spots.clone());
        let stmts = analyze_and_fold_block(
            &ev.statements,
            event_idx,
            prog.vars.len(),
            env,
            &mut state,
            &mut conditions,
            &mut eliminated_branches,
            emit_folded,
        )?;
        if emit_folded {
            folded_events.push(DslEvent {
                time: ev.time,
                statements: stmts,
            });
        }
    }

    let report = ScriptDomainReport {
        final_var_bounds: state.vars,
        conditions,
        undiscounted_payoff_bounds: state.payoffs,
    };

    let out_prog = if emit_folded {
        ScriptDslProgram {
            vars: prog.vars.clone(),
            events: folded_events,
        }
    } else {
        prog.clone()
    };

    Ok(FoldedScriptProgram {
        program: out_prog,
        report,
        eliminated_branches,
    })
}

fn first_missing_asset(prog: &ScriptDslProgram, available: usize) -> Option<usize> {
    for ev in &prog.events {
        for st in &ev.statements {
            if let Some(a) = stmt_first_missing_asset(st, available) {
                return Some(a);
            }
        }
    }
    None
}

fn stmt_first_missing_asset(st: &DslStmt, available: usize) -> Option<usize> {
    match st {
        DslStmt::Assign { expr, .. } | DslStmt::Pay { amount: expr, .. } => {
            expr_first_missing_asset(expr, available)
        }
        DslStmt::Autocall {
            spot_expr,
            redemption,
            ..
        } => expr_first_missing_asset(spot_expr, available)
            .or_else(|| expr_first_missing_asset(redemption, available)),
        DslStmt::If {
            cond,
            then_body,
            else_body,
        } => cond_first_missing_asset(cond, available).or_else(|| {
            then_body
                .iter()
                .chain(else_body.iter())
                .find_map(|s| stmt_first_missing_asset(s, available))
        }),
    }
}

fn cond_first_missing_asset(cond: &DslCond, available: usize) -> Option<usize> {
    match cond {
        DslCond::Compare { lhs, rhs, .. } => expr_first_missing_asset(lhs, available)
            .or_else(|| expr_first_missing_asset(rhs, available)),
        DslCond::And(a, b) | DslCond::Or(a, b) => cond_first_missing_asset(a, available)
            .or_else(|| cond_first_missing_asset(b, available)),
        DslCond::Not(c) => cond_first_missing_asset(c, available),
    }
}

fn expr_first_missing_asset(expr: &DslExpr, available: usize) -> Option<usize> {
    match expr {
        DslExpr::Const(_) | DslExpr::Var(_) => None,
        DslExpr::Spot(a) | DslExpr::Fixing { asset: a, .. } => (*a >= available).then_some(*a),
        DslExpr::Hist { asset, time, .. } => (*time > 0.0 && *asset >= available).then_some(*asset),
        DslExpr::Neg(x) | DslExpr::Barrier { x, .. } => expr_first_missing_asset(x, available),
        DslExpr::Add(a, b)
        | DslExpr::Sub(a, b)
        | DslExpr::Mul(a, b)
        | DslExpr::Div(a, b)
        | DslExpr::Min(a, b)
        | DslExpr::Max(a, b)
        | DslExpr::SmoothStep {
            x: a, threshold: b, ..
        } => expr_first_missing_asset(a, available)
            .or_else(|| expr_first_missing_asset(b, available)),
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_and_fold_block(
    stmts: &[DslStmt],
    event_idx: usize,
    num_vars: usize,
    env: &ScriptDomainEnv,
    state: &mut AbstractState,
    conditions: &mut Vec<ConditionAnalysis>,
    eliminated_branches: &mut usize,
    emit_folded: bool,
) -> Result<Vec<DslStmt>, ScriptDomainError> {
    let mut out = Vec::with_capacity(if emit_folded { stmts.len() } else { 0 });
    for stmt in stmts {
        match stmt {
            DslStmt::Assign { var, expr } => {
                if *var >= num_vars {
                    return Err(ScriptDomainError::InvalidVariableIndex {
                        index: *var,
                        num_vars,
                    });
                }
                let val_bounds = eval_expr_bounds(expr, event_idx, env, state)?;
                state.vars[*var] = val_bounds;
                if emit_folded {
                    out.push(stmt.clone());
                }
            }
            DslStmt::Pay {
                amount,
                currency_index,
                ..
            } => {
                let amt_bounds = eval_expr_bounds(amount, event_idx, env, state)?;
                let contrib = state.alive.checked_mul(amt_bounds)?;
                state.payoffs[*currency_index] =
                    state.payoffs[*currency_index].checked_add(contrib)?;
                if emit_folded {
                    out.push(stmt.clone());
                }
            }
            DslStmt::Autocall {
                spot_expr,
                barrier,
                half_width,
                redemption,
                ..
            } => {
                let x_bounds = eval_expr_bounds(spot_expr, event_idx, env, state)?;
                let thr_bounds = IntervalBounds::point(*barrier)?;
                let w_bounds = x_bounds.smooth_step_bounds(thr_bounds, *half_width)?;
                let red_bounds = eval_expr_bounds(redemption, event_idx, env, state)?;
                let contrib = state.alive.checked_mul(w_bounds)?.checked_mul(red_bounds)?;
                state.payoffs[0] = state.payoffs[0].checked_add(contrib)?;
                let one = IntervalBounds { lo: 1.0, hi: 1.0 };
                let survive = one.checked_sub(w_bounds)?;
                state.alive = state.alive.checked_mul(survive)?;
                if emit_folded {
                    out.push(stmt.clone());
                }
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_info = eval_cond_bounds(cond, event_idx, env, state)?;
                let condition_index = conditions.len();
                conditions.push(ConditionAnalysis {
                    event_index: event_idx,
                    condition_index,
                    status: cond_info.status,
                });

                let saved_spots = state.spots.clone();
                match cond_info.status {
                    ConditionStatus::AlwaysTrue => {
                        *eliminated_branches += 1;
                        refine_state_for_cond(
                            cond,
                            true,
                            env.default_half_width,
                            event_idx,
                            env,
                            state,
                        );
                        let folded_then = analyze_and_fold_block(
                            then_body,
                            event_idx,
                            num_vars,
                            env,
                            state,
                            conditions,
                            eliminated_branches,
                            emit_folded,
                        )?;
                        state.spots = saved_spots;
                        if emit_folded {
                            out.extend(folded_then);
                        }
                    }
                    ConditionStatus::AlwaysFalse => {
                        *eliminated_branches += 1;
                        refine_state_for_cond(
                            cond,
                            false,
                            env.default_half_width,
                            event_idx,
                            env,
                            state,
                        );
                        let folded_else = analyze_and_fold_block(
                            else_body,
                            event_idx,
                            num_vars,
                            env,
                            state,
                            conditions,
                            eliminated_branches,
                            emit_folded,
                        )?;
                        state.spots = saved_spots;
                        if emit_folded {
                            out.extend(folded_else);
                        }
                    }
                    ConditionStatus::FuzzyBoundary { .. } => {
                        let mut then_state = state.clone();
                        refine_state_for_cond(
                            cond,
                            true,
                            env.default_half_width,
                            event_idx,
                            env,
                            &mut then_state,
                        );
                        let folded_then = analyze_and_fold_block(
                            then_body,
                            event_idx,
                            num_vars,
                            env,
                            &mut then_state,
                            conditions,
                            eliminated_branches,
                            emit_folded,
                        )?;

                        let mut else_state = state.clone();
                        refine_state_for_cond(
                            cond,
                            false,
                            env.default_half_width,
                            event_idx,
                            env,
                            &mut else_state,
                        );
                        let folded_else = analyze_and_fold_block(
                            else_body,
                            event_idx,
                            num_vars,
                            env,
                            &mut else_state,
                            conditions,
                            eliminated_branches,
                            emit_folded,
                        )?;

                        then_state.join_with(&else_state);
                        then_state.spots = saved_spots;
                        *state = then_state;

                        if emit_folded {
                            out.push(DslStmt::If {
                                cond: cond_info.simplified.unwrap_or_else(|| cond.clone()),
                                then_body: folded_then,
                                else_body: folded_else,
                            });
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

fn eval_expr_bounds(
    expr: &DslExpr,
    event_idx: usize,
    env: &ScriptDomainEnv,
    state: &AbstractState,
) -> Result<IntervalBounds, ScriptDomainError> {
    match expr {
        DslExpr::Const(v) => IntervalBounds::point(*v),
        DslExpr::Var(idx) => {
            state
                .vars
                .get(*idx)
                .copied()
                .ok_or(ScriptDomainError::InvalidVariableIndex {
                    index: *idx,
                    num_vars: state.vars.len(),
                })
        }
        DslExpr::Spot(asset) => {
            state
                .spots
                .get(*asset)
                .copied()
                .ok_or(ScriptDomainError::MissingAssetDomain {
                    asset: *asset,
                    available: state.spots.len(),
                })
        }
        DslExpr::Fixing { asset, fixing } => {
            if let Some(v) = env.historical.get(*asset, *fixing) {
                return IntervalBounds::point(v);
            }
            if *fixing > event_idx {
                return Err(ScriptDomainError::InvalidFixingReference {
                    asset: *asset,
                    fixing: *fixing,
                    reason: format!(
                        "fixing index {fixing} exceeds current event index {event_idx} and is absent from historical table"
                    ),
                });
            }
            if *fixing == event_idx {
                return state.spots.get(*asset).copied().ok_or(
                    ScriptDomainError::MissingAssetDomain {
                        asset: *asset,
                        available: state.spots.len(),
                    },
                );
            }
            state
                .fixing_history
                .get(*fixing)
                .and_then(|row| row.get(*asset))
                .copied()
                .ok_or(ScriptDomainError::MissingAssetDomain {
                    asset: *asset,
                    available: state.spots.len(),
                })
        }
        DslExpr::Hist { asset, time, value } => {
            if *time <= 0.0 {
                IntervalBounds::point(*value)
            } else {
                state
                    .spots
                    .get(*asset)
                    .copied()
                    .ok_or(ScriptDomainError::MissingAssetDomain {
                        asset: *asset,
                        available: state.spots.len(),
                    })
            }
        }
        DslExpr::Neg(x) => Ok(eval_expr_bounds(x, event_idx, env, state)?.checked_neg()),
        DslExpr::Add(a, b) => {
            let la = eval_expr_bounds(a, event_idx, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, env, state)?;
            la.checked_add(lb)
        }
        DslExpr::Sub(a, b) => {
            let la = eval_expr_bounds(a, event_idx, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, env, state)?;
            la.checked_sub(lb)
        }
        DslExpr::Mul(a, b) => {
            let la = eval_expr_bounds(a, event_idx, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, env, state)?;
            la.checked_mul(lb)
        }
        DslExpr::Div(a, b) => {
            let la = eval_expr_bounds(a, event_idx, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, env, state)?;
            la.checked_div(lb)
        }
        DslExpr::Min(a, b) => {
            let la = eval_expr_bounds(a, event_idx, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, env, state)?;
            Ok(la.min_bounds(lb))
        }
        DslExpr::Max(a, b) => {
            let la = eval_expr_bounds(a, event_idx, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, env, state)?;
            Ok(la.max_bounds(lb))
        }
        DslExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            let lx = eval_expr_bounds(x, event_idx, env, state)?;
            let lt = eval_expr_bounds(threshold, event_idx, env, state)?;
            lx.smooth_step_bounds(lt, *half_width)
        }
        DslExpr::Barrier {
            x,
            threshold,
            half_width,
        } => {
            let lx = eval_expr_bounds(x, event_idx, env, state)?;
            let lt = IntervalBounds::point(*threshold)?;
            lx.smooth_step_bounds(lt, *half_width)
        }
    }
}

fn eval_cond_bounds(
    cond: &DslCond,
    event_idx: usize,
    env: &ScriptDomainEnv,
    state: &AbstractState,
) -> Result<CondEvalInfo, ScriptDomainError> {
    let hw = env.default_half_width.max(0.0);
    match cond {
        DslCond::Compare { lhs, op, rhs } => {
            let l = eval_expr_bounds(lhs, event_idx, env, state)?;
            let r = eval_expr_bounds(rhs, event_idx, env, state)?;
            let (margin, strict) = match op {
                CmpOp::Gt => (l.checked_sub(r)?, true),
                CmpOp::Ge => (l.checked_sub(r)?, false),
                CmpOp::Lt => (r.checked_sub(l)?, true),
                CmpOp::Le => (r.checked_sub(l)?, false),
            };
            let status = if hw > 0.0 {
                if margin.lo >= hw {
                    ConditionStatus::AlwaysTrue
                } else if margin.hi <= -hw {
                    ConditionStatus::AlwaysFalse
                } else {
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: margin.lo,
                        margin_hi: margin.hi,
                    }
                }
            } else if strict {
                if margin.lo > 0.0 {
                    ConditionStatus::AlwaysTrue
                } else if margin.hi <= 0.0 {
                    ConditionStatus::AlwaysFalse
                } else {
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: margin.lo,
                        margin_hi: margin.hi,
                    }
                }
            } else if margin.lo >= 0.0 {
                ConditionStatus::AlwaysTrue
            } else if margin.hi < 0.0 {
                ConditionStatus::AlwaysFalse
            } else {
                ConditionStatus::FuzzyBoundary {
                    margin_lo: margin.lo,
                    margin_hi: margin.hi,
                }
            };
            let simplified =
                matches!(status, ConditionStatus::FuzzyBoundary { .. }).then(|| cond.clone());
            Ok(CondEvalInfo {
                status,
                margin,
                simplified,
            })
        }
        DslCond::Not(inner) => {
            let c = eval_cond_bounds(inner, event_idx, env, state)?;
            let neg_margin = c.margin.checked_neg();
            let (status, simplified) = match c.status {
                ConditionStatus::AlwaysTrue => (ConditionStatus::AlwaysFalse, None),
                ConditionStatus::AlwaysFalse => (ConditionStatus::AlwaysTrue, None),
                ConditionStatus::FuzzyBoundary { .. } => (
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: neg_margin.lo,
                        margin_hi: neg_margin.hi,
                    },
                    c.simplified.map(|s| DslCond::Not(Box::new(s))),
                ),
            };
            Ok(CondEvalInfo {
                status,
                margin: neg_margin,
                simplified,
            })
        }
        DslCond::And(a, b) => {
            let ca = eval_cond_bounds(a, event_idx, env, state)?;
            let cb = eval_cond_bounds(b, event_idx, env, state)?;
            let margin = ca.margin.min_bounds(cb.margin);
            let (status, simplified) = if ca.status == ConditionStatus::AlwaysFalse
                || cb.status == ConditionStatus::AlwaysFalse
            {
                (ConditionStatus::AlwaysFalse, None)
            } else if ca.status == ConditionStatus::AlwaysTrue
                && cb.status == ConditionStatus::AlwaysTrue
            {
                (ConditionStatus::AlwaysTrue, None)
            } else if ca.status == ConditionStatus::AlwaysTrue {
                (
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: cb.margin.lo,
                        margin_hi: cb.margin.hi,
                    },
                    cb.simplified,
                )
            } else if cb.status == ConditionStatus::AlwaysTrue {
                (
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: ca.margin.lo,
                        margin_hi: ca.margin.hi,
                    },
                    ca.simplified,
                )
            } else {
                (
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: margin.lo,
                        margin_hi: margin.hi,
                    },
                    Some(DslCond::And(
                        Box::new(ca.simplified.unwrap_or_else(|| (**a).clone())),
                        Box::new(cb.simplified.unwrap_or_else(|| (**b).clone())),
                    )),
                )
            };
            Ok(CondEvalInfo {
                status,
                margin,
                simplified,
            })
        }
        DslCond::Or(a, b) => {
            let ca = eval_cond_bounds(a, event_idx, env, state)?;
            let cb = eval_cond_bounds(b, event_idx, env, state)?;
            let margin = ca.margin.max_bounds(cb.margin);
            let (status, simplified) = if ca.status == ConditionStatus::AlwaysTrue
                || cb.status == ConditionStatus::AlwaysTrue
            {
                (ConditionStatus::AlwaysTrue, None)
            } else if ca.status == ConditionStatus::AlwaysFalse
                && cb.status == ConditionStatus::AlwaysFalse
            {
                (ConditionStatus::AlwaysFalse, None)
            } else if ca.status == ConditionStatus::AlwaysFalse {
                (
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: cb.margin.lo,
                        margin_hi: cb.margin.hi,
                    },
                    cb.simplified,
                )
            } else if cb.status == ConditionStatus::AlwaysFalse {
                (
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: ca.margin.lo,
                        margin_hi: ca.margin.hi,
                    },
                    ca.simplified,
                )
            } else {
                (
                    ConditionStatus::FuzzyBoundary {
                        margin_lo: margin.lo,
                        margin_hi: margin.hi,
                    },
                    Some(DslCond::Or(
                        Box::new(ca.simplified.unwrap_or_else(|| (**a).clone())),
                        Box::new(cb.simplified.unwrap_or_else(|| (**b).clone())),
                    )),
                )
            };
            Ok(CondEvalInfo {
                status,
                margin,
                simplified,
            })
        }
    }
}

/// Refine variable and spot bounds inside a `then` (`when_true = true`) or `else`
/// (`when_true = false`) branch by accounting for the fuzzy transition width `half_width`.
fn refine_state_for_cond(
    cond: &DslCond,
    when_true: bool,
    half_width: f64,
    event_idx: usize,
    env: &ScriptDomainEnv,
    state: &mut AbstractState,
) {
    let hw = half_width.max(0.0);
    match cond {
        DslCond::Not(inner) => {
            refine_state_for_cond(inner, !when_true, hw, event_idx, env, state);
        }
        DslCond::And(a, b) => {
            if when_true {
                refine_state_for_cond(a, true, hw, event_idx, env, state);
                refine_state_for_cond(b, true, hw, event_idx, env, state);
            }
        }
        DslCond::Or(a, b) => {
            if !when_true {
                refine_state_for_cond(a, false, hw, event_idx, env, state);
                refine_state_for_cond(b, false, hw, event_idx, env, state);
            }
        }
        DslCond::Compare { lhs, op, rhs } => {
            let effective_ge = match (op, when_true) {
                (CmpOp::Gt | CmpOp::Ge, true) | (CmpOp::Lt | CmpOp::Le, false) => true,
                (CmpOp::Lt | CmpOp::Le, true) | (CmpOp::Gt | CmpOp::Ge, false) => false,
            };
            if let Ok(rhs_b) = eval_expr_bounds(rhs, event_idx, env, state) {
                let c = if effective_ge {
                    add_down(rhs_b.lo, -hw)
                } else {
                    add_up(rhs_b.hi, hw)
                };
                if c.is_finite() {
                    apply_target_refinement(lhs, c, effective_ge, event_idx, env, state);
                }
            }
            if let Ok(lhs_b) = eval_expr_bounds(lhs, event_idx, env, state) {
                let c = if !effective_ge {
                    add_down(lhs_b.lo, -hw)
                } else {
                    add_up(lhs_b.hi, hw)
                };
                if c.is_finite() {
                    apply_target_refinement(rhs, c, !effective_ge, event_idx, env, state);
                }
            }
        }
    }
}

fn eval_const_bounds(expr: &DslExpr, historical: &HistoricalFixings) -> Option<IntervalBounds> {
    match expr {
        DslExpr::Const(v) => IntervalBounds::point(*v).ok(),
        DslExpr::Fixing { asset, fixing } => historical
            .get(*asset, *fixing)
            .and_then(|v| IntervalBounds::point(v).ok()),
        DslExpr::Hist { time, value, .. } if *time <= 0.0 => IntervalBounds::point(*value).ok(),
        DslExpr::Neg(x) => Some(eval_const_bounds(x, historical)?.checked_neg()),
        DslExpr::Add(a, b) => eval_const_bounds(a, historical)?
            .checked_add(eval_const_bounds(b, historical)?)
            .ok(),
        DslExpr::Sub(a, b) => eval_const_bounds(a, historical)?
            .checked_sub(eval_const_bounds(b, historical)?)
            .ok(),
        DslExpr::Mul(a, b) => eval_const_bounds(a, historical)?
            .checked_mul(eval_const_bounds(b, historical)?)
            .ok(),
        DslExpr::Div(a, b) => eval_const_bounds(a, historical)?
            .checked_div(eval_const_bounds(b, historical)?)
            .ok(),
        DslExpr::Min(a, b) => {
            Some(eval_const_bounds(a, historical)?.min_bounds(eval_const_bounds(b, historical)?))
        }
        DslExpr::Max(a, b) => {
            Some(eval_const_bounds(a, historical)?.max_bounds(eval_const_bounds(b, historical)?))
        }
        _ => None,
    }
}

/// Invert a scalar inequality `x * k >= c` (`is_lower == true`) or `x * k <= c` (`is_lower == false`)
/// for a strictly nonzero interval `k`, returning `(bound_for_x, new_is_lower)`.
fn invert_mul_bound(c: f64, k: IntervalBounds, is_lower: bool) -> Option<(f64, bool)> {
    let (next_c, next_is_lower) = if k.lo > 0.0 {
        if is_lower {
            let denom = if c >= 0.0 { k.hi } else { k.lo };
            (div_down(c, denom), true)
        } else {
            let denom = if c >= 0.0 { k.lo } else { k.hi };
            (div_up(c, denom), false)
        }
    } else if k.hi < 0.0 {
        if is_lower {
            let denom = if c <= 0.0 { k.hi } else { k.lo };
            (div_up(c, denom), false)
        } else {
            let denom = if c <= 0.0 { k.lo } else { k.hi };
            (div_down(c, denom), true)
        }
    } else {
        return None;
    };
    next_c.is_finite().then_some((next_c, next_is_lower))
}

/// Invert a scalar inequality `x / k >= c` (`is_lower == true`) or `x / k <= c` (`is_lower == false`)
/// for a strictly nonzero interval `k`, returning `(bound_for_x, new_is_lower)`.
fn invert_div_bound(c: f64, k: IntervalBounds, is_lower: bool) -> Option<(f64, bool)> {
    let (next_c, next_is_lower) = if k.lo > 0.0 {
        if is_lower {
            let factor = if c >= 0.0 { k.lo } else { k.hi };
            (mul_down(c, factor), true)
        } else {
            let factor = if c >= 0.0 { k.hi } else { k.lo };
            (mul_up(c, factor), false)
        }
    } else if k.hi < 0.0 {
        if is_lower {
            let factor = if c <= 0.0 { k.lo } else { k.hi };
            (mul_up(c, factor), false)
        } else {
            let factor = if c <= 0.0 { k.hi } else { k.lo };
            (mul_down(c, factor), true)
        }
    } else {
        return None;
    };
    next_c.is_finite().then_some((next_c, next_is_lower))
}

fn apply_target_refinement(
    target: &DslExpr,
    c: f64,
    is_lower: bool,
    event_idx: usize,
    env: &ScriptDomainEnv,
    state: &mut AbstractState,
) {
    if !c.is_finite() {
        return;
    }
    match target {
        DslExpr::Spot(a) => apply_interval_bound(state.spots.get_mut(*a), c, is_lower),
        DslExpr::Var(v) => apply_interval_bound(state.vars.get_mut(*v), c, is_lower),
        DslExpr::Fixing { asset, fixing }
            if *fixing == event_idx && env.historical.get(*asset, *fixing).is_none() =>
        {
            apply_interval_bound(state.spots.get_mut(*asset), c, is_lower);
        }
        DslExpr::Hist { asset, time, .. } if *time > 0.0 => {
            apply_interval_bound(state.spots.get_mut(*asset), c, is_lower);
        }
        DslExpr::Neg(inner) => {
            apply_target_refinement(inner, -c, !is_lower, event_idx, env, state);
        }
        DslExpr::Add(a, b) => {
            let kb = eval_const_bounds(b, &env.historical)
                .or_else(|| eval_expr_bounds(b, event_idx, env, state).ok());
            let ka = eval_const_bounds(a, &env.historical)
                .or_else(|| eval_expr_bounds(a, event_idx, env, state).ok());
            if let Some(kb) = kb {
                let next_c = if is_lower {
                    add_down(c, -kb.hi)
                } else {
                    add_up(c, -kb.lo)
                };
                apply_target_refinement(a, next_c, is_lower, event_idx, env, state);
            }
            if let Some(ka) = ka {
                let next_c = if is_lower {
                    add_down(c, -ka.hi)
                } else {
                    add_up(c, -ka.lo)
                };
                apply_target_refinement(b, next_c, is_lower, event_idx, env, state);
            }
        }
        DslExpr::Sub(a, b) => {
            let kb = eval_const_bounds(b, &env.historical)
                .or_else(|| eval_expr_bounds(b, event_idx, env, state).ok());
            let ka = eval_const_bounds(a, &env.historical)
                .or_else(|| eval_expr_bounds(a, event_idx, env, state).ok());
            if let Some(kb) = kb {
                let next_c = if is_lower {
                    add_down(c, kb.lo)
                } else {
                    add_up(c, kb.hi)
                };
                apply_target_refinement(a, next_c, is_lower, event_idx, env, state);
            }
            if let Some(ka) = ka {
                let next_c = if is_lower {
                    add_up(ka.hi, -c)
                } else {
                    add_down(ka.lo, -c)
                };
                apply_target_refinement(b, next_c, !is_lower, event_idx, env, state);
            }
        }
        DslExpr::Mul(a, b) => {
            if let Some(kb) = eval_const_bounds(b, &env.historical)
                && let Some((next_c, next_is_lower)) = invert_mul_bound(c, kb, is_lower)
            {
                apply_target_refinement(a, next_c, next_is_lower, event_idx, env, state);
            } else if let Some(ka) = eval_const_bounds(a, &env.historical)
                && let Some((next_c, next_is_lower)) = invert_mul_bound(c, ka, is_lower)
            {
                apply_target_refinement(b, next_c, next_is_lower, event_idx, env, state);
            }
        }
        DslExpr::Div(a, b) => {
            if let Some(kb) = eval_const_bounds(b, &env.historical)
                && let Some((next_c, next_is_lower)) = invert_div_bound(c, kb, is_lower)
            {
                apply_target_refinement(a, next_c, next_is_lower, event_idx, env, state);
            }
        }
        DslExpr::Min(a, b) if is_lower => {
            apply_target_refinement(a, c, true, event_idx, env, state);
            apply_target_refinement(b, c, true, event_idx, env, state);
        }
        DslExpr::Max(a, b) if !is_lower => {
            apply_target_refinement(a, c, false, event_idx, env, state);
            apply_target_refinement(b, c, false, event_idx, env, state);
        }
        _ => {}
    }
}

fn apply_interval_bound(slot: Option<&mut IntervalBounds>, bound: f64, is_lower: bool) {
    let Some(cur) = slot else {
        return;
    };
    if !bound.is_finite() {
        return;
    }
    if is_lower {
        if bound > cur.lo && bound <= cur.hi {
            cur.lo = normalize_zero(bound);
        }
    } else if bound < cur.hi && bound >= cur.lo {
        cur.hi = normalize_zero(bound);
    }
}

#[inline]
fn smooth_barrier_f64(x: f64, threshold: f64, half_width: f64) -> f64 {
    if half_width <= 0.0 {
        return if x >= threshold { 1.0 } else { 0.0 };
    }
    let u = (x - threshold) / half_width;
    if u <= -1.0 {
        0.0
    } else if u >= 1.0 {
        1.0
    } else {
        (0.5 + 15.0 * u / 16.0 - 5.0 * u * u * u / 8.0 + 3.0 * u * u * u * u * u / 16.0)
            .clamp(0.0, 1.0)
    }
}

#[inline]
fn smooth_barrier_grad_f64(x: f64, threshold: f64, half_width: f64) -> f64 {
    if half_width <= 0.0 {
        return 0.0;
    }
    let u = (x - threshold) / half_width;
    if u <= -1.0 || u >= 1.0 {
        0.0
    } else {
        let one_minus_u2 = 1.0 - u * u;
        (15.0 / 16.0) * one_minus_u2 * one_minus_u2 / half_width
    }
}

#[inline]
pub(crate) fn smooth_step_c2_real<T: Real>(
    x: T,
    threshold: T,
    half_width: f64,
    strict_at_zero: bool,
) -> T {
    let diff = x - threshold;
    if half_width <= 0.0 {
        let cond = if strict_at_zero {
            diff.val() > 0.0
        } else {
            diff.val() >= 0.0
        };
        return if cond { T::one() } else { T::zero() };
    }
    let u = diff / half_width;
    if u.val() <= -1.0 {
        T::zero()
    } else if u.val() >= 1.0 {
        T::one()
    } else {
        let u3 = u * u * u;
        let u5 = u3 * u * u;
        let poly = T::from_f64(0.5) + u * 15.0 / 16.0 - u3 * 5.0 / 8.0 + u5 * 3.0 / 16.0;
        poly.max_val(T::zero()).min_val(T::one())
    }
}

/// Configuration for lowering a [`ScriptDslProgram`] to a static
/// [`CompiledMultiAssetScript`] (`SsaProgram`).
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptLoweringConfig {
    pub half_width: f64,
    pub discount_rate: f64,
    pub historical: HistoricalFixings,
    pub max_registers: usize,
    pub multi_currency: Option<MultiCurrencyLoweringEnv>,
}

impl Default for ScriptLoweringConfig {
    fn default() -> Self {
        Self {
            half_width: 0.0,
            discount_rate: 0.0,
            historical: HistoricalFixings::default(),
            max_registers: u16::MAX as usize,
            multi_currency: None,
        }
    }
}

impl ScriptLoweringConfig {
    pub fn new(half_width: f64, discount_rate: f64) -> Self {
        Self {
            half_width,
            discount_rate,
            ..Self::default()
        }
    }

    pub fn with_historical(mut self, historical: HistoricalFixings) -> Self {
        self.historical = historical;
        self
    }

    pub fn with_max_registers(mut self, max_registers: usize) -> Self {
        self.max_registers = max_registers;
        self
    }

    /// Supply per-currency discount curves and FX bindings so multi-currency `Pay`
    /// statements lower to explicit SSA discount-factor and FX-conversion slots.
    pub fn with_multi_currency(mut self, env: MultiCurrencyLoweringEnv) -> Self {
        self.multi_currency = Some(env);
        self
    }
}

/// Static SSA-lowered multi-asset script backed by [`SsaProgram`], supporting
/// 8-lane `F64x8` SIMD batch evaluation, zero-tape reverse-sweep AAD, and AMC LSMC.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledMultiAssetScript {
    pub ssa: SsaProgram,
    pub event_times: Vec<f64>,
    pub num_assets: usize,
    pub num_events: usize,
    pub half_width: f64,
    pub discount_rate: f64,
    pub multi_currency: Option<MultiCurrencySlotLayout>,
}

impl CompiledMultiAssetScript {
    #[inline]
    pub fn instruction_count(&self) -> usize {
        self.ssa.instructions.len()
    }

    /// Number of underlying spot/fixing slots (`num_events * num_assets`).
    #[inline]
    pub fn num_spot_slots(&self) -> usize {
        self.num_events * self.num_assets
    }

    /// Total SSA input slots (`spot_slots + bound DF slots + bound FX slots`).
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_spot_slots()
            + self
                .multi_currency
                .as_ref()
                .map_or(0, MultiCurrencySlotLayout::extra_slot_count)
    }

    #[inline]
    pub fn slot_index(&self, event_idx: usize, asset_idx: usize) -> usize {
        event_idx * self.num_assets + asset_idx
    }

    /// Evaluate a single flattened path (`path_spots[event_idx * num_assets + asset_idx]`).
    pub fn eval_path(&self, path_spots: &[f64]) -> Result<f64, ScriptingCompileError> {
        self.ssa.validate()?;
        let slots = self.num_slots();
        if path_spots.len() < slots {
            return Err(ScriptingCompileError::InvalidPath(format!(
                "path_spots has {} elements, expected at least {}",
                path_spots.len(),
                slots
            )));
        }
        if path_spots[..slots].iter().any(|x| !x.is_finite()) {
            return Err(ScriptingCompileError::NonFinite("path spot input"));
        }
        let mut regs = vec![0.0; self.ssa.registers];
        for (pc, op) in self.ssa.instructions.iter().enumerate() {
            match *op {
                SsaOpcode::Const(v) => regs[pc] = v,
                SsaOpcode::Asset(i) => regs[pc] = path_spots[i],
                SsaOpcode::Fixing { asset, fixing } => {
                    regs[pc] = path_spots
                        .get(fixing * self.num_assets + asset)
                        .copied()
                        .unwrap_or(0.0);
                }
                SsaOpcode::Var(_) => regs[pc] = 0.0,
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
                    regs[dst as usize] = regs[a as usize].max(regs[b as usize]);
                }
                SsaOpcode::Min { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].min(regs[b as usize]);
                }
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] =
                        smooth_barrier_f64(regs[x as usize], threshold, half_width);
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] =
                        smooth_barrier_f64(regs[x as usize], regs[threshold as usize], half_width);
                }
                SsaOpcode::Continuation { dst, .. } => {
                    regs[dst as usize] = 0.0;
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    let iv = regs[intrinsic as usize];
                    let cv = regs[continuation as usize];
                    let w = smooth_barrier_f64(iv - cv, 0.0, half_width);
                    regs[dst as usize] = w * iv + (1.0 - w) * cv;
                }
            }
        }
        let out = regs[self.ssa.outputs[0] as usize];
        if !out.is_finite() {
            return Err(ScriptingCompileError::NonFinite("SSA output"));
        }
        Ok(out)
    }

    /// Evaluate an SoA batch of paths (`asset_slices.len() >= num_events * num_assets`,
    /// each slice of length `n_paths`) using 8-wide [`F64x8`] SIMD execution.
    pub fn eval_f64x8(&self, asset_slices: &[&[f64]]) -> Result<Vec<f64>, ScriptingCompileError> {
        self.ssa.validate()?;
        let slots = self.num_slots();
        let n_paths = asset_slices.first().map_or(0, |s| s.len());
        if n_paths == 0
            || asset_slices.len() < slots
            || asset_slices[..slots].iter().any(|s| s.len() != n_paths)
        {
            return Err(ScriptingCompileError::InvalidPath(
                "asset SoA slices must be non-empty, equally long, and cover all event*asset slots"
                    .into(),
            ));
        }
        if asset_slices[..slots]
            .iter()
            .any(|slice| slice.iter().any(|x| !x.is_finite()))
        {
            return Err(ScriptingCompileError::NonFinite("path spot input"));
        }

        let mut out = vec![0.0; n_paths];
        let chunks = n_paths / 8;
        let mut simd_regs = vec![F64x8::splat(0.0); self.ssa.registers];

        for chunk in 0..chunks {
            let base = chunk * 8;
            for (pc, op) in self.ssa.instructions.iter().enumerate() {
                match *op {
                    SsaOpcode::Const(v) => simd_regs[pc] = F64x8::splat(v),
                    SsaOpcode::Asset(i) => {
                        simd_regs[pc] = F64x8::from_slice(&asset_slices[i][base..base + 8]);
                    }
                    SsaOpcode::Fixing { asset, fixing } => {
                        let slot = fixing * self.num_assets + asset;
                        simd_regs[pc] = if slot < asset_slices.len() {
                            F64x8::from_slice(&asset_slices[slot][base..base + 8])
                        } else {
                            F64x8::splat(0.0)
                        };
                    }
                    SsaOpcode::Var(_) | SsaOpcode::Continuation { .. } => {
                        simd_regs[pc] = F64x8::splat(0.0);
                    }
                    SsaOpcode::Add { dst, a, b } => {
                        simd_regs[dst as usize] = simd_regs[a as usize] + simd_regs[b as usize];
                    }
                    SsaOpcode::Sub { dst, a, b } => {
                        simd_regs[dst as usize] = simd_regs[a as usize] - simd_regs[b as usize];
                    }
                    SsaOpcode::Mul { dst, a, b } => {
                        simd_regs[dst as usize] = simd_regs[a as usize] * simd_regs[b as usize];
                    }
                    SsaOpcode::Div { dst, a, b } => {
                        simd_regs[dst as usize] = simd_regs[a as usize] / simd_regs[b as usize];
                    }
                    SsaOpcode::Max { dst, a, b } => {
                        simd_regs[dst as usize] =
                            simd_regs[a as usize].simd_max(simd_regs[b as usize]);
                    }
                    SsaOpcode::Min { dst, a, b } => {
                        simd_regs[dst as usize] =
                            simd_regs[a as usize].simd_min(simd_regs[b as usize]);
                    }
                    SsaOpcode::SmoothBarrier {
                        dst,
                        x,
                        threshold,
                        half_width,
                    } => {
                        simd_regs[dst as usize] = simd_smooth_barrier(
                            simd_regs[x as usize],
                            F64x8::splat(threshold),
                            half_width,
                        );
                    }
                    SsaOpcode::SmoothStep {
                        dst,
                        x,
                        threshold,
                        half_width,
                    } => {
                        simd_regs[dst as usize] = simd_smooth_barrier(
                            simd_regs[x as usize],
                            simd_regs[threshold as usize],
                            half_width,
                        );
                    }
                    SsaOpcode::Exercise {
                        dst,
                        intrinsic,
                        continuation,
                        half_width,
                    } => {
                        let iv = simd_regs[intrinsic as usize];
                        let cv = simd_regs[continuation as usize];
                        let w = simd_smooth_barrier(iv - cv, F64x8::splat(0.0), half_width);
                        simd_regs[dst as usize] = w * iv + (F64x8::splat(1.0) - w) * cv;
                    }
                }
            }
            simd_regs[self.ssa.outputs[0] as usize].copy_to_slice(&mut out[base..base + 8]);
        }

        if chunks * 8 < n_paths {
            let mut single_path = vec![0.0; slots];
            for path_idx in (chunks * 8)..n_paths {
                for slot in 0..slots {
                    single_path[slot] = asset_slices[slot][path_idx];
                }
                out[path_idx] = self.eval_path(&single_path)?;
            }
        }

        if out.iter().any(|x| !x.is_finite()) {
            return Err(ScriptingCompileError::NonFinite("SIMD SSA output"));
        }
        Ok(out)
    }

    /// Evaluate a single path and run a zero-tape SSA reverse-mode adjoint sweep,
    /// returning `(pv, d_pv_d_path_spots)`.
    pub fn eval_path_aad(
        &self,
        path_spots: &[f64],
    ) -> Result<(f64, Vec<f64>), ScriptingCompileError> {
        self.ssa.validate()?;
        let slots = self.num_slots();
        if path_spots.len() < slots {
            return Err(ScriptingCompileError::InvalidPath(format!(
                "path_spots has {} elements, expected at least {}",
                path_spots.len(),
                slots
            )));
        }
        if path_spots[..slots].iter().any(|x| !x.is_finite()) {
            return Err(ScriptingCompileError::NonFinite("path spot input"));
        }
        let mut regs = vec![0.0; self.ssa.registers];
        for (pc, op) in self.ssa.instructions.iter().enumerate() {
            match *op {
                SsaOpcode::Const(v) => regs[pc] = v,
                SsaOpcode::Asset(i) => regs[pc] = path_spots[i],
                SsaOpcode::Fixing { asset, fixing } => {
                    regs[pc] = path_spots
                        .get(fixing * self.num_assets + asset)
                        .copied()
                        .unwrap_or(0.0);
                }
                SsaOpcode::Var(_) | SsaOpcode::Continuation { .. } => regs[pc] = 0.0,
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
                    regs[dst as usize] = regs[a as usize].max(regs[b as usize]);
                }
                SsaOpcode::Min { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].min(regs[b as usize]);
                }
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] =
                        smooth_barrier_f64(regs[x as usize], threshold, half_width);
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] =
                        smooth_barrier_f64(regs[x as usize], regs[threshold as usize], half_width);
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    let iv = regs[intrinsic as usize];
                    let cv = regs[continuation as usize];
                    let w = smooth_barrier_f64(iv - cv, 0.0, half_width);
                    regs[dst as usize] = w * iv + (1.0 - w) * cv;
                }
            }
        }
        let out_reg = self.ssa.outputs[0] as usize;
        let pv = regs[out_reg];
        if !pv.is_finite() {
            return Err(ScriptingCompileError::NonFinite("SSA output"));
        }

        let mut bar_regs = vec![0.0; self.ssa.registers];
        let mut bar_spots = vec![0.0; slots];
        bar_regs[out_reg] = 1.0;

        for (pc, op) in self.ssa.instructions.iter().enumerate().rev() {
            match *op {
                SsaOpcode::Const(_) | SsaOpcode::Var(_) | SsaOpcode::Continuation { .. } => {}
                SsaOpcode::Asset(i) => {
                    bar_spots[i] += bar_regs[pc];
                }
                SsaOpcode::Fixing { asset, fixing } => {
                    let slot = fixing * self.num_assets + asset;
                    if slot < slots {
                        bar_spots[slot] += bar_regs[pc];
                    }
                }
                SsaOpcode::Add { dst, a, b } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    bar_regs[a as usize] += bar;
                    bar_regs[b as usize] += bar;
                }
                SsaOpcode::Sub { dst, a, b } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    bar_regs[a as usize] += bar;
                    bar_regs[b as usize] -= bar;
                }
                SsaOpcode::Mul { dst, a, b } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    bar_regs[a as usize] += bar * regs[b as usize];
                    bar_regs[b as usize] += bar * regs[a as usize];
                }
                SsaOpcode::Div { dst, a, b } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    let ra = regs[a as usize];
                    let rb = regs[b as usize];
                    bar_regs[a as usize] += bar / rb;
                    let wb = if ra == 0.0 && rb != 0.0 && rb.is_finite() {
                        0.0
                    } else {
                        let rb2 = rb * rb;
                        if rb2 != 0.0 && rb2.is_finite() {
                            -ra / rb2
                        } else {
                            -(ra / rb) / rb
                        }
                    };
                    if wb != 0.0 {
                        bar_regs[b as usize] += bar * wb;
                    }
                }
                SsaOpcode::Max { dst, a, b } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    if regs[a as usize] >= regs[b as usize] {
                        bar_regs[a as usize] += bar;
                    } else {
                        bar_regs[b as usize] += bar;
                    }
                }
                SsaOpcode::Min { dst, a, b } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    if regs[a as usize] <= regs[b as usize] {
                        bar_regs[a as usize] += bar;
                    } else {
                        bar_regs[b as usize] += bar;
                    }
                }
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    let g = smooth_barrier_grad_f64(regs[x as usize], threshold, half_width);
                    bar_regs[x as usize] += bar * g;
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    let g = smooth_barrier_grad_f64(
                        regs[x as usize],
                        regs[threshold as usize],
                        half_width,
                    );
                    bar_regs[x as usize] += bar * g;
                    bar_regs[threshold as usize] -= bar * g;
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    let bar = bar_regs[dst as usize];
                    if bar == 0.0 {
                        continue;
                    }
                    let iv = regs[intrinsic as usize];
                    let cv = regs[continuation as usize];
                    let diff = iv - cv;
                    let w = smooth_barrier_f64(diff, 0.0, half_width);
                    let dw = smooth_barrier_grad_f64(diff, 0.0, half_width);
                    bar_regs[intrinsic as usize] += bar * (w + dw * diff);
                    bar_regs[continuation as usize] += bar * ((1.0 - w) - dw * diff);
                }
            }
        }
        if bar_spots.iter().any(|g| !g.is_finite()) {
            return Err(ScriptingCompileError::NonFinite("SSA reverse gradient"));
        }
        Ok((pv, bar_spots))
    }

    /// Batch SoA forward + reverse-sweep AAD returning `(pvs, d_pvs_by_slot)`.
    pub fn eval_soa_aad(
        &self,
        asset_slices: &[&[f64]],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), ScriptingCompileError> {
        let slots = self.num_slots();
        let n_paths = asset_slices.first().map_or(0, |s| s.len());
        if n_paths == 0
            || asset_slices.len() < slots
            || asset_slices[..slots].iter().any(|s| s.len() != n_paths)
        {
            return Err(ScriptingCompileError::InvalidPath(
                "asset SoA slices must be non-empty, equally long, and cover all event*asset slots"
                    .into(),
            ));
        }
        if asset_slices[..slots]
            .iter()
            .any(|slice| slice.iter().any(|x| !x.is_finite()))
        {
            return Err(ScriptingCompileError::NonFinite("path spot input"));
        }
        let mut pvs = Vec::with_capacity(n_paths);
        let mut grads_by_slot = vec![vec![0.0; n_paths]; slots];
        let mut path_buf = vec![0.0; slots];
        for path_idx in 0..n_paths {
            for slot in 0..slots {
                path_buf[slot] = asset_slices[slot][path_idx];
            }
            let (pv, grad) = self.eval_path_aad(&path_buf)?;
            pvs.push(pv);
            for slot in 0..slots {
                grads_by_slot[slot][path_idx] = grad[slot];
            }
        }
        Ok((pvs, grads_by_slot))
    }

    /// Evaluate American Monte Carlo (LSMC) early-exercise blend against the
    /// compiled continuation payoffs using deterministic ridge regression.
    pub fn eval_amc_lsmc(
        &self,
        asset_slices: &[&[f64]],
        exercise_intrinsic: &[f64],
        basis_phi: &[f64],
        n_basis: usize,
        ridge: f64,
    ) -> Result<Vec<f64>, ScriptingCompileError> {
        let continuation_realized = self.eval_f64x8(asset_slices)?;
        let n_paths = continuation_realized.len();
        if exercise_intrinsic.len() != n_paths {
            return Err(ScriptingCompileError::InvalidInput(
                "AMC intrinsic vector length must match path count".into(),
            ));
        }
        let beta = ridge_regression(basis_phi, &continuation_realized, n_paths, n_basis, ridge)?;
        let mut blended = Vec::with_capacity(n_paths);
        for row in 0..n_paths {
            let fitted = (0..n_basis)
                .map(|j| basis_phi[row * n_basis + j] * beta[j])
                .sum::<f64>();
            let (val, _) =
                continuation_exercise_decision(exercise_intrinsic[row], fitted, self.half_width);
            if !val.is_finite() {
                return Err(ScriptingCompileError::NonFinite("AMC blended value"));
            }
            blended.push(val);
        }
        Ok(blended)
    }
}

#[inline]
pub(crate) fn simd_smooth_barrier(x: F64x8, threshold: F64x8, half_width: f64) -> F64x8 {
    let zero = F64x8::splat(0.0);
    let one = F64x8::splat(1.0);
    if half_width <= 0.0 {
        return x.simd_ge(threshold).select(one, zero);
    }
    let u = (x - threshold) / F64x8::splat(half_width);
    let neg_one = F64x8::splat(-1.0);
    let uc = u.simd_max(neg_one).simd_min(one);
    let u3 = uc * uc * uc;
    let u5 = u3 * uc * uc;
    let poly = (F64x8::splat(0.5) + F64x8::splat(15.0) * uc / F64x8::splat(16.0)
        - F64x8::splat(5.0) * u3 / F64x8::splat(8.0)
        + F64x8::splat(3.0) * u5 / F64x8::splat(16.0))
    .simd_clamp(zero, one);
    let hi_clamped = u.simd_ge(one).select(one, poly);
    u.simd_le(neg_one).select(zero, hi_clamped)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum SsaMemoKey {
    Const(u64),
    Asset(usize),
    Add(u16, u16),
    Sub(u16, u16),
    Mul(u16, u16),
    Div(u16, u16),
    Max(u16, u16),
    Min(u16, u16),
    SmoothBarrier { x: u16, thr_bits: u64, hw_bits: u64 },
    SmoothStep { x: u16, thr: u16, hw_bits: u64 },
}

struct SsaBuilder {
    instructions: Vec<SsaOpcode>,
    const_vals: Vec<Option<f64>>,
    memo: HashMap<SsaMemoKey, u16>,
    max_registers: usize,
}

impl SsaBuilder {
    fn new(max_registers: usize) -> Self {
        Self {
            instructions: Vec::new(),
            const_vals: Vec::new(),
            memo: HashMap::new(),
            max_registers: max_registers.min(u16::MAX as usize),
        }
    }

    fn push_op(
        &mut self,
        op: SsaOpcode,
        const_val: Option<f64>,
    ) -> Result<u16, ScriptingCompileError> {
        let next = self.instructions.len();
        if next >= self.max_registers {
            return Err(ScriptingCompileError::RegisterOverflow {
                needed: next + 1,
                limit: self.max_registers,
            });
        }
        self.instructions.push(op);
        self.const_vals.push(const_val);
        Ok(next as u16)
    }

    fn emit_const(&mut self, value: f64) -> Result<u16, ScriptingCompileError> {
        if !value.is_finite() {
            return Err(ScriptingCompileError::NonFinite("SSA constant"));
        }
        let v = normalize_zero(value);
        let key = SsaMemoKey::Const(v.to_bits());
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let reg = self.push_op(SsaOpcode::Const(v), Some(v))?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_asset(&mut self, slot: usize) -> Result<u16, ScriptingCompileError> {
        let key = SsaMemoKey::Asset(slot);
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let reg = self.push_op(SsaOpcode::Asset(slot), None)?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn const_of(&self, reg: u16) -> Option<f64> {
        self.const_vals.get(reg as usize).copied().flatten()
    }

    fn emit_add(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b)) {
            return self.emit_const(va + vb);
        }
        if self.const_of(a) == Some(0.0) {
            return Ok(b);
        }
        if self.const_of(b) == Some(0.0) {
            return Ok(a);
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        let key = SsaMemoKey::Add(x, y);
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.instructions.len() as u16;
        let reg = self.push_op(SsaOpcode::Add { dst, a, b }, None)?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_sub(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b)) {
            return self.emit_const(va - vb);
        }
        if self.const_of(b) == Some(0.0) {
            return Ok(a);
        }
        let key = SsaMemoKey::Sub(a, b);
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.instructions.len() as u16;
        let reg = self.push_op(SsaOpcode::Sub { dst, a, b }, None)?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_mul(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b)) {
            return self.emit_const(va * vb);
        }
        if self.const_of(a) == Some(1.0) {
            return Ok(b);
        }
        if self.const_of(b) == Some(1.0) {
            return Ok(a);
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        let key = SsaMemoKey::Mul(x, y);
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.instructions.len() as u16;
        let reg = self.push_op(SsaOpcode::Mul { dst, a, b }, None)?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_div(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b))
            && vb != 0.0
        {
            return self.emit_const(va / vb);
        }
        if self.const_of(b) == Some(1.0) {
            return Ok(a);
        }
        let key = SsaMemoKey::Div(a, b);
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.instructions.len() as u16;
        let reg = self.push_op(SsaOpcode::Div { dst, a, b }, None)?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_max(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if a == b {
            return Ok(a);
        }
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b)) {
            return self.emit_const(va.max(vb));
        }
        let key = SsaMemoKey::Max(a, b);
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.instructions.len() as u16;
        let reg = self.push_op(SsaOpcode::Max { dst, a, b }, None)?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_min(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if a == b {
            return Ok(a);
        }
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b)) {
            return self.emit_const(va.min(vb));
        }
        let key = SsaMemoKey::Min(a, b);
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.instructions.len() as u16;
        let reg = self.push_op(SsaOpcode::Min { dst, a, b }, None)?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_smooth_barrier(
        &mut self,
        x: u16,
        threshold: f64,
        half_width: f64,
    ) -> Result<u16, ScriptingCompileError> {
        let thr = normalize_zero(threshold);
        let hw = normalize_zero(half_width);
        if let Some(vx) = self.const_of(x) {
            return self.emit_const(smooth_barrier_f64(vx, thr, hw));
        }
        let key = SsaMemoKey::SmoothBarrier {
            x,
            thr_bits: thr.to_bits(),
            hw_bits: hw.to_bits(),
        };
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.instructions.len() as u16;
        let reg = self.push_op(
            SsaOpcode::SmoothBarrier {
                dst,
                x,
                threshold: thr,
                half_width: hw,
            },
            None,
        )?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_smooth_step(
        &mut self,
        x: u16,
        threshold: u16,
        half_width: f64,
    ) -> Result<u16, ScriptingCompileError> {
        if let Some(thr_const) = self.const_of(threshold) {
            return self.emit_smooth_barrier(x, thr_const, half_width);
        }
        let hw = normalize_zero(half_width);
        let key = SsaMemoKey::SmoothStep {
            x,
            thr: threshold,
            hw_bits: hw.to_bits(),
        };
        if let Some(&reg) = self.memo.get(&key) {
            return Ok(reg);
        }
        let dst = self.instructions.len() as u16;
        let reg = self.push_op(
            SsaOpcode::SmoothStep {
                dst,
                x,
                threshold,
                half_width: hw,
            },
            None,
        )?;
        self.memo.insert(key, reg);
        Ok(reg)
    }

    fn emit_mux(&mut self, w: u16, v_then: u16, v_else: u16) -> Result<u16, ScriptingCompileError> {
        if v_then == v_else {
            return Ok(v_then);
        }
        if self.const_of(w) == Some(1.0) {
            return Ok(v_then);
        }
        if self.const_of(w) == Some(0.0) {
            return Ok(v_else);
        }
        let one = self.emit_const(1.0)?;
        let one_minus_w = self.emit_sub(one, w)?;
        if self.const_of(v_else) == Some(0.0) {
            return self.emit_mul(w, v_then);
        }
        if self.const_of(v_then) == Some(0.0) {
            return self.emit_mul(one_minus_w, v_else);
        }
        let lhs = self.emit_mul(w, v_then)?;
        let rhs = self.emit_mul(one_minus_w, v_else)?;
        self.emit_add(lhs, rhs)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct GuardInterval {
    lo: Option<(f64, bool)>,
    hi: Option<(f64, bool)>,
}

#[derive(Clone)]
struct SsaLoweringState {
    vars: Vec<u16>,
    alive: u16,
    num_assets: usize,
    fixing_guards: Vec<GuardInterval>,
    var_guards: Vec<GuardInterval>,
    branch_depth: usize,
    branch_weight: Option<u16>,
}

/// Lower a multi-asset [`ScriptDslProgram`] via fuzzy if-conversion into a static
/// [`CompiledMultiAssetScript`]. Multi-currency `Pay` statements are supported when
/// `cfg.multi_currency` supplies a [`MultiCurrencyLoweringEnv`].
pub fn lower_to_compiled_multi_asset(
    prog: &ScriptDslProgram,
    cfg: &ScriptLoweringConfig,
) -> Result<CompiledMultiAssetScript, ScriptDomainError> {
    if !cfg.half_width.is_finite() || cfg.half_width < 0.0 {
        return Err(ScriptDomainError::InvalidHalfWidth(cfg.half_width));
    }
    if !cfg.discount_rate.is_finite() {
        return Err(ScriptDomainError::InvalidEvaluationInput(
            "discount_rate must be finite".into(),
        ));
    }
    let single_currency_only = cfg.multi_currency.is_none();
    validate_program_structure(prog, &cfg.historical, single_currency_only)?;

    let num_assets = prog.num_assets();
    let num_events = prog.events.len();
    let spot_slots = num_events * num_assets;
    let mc_layout = match &cfg.multi_currency {
        Some(env) => Some(collect_multi_currency_layout(prog, env, spot_slots)?),
        None => None,
    };

    let mut builder = SsaBuilder::new(cfg.max_registers);

    let mut var_regs = Vec::with_capacity(prog.vars.len());
    for v in &prog.vars {
        var_regs.push(builder.emit_const(v.initial_value)?);
    }
    let alive = builder.emit_const(1.0)?;
    let mut total_pv = builder.emit_const(0.0)?;

    let mut state = SsaLoweringState {
        vars: var_regs,
        alive,
        num_assets,
        fixing_guards: vec![GuardInterval::default(); spot_slots],
        var_guards: vec![GuardInterval::default(); prog.vars.len()],
        branch_depth: 0,
        branch_weight: None,
    };

    for (event_idx, ev) in prog.events.iter().enumerate() {
        state.fixing_guards.fill(GuardInterval::default());
        let event_pv = lower_block_to_ssa(
            &ev.statements,
            event_idx,
            ev.time,
            num_assets,
            cfg,
            mc_layout.as_ref(),
            &mut builder,
            &mut state,
        )?;
        total_pv = builder.emit_add(total_pv, event_pv)?;
    }

    let total_slots = spot_slots
        + mc_layout
            .as_ref()
            .map_or(0, MultiCurrencySlotLayout::extra_slot_count);
    let registers = builder.instructions.len();
    let ssa = SsaProgram {
        instructions: builder.instructions,
        outputs: vec![total_pv],
        registers,
        num_assets: total_slots,
        num_vars: 0,
        fixing_count: 0,
    };
    ssa.validate()?;

    Ok(CompiledMultiAssetScript {
        ssa,
        event_times: prog.events.iter().map(|e| e.time).collect(),
        num_assets,
        num_events,
        half_width: cfg.half_width,
        discount_rate: cfg.discount_rate,
        multi_currency: mc_layout,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_cashflow_discount_and_fx(
    amt: u16,
    event_idx: usize,
    event_time: f64,
    currency_index: usize,
    discount_time: f64,
    cfg: &ScriptLoweringConfig,
    mc_layout: Option<&MultiCurrencySlotLayout>,
    builder: &mut SsaBuilder,
) -> Result<u16, ScriptDomainError> {
    let Some(layout) = mc_layout else {
        if currency_index != 0 {
            return Err(ScriptDomainError::MultiCurrencyUnsupportedInSsa { currency_index });
        }
        let df = (-cfg.discount_rate * discount_time).exp();
        let df_reg = builder.emit_const(df)?;
        return Ok(builder.emit_mul(amt, df_reg)?);
    };

    let fx_slot_opt = layout.fx_slot_index(event_idx, currency_index);
    let is_pathwise_foreign = currency_index != 0 && layout.is_pathwise_fx(currency_index);

    if is_pathwise_foreign
        && layout.pathwise_fx_discounting == PathwiseFxDiscounting::DomesticAtEventDate
    {
        let fx_slot = fx_slot_opt.ok_or_else(|| {
            ScriptDomainError::InvalidEvaluationInput(format!(
                "missing pathwise FX slot for event {event_idx}, currency {currency_index}"
            ))
        })?;
        let fx_reg = builder.emit_asset(fx_slot)?;
        let pay_t = normalize_zero(discount_time);
        let ev_t = normalize_zero(event_time);
        let eff_df = if pay_t.to_bits() == ev_t.to_bits() {
            let df0 = layout.df_slot_index(0, pay_t).ok_or_else(|| {
                ScriptDomainError::InvalidEvaluationInput(format!(
                    "missing domestic DF slot at t={pay_t}"
                ))
            })?;
            builder.emit_asset(df0)?
        } else {
            let df0_ev = layout.df_slot_index(0, ev_t).ok_or_else(|| {
                ScriptDomainError::InvalidEvaluationInput(format!(
                    "missing domestic DF slot at t={ev_t}"
                ))
            })?;
            let dfc_pay = layout.df_slot_index(currency_index, pay_t).ok_or_else(|| {
                ScriptDomainError::InvalidEvaluationInput(format!(
                    "missing currency {currency_index} DF slot at t={pay_t}"
                ))
            })?;
            let dfc_ev = layout.df_slot_index(currency_index, ev_t).ok_or_else(|| {
                ScriptDomainError::InvalidEvaluationInput(format!(
                    "missing currency {currency_index} DF slot at t={ev_t}"
                ))
            })?;
            let r_df0_ev = builder.emit_asset(df0_ev)?;
            let r_dfc_pay = builder.emit_asset(dfc_pay)?;
            let r_dfc_ev = builder.emit_asset(dfc_ev)?;
            let fwd_df = builder.emit_div(r_dfc_pay, r_dfc_ev)?;
            builder.emit_mul(r_df0_ev, fwd_df)?
        };
        let converted = builder.emit_mul(amt, fx_reg)?;
        return Ok(builder.emit_mul(converted, eff_df)?);
    }

    let df_slot = layout
        .df_slot_index(currency_index, discount_time)
        .ok_or_else(|| {
            ScriptDomainError::InvalidEvaluationInput(format!(
                "missing DF slot for currency {currency_index} at t={discount_time}"
            ))
        })?;
    let df_reg = builder.emit_asset(df_slot)?;
    let disc_amt = builder.emit_mul(amt, df_reg)?;
    if let Some(fx_slot) = fx_slot_opt {
        let fx_reg = builder.emit_asset(fx_slot)?;
        Ok(builder.emit_mul(disc_amt, fx_reg)?)
    } else {
        Ok(disc_amt)
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_block_to_ssa(
    stmts: &[DslStmt],
    event_idx: usize,
    event_time: f64,
    num_assets: usize,
    cfg: &ScriptLoweringConfig,
    mc_layout: Option<&MultiCurrencySlotLayout>,
    builder: &mut SsaBuilder,
    state: &mut SsaLoweringState,
) -> Result<u16, ScriptDomainError> {
    let mut block_pv = builder.emit_const(0.0)?;
    for stmt in stmts {
        match stmt {
            DslStmt::Assign { var, expr } => {
                let val = lower_expr_to_ssa(expr, event_idx, num_assets, cfg, builder, state)?;
                state.vars[*var] = val;
                state.var_guards[*var] =
                    infer_guarded_divisor_bounds(expr, event_idx, &cfg.historical, state)
                        .unwrap_or_default();
            }
            DslStmt::Pay {
                amount,
                currency_index,
                discount_time,
            } => {
                let amt = lower_expr_to_ssa(amount, event_idx, num_assets, cfg, builder, state)?;
                let disc_amt = emit_cashflow_discount_and_fx(
                    amt,
                    event_idx,
                    event_time,
                    *currency_index,
                    *discount_time,
                    cfg,
                    mc_layout,
                    builder,
                )?;
                let weighted = builder.emit_mul(state.alive, disc_amt)?;
                block_pv = builder.emit_add(block_pv, weighted)?;
            }
            DslStmt::Autocall {
                spot_expr,
                barrier,
                half_width,
                redemption,
                discount_time,
            } => {
                let x = lower_expr_to_ssa(spot_expr, event_idx, num_assets, cfg, builder, state)?;
                let w_ac = builder.emit_smooth_barrier(x, *barrier, *half_width)?;
                let red =
                    lower_expr_to_ssa(redemption, event_idx, num_assets, cfg, builder, state)?;
                let red_df = emit_cashflow_discount_and_fx(
                    red,
                    event_idx,
                    event_time,
                    0,
                    *discount_time,
                    cfg,
                    mc_layout,
                    builder,
                )?;
                let trig_pay = builder.emit_mul(w_ac, red_df)?;
                let weighted = builder.emit_mul(state.alive, trig_pay)?;
                block_pv = builder.emit_add(block_pv, weighted)?;

                let one = builder.emit_const(1.0)?;
                let survive = builder.emit_sub(one, w_ac)?;
                state.alive = builder.emit_mul(state.alive, survive)?;
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let w = lower_cond_to_ssa(cond, event_idx, num_assets, cfg, builder, state)?;

                let mut then_state = state.clone();
                then_state.branch_depth += 1;
                then_state.branch_weight = Some(match state.branch_weight {
                    Some(pw) => builder.emit_mul(pw, w)?,
                    None => w,
                });
                apply_ssa_branch_guard(
                    cond,
                    true,
                    cfg.half_width,
                    event_idx,
                    &cfg.historical,
                    &mut then_state,
                );
                let pv_then = lower_block_to_ssa(
                    then_body,
                    event_idx,
                    event_time,
                    num_assets,
                    cfg,
                    mc_layout,
                    builder,
                    &mut then_state,
                )?;

                let one = builder.emit_const(1.0)?;
                let one_minus_w = builder.emit_sub(one, w)?;
                let mut else_state = state.clone();
                else_state.branch_depth += 1;
                else_state.branch_weight = Some(match state.branch_weight {
                    Some(pw) => builder.emit_mul(pw, one_minus_w)?,
                    None => one_minus_w,
                });
                apply_ssa_branch_guard(
                    cond,
                    false,
                    cfg.half_width,
                    event_idx,
                    &cfg.historical,
                    &mut else_state,
                );
                let pv_else = lower_block_to_ssa(
                    else_body,
                    event_idx,
                    event_time,
                    num_assets,
                    cfg,
                    mc_layout,
                    builder,
                    &mut else_state,
                )?;

                for i in 0..state.vars.len() {
                    let prev_var = state.vars[i];
                    state.vars[i] = builder.emit_mux(w, then_state.vars[i], else_state.vars[i])?;
                    if state.vars[i] != prev_var || then_state.vars[i] != else_state.vars[i] {
                        state.var_guards[i] = GuardInterval::default();
                    }
                }
                state.alive = builder.emit_mux(w, then_state.alive, else_state.alive)?;
                let branch_pv = builder.emit_mux(w, pv_then, pv_else)?;
                block_pv = builder.emit_add(block_pv, branch_pv)?;
            }
        }
    }
    Ok(block_pv)
}

fn apply_ssa_branch_guard(
    cond: &DslCond,
    when_true: bool,
    half_width: f64,
    event_idx: usize,
    historical: &HistoricalFixings,
    state: &mut SsaLoweringState,
) {
    let hw = half_width.max(0.0);
    match cond {
        DslCond::Not(inner) => {
            apply_ssa_branch_guard(inner, !when_true, hw, event_idx, historical, state)
        }
        DslCond::And(a, b) if when_true => {
            apply_ssa_branch_guard(a, true, hw, event_idx, historical, state);
            apply_ssa_branch_guard(b, true, hw, event_idx, historical, state);
        }
        DslCond::Or(a, b) if !when_true => {
            apply_ssa_branch_guard(a, false, hw, event_idx, historical, state);
            apply_ssa_branch_guard(b, false, hw, event_idx, historical, state);
        }
        DslCond::Compare { lhs, op, rhs } => {
            let is_ge = matches!(
                (op, when_true),
                (CmpOp::Gt | CmpOp::Ge, true) | (CmpOp::Lt | CmpOp::Le, false)
            );
            let cmp_strict = hw == 0.0
                && matches!(
                    (op, when_true),
                    (CmpOp::Gt | CmpOp::Lt, true) | (CmpOp::Le | CmpOp::Ge, false)
                );
            if let Some(rhs_b) = eval_const_bounds(rhs, historical) {
                let c = if is_ge {
                    add_down(rhs_b.lo, -hw)
                } else {
                    add_up(rhs_b.hi, hw)
                };
                let strict = cmp_strict && rhs_b.lo == rhs_b.hi;
                if c.is_finite() {
                    record_guard_slot(lhs, c, is_ge, strict, event_idx, historical, state);
                }
            }
            if let Some(lhs_b) = eval_const_bounds(lhs, historical) {
                let c = if !is_ge {
                    add_down(lhs_b.lo, -hw)
                } else {
                    add_up(lhs_b.hi, hw)
                };
                let strict = cmp_strict && lhs_b.lo == lhs_b.hi;
                if c.is_finite() {
                    record_guard_slot(rhs, c, !is_ge, strict, event_idx, historical, state);
                }
            }
        }
        _ => {}
    }
}

fn record_guard_slot(
    target: &DslExpr,
    c: f64,
    is_lower: bool,
    is_strict: bool,
    event_idx: usize,
    historical: &HistoricalFixings,
    state: &mut SsaLoweringState,
) {
    if !c.is_finite() {
        return;
    }
    match target {
        DslExpr::Spot(a) => {
            let slot = event_idx * state.num_assets + *a;
            update_guard_entry(state.fixing_guards.get_mut(slot), c, is_lower, is_strict);
        }
        DslExpr::Var(v) => {
            update_guard_entry(state.var_guards.get_mut(*v), c, is_lower, is_strict);
        }
        DslExpr::Fixing { asset, fixing } if historical.get(*asset, *fixing).is_none() => {
            let slot = *fixing * state.num_assets + *asset;
            update_guard_entry(state.fixing_guards.get_mut(slot), c, is_lower, is_strict);
        }
        DslExpr::Hist { asset, time, .. } if *time > 0.0 => {
            let slot = event_idx * state.num_assets + *asset;
            update_guard_entry(state.fixing_guards.get_mut(slot), c, is_lower, is_strict);
        }
        DslExpr::Neg(inner) => {
            record_guard_slot(
                inner, -c, !is_lower, is_strict, event_idx, historical, state,
            );
        }
        DslExpr::Add(a, b) => {
            if let Some(kb) = eval_const_bounds(b, historical) {
                let next_c = if is_lower {
                    add_down(c, -kb.hi)
                } else {
                    add_up(c, -kb.lo)
                };
                let next_strict =
                    is_strict && kb.lo == kb.hi && add_down(c, -kb.hi) == add_up(c, -kb.lo);
                record_guard_slot(
                    a,
                    next_c,
                    is_lower,
                    next_strict,
                    event_idx,
                    historical,
                    state,
                );
            } else if let Some(ka) = eval_const_bounds(a, historical) {
                let next_c = if is_lower {
                    add_down(c, -ka.hi)
                } else {
                    add_up(c, -ka.lo)
                };
                let next_strict =
                    is_strict && ka.lo == ka.hi && add_down(c, -ka.hi) == add_up(c, -ka.lo);
                record_guard_slot(
                    b,
                    next_c,
                    is_lower,
                    next_strict,
                    event_idx,
                    historical,
                    state,
                );
            }
        }
        DslExpr::Sub(a, b) => {
            if let Some(kb) = eval_const_bounds(b, historical) {
                let next_c = if is_lower {
                    add_down(c, kb.lo)
                } else {
                    add_up(c, kb.hi)
                };
                let next_strict =
                    is_strict && kb.lo == kb.hi && add_down(c, kb.lo) == add_up(c, kb.hi);
                record_guard_slot(
                    a,
                    next_c,
                    is_lower,
                    next_strict,
                    event_idx,
                    historical,
                    state,
                );
            } else if let Some(ka) = eval_const_bounds(a, historical) {
                let next_c = if is_lower {
                    add_up(ka.hi, -c)
                } else {
                    add_down(ka.lo, -c)
                };
                let next_strict =
                    is_strict && ka.lo == ka.hi && add_down(ka.lo, -c) == add_up(ka.hi, -c);
                record_guard_slot(
                    b,
                    next_c,
                    !is_lower,
                    next_strict,
                    event_idx,
                    historical,
                    state,
                );
            }
        }
        DslExpr::Mul(a, b) => {
            if let Some(kb) = eval_const_bounds(b, historical)
                && let Some((next_c, next_is_lower)) = invert_mul_bound(c, kb, is_lower)
            {
                let next_strict = is_strict
                    && kb.lo == kb.hi
                    && (c == 0.0 || div_down(c, kb.lo) == div_up(c, kb.hi));
                record_guard_slot(
                    a,
                    next_c,
                    next_is_lower,
                    next_strict,
                    event_idx,
                    historical,
                    state,
                );
            } else if let Some(ka) = eval_const_bounds(a, historical)
                && let Some((next_c, next_is_lower)) = invert_mul_bound(c, ka, is_lower)
            {
                let next_strict = is_strict
                    && ka.lo == ka.hi
                    && (c == 0.0 || div_down(c, ka.lo) == div_up(c, ka.hi));
                record_guard_slot(
                    b,
                    next_c,
                    next_is_lower,
                    next_strict,
                    event_idx,
                    historical,
                    state,
                );
            }
        }
        DslExpr::Div(a, b) => {
            if let Some(kb) = eval_const_bounds(b, historical)
                && let Some((next_c, next_is_lower)) = invert_div_bound(c, kb, is_lower)
            {
                let next_strict = is_strict
                    && kb.lo == kb.hi
                    && (c == 0.0 || mul_down(c, kb.lo) == mul_up(c, kb.hi));
                record_guard_slot(
                    a,
                    next_c,
                    next_is_lower,
                    next_strict,
                    event_idx,
                    historical,
                    state,
                );
            }
        }
        DslExpr::Min(a, b) if is_lower => {
            record_guard_slot(a, c, true, is_strict, event_idx, historical, state);
            record_guard_slot(b, c, true, is_strict, event_idx, historical, state);
        }
        DslExpr::Max(a, b) if !is_lower => {
            record_guard_slot(a, c, false, is_strict, event_idx, historical, state);
            record_guard_slot(b, c, false, is_strict, event_idx, historical, state);
        }
        _ => {}
    }
}

fn update_guard_entry(
    slot: Option<&mut GuardInterval>,
    bound: f64,
    is_lower: bool,
    is_strict: bool,
) {
    let Some(entry) = slot else {
        return;
    };
    if !bound.is_finite() {
        return;
    }
    if is_lower {
        entry.lo = Some(match entry.lo {
            Some((prev, prev_s)) => {
                if bound > prev {
                    (bound, is_strict)
                } else if bound < prev {
                    (prev, prev_s)
                } else {
                    (prev, prev_s || is_strict)
                }
            }
            None => (bound, is_strict),
        });
    } else {
        entry.hi = Some(match entry.hi {
            Some((prev, prev_s)) => {
                if bound < prev {
                    (bound, is_strict)
                } else if bound > prev {
                    (prev, prev_s)
                } else {
                    (prev, prev_s || is_strict)
                }
            }
            None => (bound, is_strict),
        });
    }
}

fn lower_cond_to_ssa(
    cond: &DslCond,
    event_idx: usize,
    num_assets: usize,
    cfg: &ScriptLoweringConfig,
    builder: &mut SsaBuilder,
    state: &SsaLoweringState,
) -> Result<u16, ScriptDomainError> {
    match cond {
        DslCond::Compare { lhs, op, rhs } => {
            let l = lower_expr_to_ssa(lhs, event_idx, num_assets, cfg, builder, state)?;
            let r = lower_expr_to_ssa(rhs, event_idx, num_assets, cfg, builder, state)?;
            if cfg.half_width <= 0.0 && matches!(op, CmpOp::Gt | CmpOp::Lt) {
                let rev_diff = match op {
                    CmpOp::Gt => builder.emit_sub(r, l)?,
                    CmpOp::Lt => builder.emit_sub(l, r)?,
                    CmpOp::Ge | CmpOp::Le => unreachable!(),
                };
                let flipped = builder.emit_smooth_barrier(rev_diff, 0.0, 0.0)?;
                let one = builder.emit_const(1.0)?;
                return Ok(builder.emit_sub(one, flipped)?);
            }
            let diff = match op {
                CmpOp::Gt | CmpOp::Ge => builder.emit_sub(l, r)?,
                CmpOp::Lt | CmpOp::Le => builder.emit_sub(r, l)?,
            };
            Ok(builder.emit_smooth_barrier(diff, 0.0, cfg.half_width)?)
        }
        DslCond::Not(inner) => {
            let w = lower_cond_to_ssa(inner, event_idx, num_assets, cfg, builder, state)?;
            let one = builder.emit_const(1.0)?;
            Ok(builder.emit_sub(one, w)?)
        }
        DslCond::And(a, b) => {
            let w1 = lower_cond_to_ssa(a, event_idx, num_assets, cfg, builder, state)?;
            let w2 = lower_cond_to_ssa(b, event_idx, num_assets, cfg, builder, state)?;
            Ok(builder.emit_mul(w1, w2)?)
        }
        DslCond::Or(a, b) => {
            let w1 = lower_cond_to_ssa(a, event_idx, num_assets, cfg, builder, state)?;
            let w2 = lower_cond_to_ssa(b, event_idx, num_assets, cfg, builder, state)?;
            let sum = builder.emit_add(w1, w2)?;
            let prod = builder.emit_mul(w1, w2)?;
            Ok(builder.emit_sub(sum, prod)?)
        }
    }
}

fn lower_expr_to_ssa(
    expr: &DslExpr,
    event_idx: usize,
    num_assets: usize,
    cfg: &ScriptLoweringConfig,
    builder: &mut SsaBuilder,
    state: &SsaLoweringState,
) -> Result<u16, ScriptDomainError> {
    match expr {
        DslExpr::Const(v) => Ok(builder.emit_const(*v)?),
        DslExpr::Var(idx) => Ok(state.vars[*idx]),
        DslExpr::Spot(asset) => Ok(builder.emit_asset(event_idx * num_assets + *asset)?),
        DslExpr::Fixing { asset, fixing } => {
            if let Some(v) = cfg.historical.get(*asset, *fixing) {
                Ok(builder.emit_const(v)?)
            } else {
                Ok(builder.emit_asset(*fixing * num_assets + *asset)?)
            }
        }
        DslExpr::Hist { asset, time, value } => {
            if *time <= 0.0 {
                Ok(builder.emit_const(*value)?)
            } else {
                Ok(builder.emit_asset(event_idx * num_assets + *asset)?)
            }
        }
        DslExpr::Neg(x) => {
            let rx = lower_expr_to_ssa(x, event_idx, num_assets, cfg, builder, state)?;
            let zero = builder.emit_const(0.0)?;
            Ok(builder.emit_sub(zero, rx)?)
        }
        DslExpr::Add(a, b) => {
            let ra = lower_expr_to_ssa(a, event_idx, num_assets, cfg, builder, state)?;
            let rb = lower_expr_to_ssa(b, event_idx, num_assets, cfg, builder, state)?;
            Ok(builder.emit_add(ra, rb)?)
        }
        DslExpr::Sub(a, b) => {
            let ra = lower_expr_to_ssa(a, event_idx, num_assets, cfg, builder, state)?;
            let rb = lower_expr_to_ssa(b, event_idx, num_assets, cfg, builder, state)?;
            Ok(builder.emit_sub(ra, rb)?)
        }
        DslExpr::Mul(a, b) => {
            let ra = lower_expr_to_ssa(a, event_idx, num_assets, cfg, builder, state)?;
            let rb = lower_expr_to_ssa(b, event_idx, num_assets, cfg, builder, state)?;
            Ok(builder.emit_mul(ra, rb)?)
        }
        DslExpr::Div(a, b) => {
            let ra = lower_expr_to_ssa(a, event_idx, num_assets, cfg, builder, state)?;
            let mut rb = lower_expr_to_ssa(b, event_idx, num_assets, cfg, builder, state)?;
            let mut clamped_nonzero = false;
            if state.branch_depth > 0
                && let Some(guard) =
                    infer_guarded_divisor_bounds(b, event_idx, &cfg.historical, state)
            {
                if let Some((pos_lo, strict_lo)) = guard.lo
                    && (pos_lo > 0.0 || (pos_lo == 0.0 && strict_lo))
                {
                    if pos_lo >= 1e-100 {
                        let lo_reg = builder.emit_const(pos_lo)?;
                        rb = builder.emit_max(rb, lo_reg)?;
                    } else {
                        let thr = builder.emit_const(pos_lo)?;
                        let mask_out = if strict_lo {
                            let diff = builder.emit_sub(thr, rb)?;
                            builder.emit_smooth_barrier(diff, 0.0, 0.0)?
                        } else {
                            let diff = builder.emit_sub(rb, thr)?;
                            let mask_in = builder.emit_smooth_barrier(diff, 0.0, 0.0)?;
                            let one = builder.emit_const(1.0)?;
                            builder.emit_sub(one, mask_in)?
                        };
                        let one = builder.emit_const(1.0)?;
                        rb = builder.emit_mux(mask_out, one, rb)?;
                    }
                    clamped_nonzero = true;
                } else if let Some((neg_hi, strict_hi)) = guard.hi
                    && (neg_hi < 0.0 || (neg_hi == 0.0 && strict_hi))
                {
                    if neg_hi <= -1e-100 {
                        let hi_reg = builder.emit_const(neg_hi)?;
                        rb = builder.emit_min(rb, hi_reg)?;
                    } else {
                        let thr = builder.emit_const(neg_hi)?;
                        let mask_out = if strict_hi {
                            let diff = builder.emit_sub(rb, thr)?;
                            builder.emit_smooth_barrier(diff, 0.0, 0.0)?
                        } else {
                            let diff = builder.emit_sub(thr, rb)?;
                            let mask_in = builder.emit_smooth_barrier(diff, 0.0, 0.0)?;
                            let one = builder.emit_const(1.0)?;
                            builder.emit_sub(one, mask_in)?
                        };
                        let neg_one = builder.emit_const(-1.0)?;
                        rb = builder.emit_mux(mask_out, neg_one, rb)?;
                    }
                    clamped_nonzero = true;
                }
            }
            if !clamped_nonzero && let Some(bw) = state.branch_weight {
                let zero = builder.emit_const(0.0)?;
                let neg_bw = builder.emit_sub(zero, bw)?;
                let inactive = builder.emit_smooth_barrier(neg_bw, 0.0, 0.0)?;
                let one = builder.emit_const(1.0)?;
                rb = builder.emit_mux(inactive, one, rb)?;
            }
            Ok(builder.emit_div(ra, rb)?)
        }
        DslExpr::Min(a, b) => {
            let ra = lower_expr_to_ssa(a, event_idx, num_assets, cfg, builder, state)?;
            let rb = lower_expr_to_ssa(b, event_idx, num_assets, cfg, builder, state)?;
            Ok(builder.emit_min(ra, rb)?)
        }
        DslExpr::Max(a, b) => {
            let ra = lower_expr_to_ssa(a, event_idx, num_assets, cfg, builder, state)?;
            let rb = lower_expr_to_ssa(b, event_idx, num_assets, cfg, builder, state)?;
            Ok(builder.emit_max(ra, rb)?)
        }
        DslExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            let rx = lower_expr_to_ssa(x, event_idx, num_assets, cfg, builder, state)?;
            let rt = lower_expr_to_ssa(threshold, event_idx, num_assets, cfg, builder, state)?;
            Ok(builder.emit_smooth_step(rx, rt, *half_width)?)
        }
        DslExpr::Barrier {
            x,
            threshold,
            half_width,
        } => {
            let rx = lower_expr_to_ssa(x, event_idx, num_assets, cfg, builder, state)?;
            Ok(builder.emit_smooth_barrier(rx, *threshold, *half_width)?)
        }
    }
}

fn scale_partial_bounds_by_const(bounds: GuardInterval, k: IntervalBounds) -> GuardInterval {
    let GuardInterval { lo, hi } = bounds;
    if k.lo == 0.0 && k.hi == 0.0 {
        return GuardInterval {
            lo: Some((0.0, false)),
            hi: Some((0.0, false)),
        };
    }
    let exact_k = k.lo == k.hi;
    if k.lo > 0.0 {
        let lo = lo.and_then(|(l, s)| {
            let down = mul_down(l, if l >= 0.0 { k.lo } else { k.hi });
            let up = mul_up(l, if l >= 0.0 { k.hi } else { k.lo });
            down.is_finite()
                .then_some((down, s && exact_k && (l == 0.0 || down == up)))
        });
        let hi = hi.and_then(|(h, s)| {
            let up = mul_up(h, if h >= 0.0 { k.hi } else { k.lo });
            let down = mul_down(h, if h >= 0.0 { k.lo } else { k.hi });
            up.is_finite()
                .then_some((up, s && exact_k && (h == 0.0 || down == up)))
        });
        GuardInterval { lo, hi }
    } else if k.hi < 0.0 {
        let next_lo = hi.and_then(|(h, s)| {
            let down = mul_down(h, if h >= 0.0 { k.lo } else { k.hi });
            let up = mul_up(h, if h >= 0.0 { k.hi } else { k.lo });
            down.is_finite()
                .then_some((down, s && exact_k && (h == 0.0 || down == up)))
        });
        let next_hi = lo.and_then(|(l, s)| {
            let up = mul_up(l, if l >= 0.0 { k.hi } else { k.lo });
            let down = mul_down(l, if l >= 0.0 { k.lo } else { k.hi });
            up.is_finite()
                .then_some((up, s && exact_k && (l == 0.0 || down == up)))
        });
        GuardInterval {
            lo: next_lo,
            hi: next_hi,
        }
    } else {
        GuardInterval::default()
    }
}

fn div_partial_bounds_by_const(bounds: GuardInterval, k: IntervalBounds) -> GuardInterval {
    let GuardInterval { lo, hi } = bounds;
    let exact_k = k.lo == k.hi;
    if k.lo > 0.0 {
        let lo = lo.and_then(|(l, s)| {
            let down = div_down(l, if l >= 0.0 { k.hi } else { k.lo });
            let up = div_up(l, if l >= 0.0 { k.lo } else { k.hi });
            down.is_finite()
                .then_some((down, s && exact_k && (l == 0.0 || down == up)))
        });
        let hi = hi.and_then(|(h, s)| {
            let up = div_up(h, if h >= 0.0 { k.lo } else { k.hi });
            let down = div_down(h, if h >= 0.0 { k.hi } else { k.lo });
            up.is_finite()
                .then_some((up, s && exact_k && (h == 0.0 || down == up)))
        });
        GuardInterval { lo, hi }
    } else if k.hi < 0.0 {
        let next_lo = hi.and_then(|(h, s)| {
            let down = div_down(h, if h >= 0.0 { k.hi } else { k.lo });
            let up = div_up(h, if h >= 0.0 { k.lo } else { k.hi });
            down.is_finite()
                .then_some((down, s && exact_k && (h == 0.0 || down == up)))
        });
        let next_hi = lo.and_then(|(l, s)| {
            let up = div_up(l, if l >= 0.0 { k.lo } else { k.hi });
            let down = div_down(l, if l >= 0.0 { k.hi } else { k.lo });
            up.is_finite()
                .then_some((up, s && exact_k && (l == 0.0 || down == up)))
        });
        GuardInterval {
            lo: next_lo,
            hi: next_hi,
        }
    } else {
        GuardInterval::default()
    }
}

fn infer_guarded_divisor_bounds(
    expr: &DslExpr,
    event_idx: usize,
    historical: &HistoricalFixings,
    state: &SsaLoweringState,
) -> Option<GuardInterval> {
    if let Some(kb) = eval_const_bounds(expr, historical) {
        return Some(GuardInterval {
            lo: Some((kb.lo, false)),
            hi: Some((kb.hi, false)),
        });
    }
    match expr {
        DslExpr::Spot(a) => state
            .fixing_guards
            .get(event_idx * state.num_assets + *a)
            .copied(),
        DslExpr::Var(v) => state.var_guards.get(*v).copied(),
        DslExpr::Fixing { asset, fixing } if historical.get(*asset, *fixing).is_none() => state
            .fixing_guards
            .get(*fixing * state.num_assets + *asset)
            .copied(),
        DslExpr::Hist { asset, time, .. } if *time > 0.0 => state
            .fixing_guards
            .get(event_idx * state.num_assets + *asset)
            .copied(),
        DslExpr::Neg(x) => {
            let g = infer_guarded_divisor_bounds(x, event_idx, historical, state)?;
            Some(GuardInterval {
                lo: g.hi.map(|(h, s)| (-h, s)),
                hi: g.lo.map(|(l, s)| (-l, s)),
            })
        }
        DslExpr::Add(lhs, rhs) => {
            let ga = infer_guarded_divisor_bounds(lhs, event_idx, historical, state)?;
            let gb = infer_guarded_divisor_bounds(rhs, event_idx, historical, state)?;
            Some(GuardInterval {
                lo: ga.lo.zip(gb.lo).and_then(|((a, sa), (b, sb))| {
                    let down = add_down(a, b);
                    down.is_finite()
                        .then_some((down, (sa || sb) && down == add_up(a, b)))
                }),
                hi: ga.hi.zip(gb.hi).and_then(|((a, sa), (b, sb))| {
                    let up = add_up(a, b);
                    up.is_finite()
                        .then_some((up, (sa || sb) && up == add_down(a, b)))
                }),
            })
        }
        DslExpr::Sub(lhs, rhs) => {
            let ga = infer_guarded_divisor_bounds(lhs, event_idx, historical, state)?;
            let gb = infer_guarded_divisor_bounds(rhs, event_idx, historical, state)?;
            Some(GuardInterval {
                lo: ga.lo.zip(gb.hi).and_then(|((a, sa), (b, sb))| {
                    let down = add_down(a, -b);
                    down.is_finite()
                        .then_some((down, (sa || sb) && down == add_up(a, -b)))
                }),
                hi: ga.hi.zip(gb.lo).and_then(|((a, sa), (b, sb))| {
                    let up = add_up(a, -b);
                    up.is_finite()
                        .then_some((up, (sa || sb) && up == add_down(a, -b)))
                }),
            })
        }
        DslExpr::Mul(lhs, rhs) => {
            if let Some(kb) = eval_const_bounds(rhs, historical) {
                let b = infer_guarded_divisor_bounds(lhs, event_idx, historical, state)?;
                Some(scale_partial_bounds_by_const(b, kb))
            } else if let Some(ka) = eval_const_bounds(lhs, historical) {
                let b = infer_guarded_divisor_bounds(rhs, event_idx, historical, state)?;
                Some(scale_partial_bounds_by_const(b, ka))
            } else {
                None
            }
        }
        DslExpr::Div(lhs, rhs) => {
            if let Some(kb) = eval_const_bounds(rhs, historical) {
                let b = infer_guarded_divisor_bounds(lhs, event_idx, historical, state)?;
                Some(div_partial_bounds_by_const(b, kb))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn validate_program_structure(
    prog: &ScriptDslProgram,
    historical: &HistoricalFixings,
    single_currency_only: bool,
) -> Result<(), ScriptDomainError> {
    if prog.events.is_empty() {
        return Err(ScriptDomainError::InvalidEvaluationInput(
            "script program must contain at least one event".into(),
        ));
    }
    let num_vars = prog.vars.len();
    for v in &prog.vars {
        if !v.initial_value.is_finite() {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "variable `{}` has non-finite initial value",
                v.name
            )));
        }
    }
    let mut prev_time: Option<f64> = None;
    for (event_idx, ev) in prog.events.iter().enumerate() {
        if !ev.time.is_finite() || ev.time < 0.0 {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "event {event_idx} has invalid time {}",
                ev.time
            )));
        }
        if let Some(prev) = prev_time
            && ev.time <= prev
        {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "event {event_idx} time {} is not strictly increasing after {prev}",
                ev.time
            )));
        }
        prev_time = Some(ev.time);
        for st in &ev.statements {
            validate_stmt_structure(st, event_idx, num_vars, historical, single_currency_only)?;
        }
    }
    Ok(())
}

fn validate_stmt_structure(
    st: &DslStmt,
    event_idx: usize,
    num_vars: usize,
    historical: &HistoricalFixings,
    single_currency_only: bool,
) -> Result<(), ScriptDomainError> {
    match st {
        DslStmt::Assign { var, expr } => {
            if *var >= num_vars {
                return Err(ScriptDomainError::InvalidVariableIndex {
                    index: *var,
                    num_vars,
                });
            }
            validate_expr_structure(expr, event_idx, num_vars, historical)
        }
        DslStmt::Pay {
            amount,
            currency_index,
            discount_time,
        } => {
            if single_currency_only && *currency_index != 0 {
                return Err(ScriptDomainError::MultiCurrencyUnsupportedInSsa {
                    currency_index: *currency_index,
                });
            }
            if !discount_time.is_finite() || *discount_time < 0.0 {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "pay discount_time must be finite and non-negative".into(),
                ));
            }
            validate_expr_structure(amount, event_idx, num_vars, historical)
        }
        DslStmt::Autocall {
            spot_expr,
            barrier,
            half_width,
            redemption,
            discount_time,
        } => {
            if !barrier.is_finite()
                || !half_width.is_finite()
                || *half_width < 0.0
                || !discount_time.is_finite()
                || *discount_time < 0.0
            {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "autocall parameters must be finite with non-negative half_width and discount_time"
                        .into(),
                ));
            }
            validate_expr_structure(spot_expr, event_idx, num_vars, historical)?;
            validate_expr_structure(redemption, event_idx, num_vars, historical)
        }
        DslStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            validate_cond_structure(cond, event_idx, num_vars, historical)?;
            for s in then_body.iter().chain(else_body.iter()) {
                validate_stmt_structure(s, event_idx, num_vars, historical, single_currency_only)?;
            }
            Ok(())
        }
    }
}

fn validate_cond_structure(
    cond: &DslCond,
    event_idx: usize,
    num_vars: usize,
    historical: &HistoricalFixings,
) -> Result<(), ScriptDomainError> {
    match cond {
        DslCond::Compare { lhs, rhs, .. } => {
            validate_expr_structure(lhs, event_idx, num_vars, historical)?;
            validate_expr_structure(rhs, event_idx, num_vars, historical)
        }
        DslCond::And(a, b) | DslCond::Or(a, b) => {
            validate_cond_structure(a, event_idx, num_vars, historical)?;
            validate_cond_structure(b, event_idx, num_vars, historical)
        }
        DslCond::Not(c) => validate_cond_structure(c, event_idx, num_vars, historical),
    }
}

fn validate_expr_structure(
    expr: &DslExpr,
    event_idx: usize,
    num_vars: usize,
    historical: &HistoricalFixings,
) -> Result<(), ScriptDomainError> {
    match expr {
        DslExpr::Const(v) => {
            if !v.is_finite() {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "non-finite constant in expression".into(),
                ));
            }
            Ok(())
        }
        DslExpr::Var(idx) => {
            if *idx >= num_vars {
                return Err(ScriptDomainError::InvalidVariableIndex {
                    index: *idx,
                    num_vars,
                });
            }
            Ok(())
        }
        DslExpr::Spot(_) => Ok(()),
        DslExpr::Fixing { asset, fixing } => {
            if historical.get(*asset, *fixing).is_none() && *fixing > event_idx {
                return Err(ScriptDomainError::InvalidFixingReference {
                    asset: *asset,
                    fixing: *fixing,
                    reason: format!(
                        "fixing index {fixing} exceeds event index {event_idx} and is not in historical fixings"
                    ),
                });
            }
            Ok(())
        }
        DslExpr::Hist { time, value, .. } => {
            if !time.is_finite() || !value.is_finite() {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "non-finite historical fixing parameter".into(),
                ));
            }
            Ok(())
        }
        DslExpr::Neg(x) => validate_expr_structure(x, event_idx, num_vars, historical),
        DslExpr::Add(a, b)
        | DslExpr::Sub(a, b)
        | DslExpr::Mul(a, b)
        | DslExpr::Div(a, b)
        | DslExpr::Min(a, b)
        | DslExpr::Max(a, b) => {
            validate_expr_structure(a, event_idx, num_vars, historical)?;
            validate_expr_structure(b, event_idx, num_vars, historical)
        }
        DslExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            if !half_width.is_finite() || *half_width < 0.0 {
                return Err(ScriptDomainError::InvalidHalfWidth(*half_width));
            }
            validate_expr_structure(x, event_idx, num_vars, historical)?;
            validate_expr_structure(threshold, event_idx, num_vars, historical)
        }
        DslExpr::Barrier {
            x,
            threshold,
            half_width,
        } => {
            if !threshold.is_finite() {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "non-finite barrier threshold".into(),
                ));
            }
            if !half_width.is_finite() || *half_width < 0.0 {
                return Err(ScriptDomainError::InvalidHalfWidth(*half_width));
            }
            validate_expr_structure(x, event_idx, num_vars, historical)
        }
    }
}

/// Validated fuzzy-compiled multi-asset, multi-currency DSL program ready for
/// generic `<T: Real>` evaluation via [`evaluate_compiled_dsl_path`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledDslProgram {
    pub program: ScriptDslProgram,
    pub num_assets: usize,
    pub num_currencies: usize,
    pub half_width: f64,
    pub historical: HistoricalFixings,
}

/// Compile and validate a [`ScriptDslProgram`] for generic `<T: Real>` multi-currency
/// fuzzy evaluation.
pub fn compile_dsl_fuzzy(
    prog: &ScriptDslProgram,
    half_width: f64,
    historical: HistoricalFixings,
) -> Result<CompiledDslProgram, ScriptDomainError> {
    if !half_width.is_finite() || half_width < 0.0 {
        return Err(ScriptDomainError::InvalidHalfWidth(half_width));
    }
    validate_program_structure(prog, &historical, false)?;
    Ok(CompiledDslProgram {
        program: prog.clone(),
        num_assets: prog.num_assets(),
        num_currencies: prog.num_currencies(),
        half_width,
        historical,
    })
}

/// Discounted multi-currency payoff outputs from [`evaluate_compiled_dsl_path`]
/// and [`evaluate_dsl_generic`].
#[derive(Clone, Debug, PartialEq)]
pub struct DslPathEvalResult<T> {
    pub per_currency_pv: Vec<T>,
    pub domestic_total: T,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FuzzyTruth {
    Zero,
    One,
    Fuzzy,
}

#[derive(Clone)]
struct GenericEvalState<T> {
    vars: Vec<T>,
    alive: T,
}

/// Evaluate a fuzzy-compiled multi-currency DSL script over any AD scalar `<T: Real>`
/// (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar<f64>`).
///
/// - `path_spots`: event-major slice `path_spots[event_idx * num_assets + asset_idx]`.
/// - `discount_rates`: per-currency continuous discount rates (or `&[]` for zero rates).
/// - `fx_spots`: domestic value per unit of currency `c` (`fx_spots[0]` is domestic scale,
///   typically `1.0`; `&[]` is accepted when `num_currencies == 1`).
pub fn evaluate_compiled_dsl_path<T: Real>(
    compiled: &CompiledDslProgram,
    path_spots: &[T],
    discount_rates: &[T],
    fx_spots: &[T],
) -> Result<DslPathEvalResult<T>, ScriptDomainError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let num_events = compiled.program.events.len();
        let num_assets = compiled.num_assets;
        let num_ccy = compiled.num_currencies;
        let required_spots = num_events * num_assets;

        if path_spots.len() < required_spots {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "path_spots has {} elements, requires {}",
                path_spots.len(),
                required_spots
            )));
        }
        if path_spots[..required_spots]
            .iter()
            .any(|x| !x.all_lanes_finite())
        {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "non-finite path_spots input".into(),
            ));
        }

        if !discount_rates.is_empty() {
            if discount_rates.len() < num_ccy {
                return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                    "discount_rates has {} entries, requires at least {}",
                    discount_rates.len(),
                    num_ccy
                )));
            }
            if discount_rates[..num_ccy]
                .iter()
                .any(|r| !r.all_lanes_finite())
            {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "non-finite discount_rates input".into(),
                ));
            }
        }

        if fx_spots.is_empty() {
            if num_ccy > 1 {
                return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                    "fx_spots cannot be empty for multi-currency script with {num_ccy} currencies"
                )));
            }
        } else {
            if fx_spots.len() < num_ccy {
                return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                    "fx_spots has {} entries, requires at least {}",
                    fx_spots.len(),
                    num_ccy
                )));
            }
            if fx_spots[..num_ccy]
                .iter()
                .any(|fx| !fx.all_lanes_finite() || fx.val() <= 0.0)
            {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "fx_spots must be finite and strictly positive".into(),
                ));
            }
        }

        let mut state = GenericEvalState {
            vars: compiled
                .program
                .vars
                .iter()
                .map(|v| T::from_f64(v.initial_value))
                .collect(),
            alive: T::one(),
        };
        let mut per_currency_pv = vec![T::zero(); num_ccy];

        for (event_idx, ev) in compiled.program.events.iter().enumerate() {
            let block_pv = eval_generic_block(
                &ev.statements,
                event_idx,
                compiled,
                path_spots,
                discount_rates,
                &mut state,
            )?;
            for (dst, add) in per_currency_pv.iter_mut().zip(block_pv) {
                *dst += add;
                if !dst.all_lanes_finite() {
                    return Err(ScriptDomainError::InvalidEvaluationInput(
                        "non-finite currency PV during script evaluation".into(),
                    ));
                }
            }
        }

        let mut domestic_total = T::zero();
        for (c, &pv_c) in per_currency_pv.iter().enumerate() {
            let fx = if fx_spots.is_empty() {
                T::one()
            } else {
                fx_spots[c]
            };
            domestic_total += pv_c * fx;
        }
        if !domestic_total.all_lanes_finite() {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "non-finite domestic_total payoff".into(),
            ));
        }

        Ok(DslPathEvalResult {
            per_currency_pv,
            domestic_total,
        })
    })
}

/// Convenience generic `<T: Real>` evaluator that compiles and evaluates a
/// [`ScriptDslProgram`] in one step with full active-tape rollback protection.
pub fn evaluate_dsl_generic<T: Real>(
    prog: &ScriptDslProgram,
    half_width: f64,
    historical: Option<&HistoricalFixings>,
    path_spots: &[T],
    discount_rates: &[T],
    fx_spots: &[T],
) -> Result<DslPathEvalResult<T>, ScriptDomainError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let compiled =
            compile_dsl_fuzzy(prog, half_width, historical.cloned().unwrap_or_default())?;
        evaluate_compiled_dsl_path(&compiled, path_spots, discount_rates, fx_spots)
    })
}

fn eval_generic_block<T: Real>(
    stmts: &[DslStmt],
    event_idx: usize,
    compiled: &CompiledDslProgram,
    path_spots: &[T],
    discount_rates: &[T],
    state: &mut GenericEvalState<T>,
) -> Result<Vec<T>, ScriptDomainError> {
    let num_ccy = compiled.num_currencies;
    let mut block_pv = vec![T::zero(); num_ccy];

    for stmt in stmts {
        match stmt {
            DslStmt::Assign { var, expr } => {
                let val = eval_generic_expr(expr, event_idx, compiled, path_spots, &state.vars)?;
                state.vars[*var] = val;
            }
            DslStmt::Pay {
                amount,
                currency_index,
                discount_time,
            } => {
                let amt = eval_generic_expr(amount, event_idx, compiled, path_spots, &state.vars)?;
                let df = discount_factor_for_ccy(discount_rates, *currency_index, *discount_time);
                let contrib = state.alive * amt * df;
                if !contrib.all_lanes_finite() {
                    return Err(ScriptDomainError::InvalidEvaluationInput(
                        "non-finite cashflow contribution".into(),
                    ));
                }
                block_pv[*currency_index] += contrib;
            }
            DslStmt::Autocall {
                spot_expr,
                barrier,
                half_width,
                redemption,
                discount_time,
            } => {
                let x = eval_generic_expr(spot_expr, event_idx, compiled, path_spots, &state.vars)?;
                let w_ac = smooth_step_c2_real(x, T::from_f64(*barrier), *half_width, false);
                let red =
                    eval_generic_expr(redemption, event_idx, compiled, path_spots, &state.vars)?;
                let df = discount_factor_for_ccy(discount_rates, 0, *discount_time);
                let contrib = state.alive * w_ac * red * df;
                if !contrib.all_lanes_finite() {
                    return Err(ScriptDomainError::InvalidEvaluationInput(
                        "non-finite autocall contribution".into(),
                    ));
                }
                block_pv[0] += contrib;
                state.alive *= T::one() - w_ac;
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let (w, truth) =
                    eval_generic_cond(cond, event_idx, compiled, path_spots, &state.vars)?;
                match truth {
                    FuzzyTruth::One => {
                        let pv_then = eval_generic_block(
                            then_body,
                            event_idx,
                            compiled,
                            path_spots,
                            discount_rates,
                            state,
                        )?;
                        for (dst, add) in block_pv.iter_mut().zip(pv_then) {
                            *dst += add;
                        }
                    }
                    FuzzyTruth::Zero => {
                        let pv_else = eval_generic_block(
                            else_body,
                            event_idx,
                            compiled,
                            path_spots,
                            discount_rates,
                            state,
                        )?;
                        for (dst, add) in block_pv.iter_mut().zip(pv_else) {
                            *dst += add;
                        }
                    }
                    FuzzyTruth::Fuzzy => {
                        let mut then_state = state.clone();
                        let pv_then = eval_generic_block(
                            then_body,
                            event_idx,
                            compiled,
                            path_spots,
                            discount_rates,
                            &mut then_state,
                        )?;

                        let mut else_state = state.clone();
                        let pv_else = eval_generic_block(
                            else_body,
                            event_idx,
                            compiled,
                            path_spots,
                            discount_rates,
                            &mut else_state,
                        )?;

                        let one_minus_w = T::one() - w;
                        for i in 0..state.vars.len() {
                            if block_modifies_var(then_body, i) || block_modifies_var(else_body, i)
                            {
                                state.vars[i] =
                                    w * then_state.vars[i] + one_minus_w * else_state.vars[i];
                            }
                        }
                        if block_has_autocall(then_body) || block_has_autocall(else_body) {
                            state.alive = w * then_state.alive + one_minus_w * else_state.alive;
                        }
                        for c in 0..num_ccy {
                            block_pv[c] += w * pv_then[c] + one_minus_w * pv_else[c];
                        }
                    }
                }
            }
        }
    }
    Ok(block_pv)
}

#[inline]
fn block_modifies_var(stmts: &[DslStmt], target_var: usize) -> bool {
    stmts.iter().any(|st| match st {
        DslStmt::Assign { var, .. } => *var == target_var,
        DslStmt::If {
            then_body,
            else_body,
            ..
        } => block_modifies_var(then_body, target_var) || block_modifies_var(else_body, target_var),
        DslStmt::Pay { .. } | DslStmt::Autocall { .. } => false,
    })
}

#[inline]
fn block_has_autocall(stmts: &[DslStmt]) -> bool {
    stmts.iter().any(|st| match st {
        DslStmt::Autocall { .. } => true,
        DslStmt::If {
            then_body,
            else_body,
            ..
        } => block_has_autocall(then_body) || block_has_autocall(else_body),
        DslStmt::Assign { .. } | DslStmt::Pay { .. } => false,
    })
}

#[inline]
fn discount_factor_for_ccy<T: Real>(
    discount_rates: &[T],
    currency_index: usize,
    discount_time: f64,
) -> T {
    if discount_rates.is_empty() || discount_time == 0.0 {
        T::one()
    } else {
        (-discount_rates[currency_index] * discount_time).exp()
    }
}

fn eval_generic_cond<T: Real>(
    cond: &DslCond,
    event_idx: usize,
    compiled: &CompiledDslProgram,
    path_spots: &[T],
    vars: &[T],
) -> Result<(T, FuzzyTruth), ScriptDomainError> {
    let hw = compiled.half_width;
    match cond {
        DslCond::Compare { lhs, op, rhs } => {
            let l = eval_generic_expr(lhs, event_idx, compiled, path_spots, vars)?;
            let r = eval_generic_expr(rhs, event_idx, compiled, path_spots, vars)?;
            let (diff, strict) = match op {
                CmpOp::Gt => (l - r, true),
                CmpOp::Ge => (l - r, false),
                CmpOp::Lt => (r - l, true),
                CmpOp::Le => (r - l, false),
            };
            if hw <= 0.0 {
                let ok = if strict {
                    diff.val() > 0.0
                } else {
                    diff.val() >= 0.0
                };
                return Ok(if ok {
                    (T::one(), FuzzyTruth::One)
                } else {
                    (T::zero(), FuzzyTruth::Zero)
                });
            }
            if diff.val() <= -hw {
                Ok((T::zero(), FuzzyTruth::Zero))
            } else if diff.val() >= hw {
                Ok((T::one(), FuzzyTruth::One))
            } else {
                let w = smooth_step_c2_real(diff, T::zero(), hw, strict);
                Ok((w, FuzzyTruth::Fuzzy))
            }
        }
        DslCond::Not(inner) => {
            let (w, truth) = eval_generic_cond(inner, event_idx, compiled, path_spots, vars)?;
            Ok(match truth {
                FuzzyTruth::Zero => (T::one(), FuzzyTruth::One),
                FuzzyTruth::One => (T::zero(), FuzzyTruth::Zero),
                FuzzyTruth::Fuzzy => (T::one() - w, FuzzyTruth::Fuzzy),
            })
        }
        DslCond::And(a, b) => {
            let (w1, t1) = eval_generic_cond(a, event_idx, compiled, path_spots, vars)?;
            let (w2, t2) = eval_generic_cond(b, event_idx, compiled, path_spots, vars)?;
            Ok(if t1 == FuzzyTruth::Zero || t2 == FuzzyTruth::Zero {
                (T::zero(), FuzzyTruth::Zero)
            } else if t1 == FuzzyTruth::One {
                (w2, t2)
            } else if t2 == FuzzyTruth::One {
                (w1, t1)
            } else {
                (w1 * w2, FuzzyTruth::Fuzzy)
            })
        }
        DslCond::Or(a, b) => {
            let (w1, t1) = eval_generic_cond(a, event_idx, compiled, path_spots, vars)?;
            let (w2, t2) = eval_generic_cond(b, event_idx, compiled, path_spots, vars)?;
            Ok(if t1 == FuzzyTruth::One || t2 == FuzzyTruth::One {
                (T::one(), FuzzyTruth::One)
            } else if t1 == FuzzyTruth::Zero {
                (w2, t2)
            } else if t2 == FuzzyTruth::Zero {
                (w1, t1)
            } else {
                (w1 + w2 - w1 * w2, FuzzyTruth::Fuzzy)
            })
        }
    }
}

fn eval_generic_expr<T: Real>(
    expr: &DslExpr,
    event_idx: usize,
    compiled: &CompiledDslProgram,
    path_spots: &[T],
    vars: &[T],
) -> Result<T, ScriptDomainError> {
    let val = match expr {
        DslExpr::Const(v) => T::from_f64(*v),
        DslExpr::Var(idx) => vars[*idx],
        DslExpr::Spot(asset) => path_spots[event_idx * compiled.num_assets + *asset],
        DslExpr::Fixing { asset, fixing } => {
            if let Some(v) = compiled.historical.get(*asset, *fixing) {
                T::from_f64(v)
            } else {
                path_spots[*fixing * compiled.num_assets + *asset]
            }
        }
        DslExpr::Hist { asset, time, value } => {
            if *time <= 0.0 {
                T::from_f64(*value)
            } else {
                path_spots[event_idx * compiled.num_assets + *asset]
            }
        }
        DslExpr::Neg(x) => -eval_generic_expr(x, event_idx, compiled, path_spots, vars)?,
        DslExpr::Add(a, b) => {
            eval_generic_expr(a, event_idx, compiled, path_spots, vars)?
                + eval_generic_expr(b, event_idx, compiled, path_spots, vars)?
        }
        DslExpr::Sub(a, b) => {
            eval_generic_expr(a, event_idx, compiled, path_spots, vars)?
                - eval_generic_expr(b, event_idx, compiled, path_spots, vars)?
        }
        DslExpr::Mul(a, b) => {
            eval_generic_expr(a, event_idx, compiled, path_spots, vars)?
                * eval_generic_expr(b, event_idx, compiled, path_spots, vars)?
        }
        DslExpr::Div(a, b) => {
            let num = eval_generic_expr(a, event_idx, compiled, path_spots, vars)?;
            let den = eval_generic_expr(b, event_idx, compiled, path_spots, vars)?;
            if den.val() == 0.0 {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "division by zero during path evaluation".into(),
                ));
            }
            num / den
        }
        DslExpr::Min(a, b) => eval_generic_expr(a, event_idx, compiled, path_spots, vars)?
            .min_val(eval_generic_expr(b, event_idx, compiled, path_spots, vars)?),
        DslExpr::Max(a, b) => eval_generic_expr(a, event_idx, compiled, path_spots, vars)?
            .max_val(eval_generic_expr(b, event_idx, compiled, path_spots, vars)?),
        DslExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            let vx = eval_generic_expr(x, event_idx, compiled, path_spots, vars)?;
            let vt = eval_generic_expr(threshold, event_idx, compiled, path_spots, vars)?;
            smooth_step_c2_real(vx, vt, *half_width, false)
        }
        DslExpr::Barrier {
            x,
            threshold,
            half_width,
        } => {
            let vx = eval_generic_expr(x, event_idx, compiled, path_spots, vars)?;
            smooth_step_c2_real(vx, T::from_f64(*threshold), *half_width, false)
        }
    };
    if !val.all_lanes_finite() {
        return Err(ScriptDomainError::InvalidEvaluationInput(
            "non-finite expression intermediate".into(),
        ));
    }
    Ok(val)
}
