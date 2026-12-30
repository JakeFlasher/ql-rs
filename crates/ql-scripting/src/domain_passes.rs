use crate::multi_ccy_ssa_aad::{
    CurrencyDiscountCurve, MultiCurrencyLoweringEnv, MultiCurrencySlotLayout,
    PathwiseFxDiscounting, collect_multi_currency_layout,
};
use crate::parser::{CmpOp, DslCond, DslEvent, DslExpr, DslStmt, ScriptDslProgram, normalize_zero};
use crate::ssa_soa_amc::{
    Adjoints, HistoricalFixings, ScriptingCompileError, SsaBuilder, SsaKey, SsaOpcode, SsaProgram,
    amc_lsmc_step_forward, exercise_pair, smooth_barrier, smooth_barrier_vjp,
};
use ql_ad::{F64x8, Real, ScaledJetCoeff, TapeScope};
use ql_mc::sample_moments::OrderedRiskSum;
use std::alloc::Layout;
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
    #[error("domain violation for `{op}` on interval [{lo}, {hi}]")]
    DomainViolation { op: &'static str, lo: f64, hi: f64 },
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

fn checked_slots<T>(slots: usize) -> Result<usize, ScriptDomainError> {
    if slots == 0 || Layout::array::<T>(slots).is_err() {
        return Err(ScriptDomainError::InvalidEvaluationInput(
            "invalid script slot count".into(),
        ));
    }
    Ok(slots)
}

// The currency indices in a script determine the size of its payoff buffer.
fn slot_buffer<T: Clone>(slots: usize, value: T) -> Result<Vec<T>, ScriptDomainError> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(slots).map_err(|_| {
        ScriptDomainError::InvalidEvaluationInput("script slot allocation failed".into())
    })?;
    buffer.resize(slots, value);
    Ok(buffer)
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

    /// Outward IEEE-754 enclosure of `ln(x)`, requiring `x > 0` across the interval.
    pub fn checked_ln(self) -> Result<Self, ScriptDomainError> {
        if self.lo <= 0.0 {
            return Err(ScriptDomainError::DomainViolation {
                op: "ln",
                lo: self.lo,
                hi: self.hi,
            });
        }
        let lo = if self.lo == 1.0 {
            0.0
        } else {
            self.lo.ln().next_down().next_down()
        };
        let hi = if self.hi == 1.0 {
            0.0
        } else {
            self.hi.ln().next_up().next_up()
        };
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }
        Ok(Self {
            lo: normalize_zero(lo),
            hi: normalize_zero(hi),
        })
    }

    /// Outward IEEE-754 enclosure of `exp(x)`.
    pub fn checked_exp(self) -> Result<Self, ScriptDomainError> {
        let lo = if self.lo == 0.0 {
            1.0
        } else {
            self.lo.exp().next_down().next_down().max(0.0)
        };
        let hi = if self.hi == 0.0 {
            1.0
        } else {
            let e = self.hi.exp();
            if !e.is_finite() {
                return Err(ScriptDomainError::NonFiniteInterval);
            }
            e.next_up().next_up()
        };
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }
        Ok(Self {
            lo: normalize_zero(lo),
            hi: normalize_zero(hi),
        })
    }

    /// Exact outward IEEE-754 enclosure of `sqrt(x)`, requiring `x >= 0` across the interval.
    pub fn checked_sqrt(self) -> Result<Self, ScriptDomainError> {
        if self.lo < 0.0 {
            return Err(ScriptDomainError::DomainViolation {
                op: "sqrt",
                lo: self.lo,
                hi: self.hi,
            });
        }
        // Scale tiny positive inputs (including subnormals and normal values near MIN_POSITIVE)
        // before computing the FMA residual `s^2 - x`, whose magnitude `~2^-53 * x` would
        // otherwise underflow to `±0.0` below `2^-969`.
        const TINY_THRESHOLD: f64 = f64::from_bits(0x0360_0000_0000_0000); // 2^-969
        const SCALE_X: f64 = f64::from_bits(0x47f0_0000_0000_0000); // 2^128
        const SCALE_S: f64 = f64::from_bits(0x43f0_0000_0000_0000); // 2^64
        let residual = |s: f64, x: f64| -> f64 {
            if x > 0.0 && x < TINY_THRESHOLD {
                let s_sc = s * SCALE_S;
                s_sc.mul_add(s_sc, -(x * SCALE_X))
            } else {
                s.mul_add(s, -x)
            }
        };
        let s_lo = self.lo.sqrt();
        let lo = if residual(s_lo, self.lo) > 0.0 {
            s_lo.next_down().max(0.0)
        } else {
            s_lo
        };
        let s_hi = self.hi.sqrt();
        let hi = if residual(s_hi, self.hi) < 0.0 {
            s_hi.next_up()
        } else {
            s_hi
        };
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ScriptDomainError::NonFiniteInterval);
        }
        Ok(Self {
            lo: normalize_zero(lo),
            hi: normalize_zero(hi),
        })
    }

    /// Exact interval enclosure of `|x|`.
    #[inline]
    pub fn checked_abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            self.checked_neg()
        } else {
            Self {
                lo: 0.0,
                hi: normalize_zero((-self.lo).max(self.hi)),
            }
        }
    }

    // Comparisons only need the sign and proximity to a finite transition
    // band. Saturate larger margins even if a directed difference overflows.
    fn comparison_margin(self, rhs: Self) -> Self {
        Self {
            lo: add_down(self.lo, -rhs.hi).clamp(-f64::MAX, f64::MAX),
            hi: add_up(self.hi, -rhs.lo).clamp(-f64::MAX, f64::MAX),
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
        let diff = self.comparison_margin(threshold);
        if half_width == 0.0 {
            let lo = if diff.lo >= 0.0 { 1.0 } else { 0.0 };
            let hi = if diff.hi >= 0.0 { 1.0 } else { 0.0 };
            return Self::new(lo, hi);
        }
        let u_lo = div_down(diff.lo, half_width);
        let u_hi = div_up(diff.hi, half_width);
        let lo = smooth_barrier(u_lo, 0.0, 1.0);
        let hi = smooth_barrier(u_hi, 0.0, 1.0);
        // Pad interior endpoints for rounding in the Hermite polynomial.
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
    let (report, _, _) = run_domain_and_fold_pass(prog, env, false)?;
    Ok(report)
}

/// Run `DomainProc` followed by `ConstCondProc` dead-branch folding, pruning
/// provably unreachable `then` or `else` subtrees and counting `eliminated_branches`.
/// Build paths using the folded program's asset count. A removed branch
/// may have been the only reference to the highest-numbered asset.
pub fn fold_constant_conditions(
    prog: &ScriptDslProgram,
    env: &ScriptDomainEnv,
) -> Result<FoldedScriptProgram, ScriptDomainError> {
    let (report, events, eliminated_branches) = run_domain_and_fold_pass(prog, env, true)?;
    Ok(FoldedScriptProgram {
        program: ScriptDslProgram {
            vars: prog.vars.clone(),
            events,
        },
        report,
        eliminated_branches,
    })
}

fn run_domain_and_fold_pass(
    prog: &ScriptDslProgram,
    env: &ScriptDomainEnv,
    emit_folded: bool,
) -> Result<(ScriptDomainReport, Vec<DslEvent>, usize), ScriptDomainError> {
    if !env.default_half_width.is_finite() || env.default_half_width < 0.0 {
        return Err(ScriptDomainError::InvalidHalfWidth(env.default_half_width));
    }
    // Validate the entire schedule and observation references before pruning.
    // Domain checks such as ln(x) > -infinity are still branch-local.
    validate_program_structure(prog, &env.historical, false)?;
    let requirements = prog.requirements_for(env.assets.len(), Some(&env.historical));
    if let Some(asset) = requirements.missing_domain {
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
    let num_ccy = requirements.currencies;
    let base_spots: Vec<IntervalBounds> = env.assets.iter().map(|a| a.bounds).collect();

    let mut state = AbstractState {
        vars: init_vars,
        spots: base_spots.clone(),
        fixing_history: Vec::with_capacity(prog.events.len()),
        alive: IntervalBounds { lo: 1.0, hi: 1.0 },
        payoffs: slot_buffer(num_ccy, IntervalBounds { lo: 0.0, hi: 0.0 })?,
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
            &prog.events,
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

    Ok((report, folded_events, eliminated_branches))
}

fn resolve_hist_event_index(
    schedule: &[DslEvent],
    event_idx: usize,
    asset: usize,
    time: f64,
) -> Result<usize, ScriptDomainError> {
    // Resolve against the full schedule before checking availability. A
    // tolerance on an earlier observation must never hide an exact match.
    let upper = schedule.partition_point(|ev| ev.time < time);
    let index = if upper == 0
        || (upper < schedule.len() && schedule[upper].time - time < time - schedule[upper - 1].time)
    {
        upper
    } else {
        upper - 1
    };
    let ev_time = schedule[event_idx].time;
    let tol = 1e-12 * (1.0 + time.abs().max(schedule[index].time.abs()));
    if index <= event_idx && (schedule[index].time - time).abs() <= tol {
        return Ok(index);
    }
    Err(ScriptDomainError::InvalidFixingReference {
        asset,
        fixing: event_idx,
        reason: format!(
            "hist({asset}, {time}, ...) does not match any observation event time <= {ev_time}"
        ),
    })
}

#[allow(clippy::too_many_arguments)]
fn analyze_and_fold_block(
    stmts: &[DslStmt],
    event_idx: usize,
    schedule: &[DslEvent],
    env: &ScriptDomainEnv,
    state: &mut AbstractState,
    conditions: &mut Vec<ConditionAnalysis>,
    eliminated_branches: &mut usize,
    emit_folded: bool,
) -> Result<Vec<DslStmt>, ScriptDomainError> {
    // The evaluator forms a separate subtotal for each event or branch
    // before adding it to the prefix. Interval addition has to follow suit.
    let zeros = vec![IntervalBounds::point(0.)?; state.payoffs.len()];
    let prefix = std::mem::replace(&mut state.payoffs, zeros);
    let mut out = Vec::with_capacity(if emit_folded { stmts.len() } else { 0 });
    for stmt in stmts {
        match stmt {
            DslStmt::Assign { var, expr } => {
                let val_bounds = eval_expr_bounds(expr, event_idx, schedule, env, state)?;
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
                let amt_bounds = eval_expr_bounds(amount, event_idx, schedule, env, state)?;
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
                let x_bounds = eval_expr_bounds(spot_expr, event_idx, schedule, env, state)?;
                let thr_bounds = IntervalBounds::point(*barrier)?;
                let w_bounds = x_bounds.smooth_step_bounds(thr_bounds, *half_width)?;
                let red_bounds = eval_expr_bounds(redemption, event_idx, schedule, env, state)?;
                let contrib = state.alive.checked_mul(w_bounds)?.checked_mul(red_bounds)?;
                state.payoffs[0] = state.payoffs[0].checked_add(contrib)?;
                let one = IntervalBounds { lo: 1.0, hi: 1.0 };
                let survive = one.checked_sub(w_bounds)?;
                state.alive = state.alive.checked_mul(survive)?;
                if emit_folded {
                    out.push(stmt.clone());
                }
            }
            DslStmt::Exercise {
                payoff,
                currency_index,
                basis,
                ..
            } => {
                let pay_bounds = eval_expr_bounds(payoff, event_idx, schedule, env, state)?;
                for b in basis {
                    let _ = eval_expr_bounds(b, event_idx, schedule, env, state)?;
                }
                let unit = IntervalBounds { lo: 0.0, hi: 1.0 };
                let contrib = state.alive.checked_mul(unit)?.checked_mul(pay_bounds)?;
                state.payoffs[*currency_index] =
                    state.payoffs[*currency_index].checked_add(contrib)?;
                state.alive = state.alive.checked_mul(unit)?;
                if emit_folded {
                    out.push(stmt.clone());
                }
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_info = eval_cond_bounds(cond, event_idx, schedule, env, state)?;
                let condition_index = conditions.len();
                conditions.push(ConditionAnalysis {
                    event_index: event_idx,
                    condition_index,
                    status: cond_info.status,
                });

                let mut visit = |body: &[DslStmt], take: bool| {
                    let mut branch = state.clone();
                    refine_state_for_cond(
                        cond,
                        take,
                        env.default_half_width,
                        event_idx,
                        schedule,
                        env,
                        &mut branch,
                    );
                    let folded = analyze_and_fold_block(
                        body,
                        event_idx,
                        schedule,
                        env,
                        &mut branch,
                        conditions,
                        eliminated_branches,
                        emit_folded,
                    )?;
                    Ok::<_, ScriptDomainError>((branch, folded))
                };
                let result = match cond_info.status {
                    ConditionStatus::AlwaysTrue | ConditionStatus::AlwaysFalse => {
                        let take = cond_info.status == ConditionStatus::AlwaysTrue;
                        let (result, body) = visit(if take { then_body } else { else_body }, take)?;
                        *eliminated_branches += 1;
                        if emit_folded {
                            // Keep a multi-payment subtotal separate from both
                            // earlier and later statements in its enclosing block.
                            if body
                                .iter()
                                .filter(|s| !matches!(s, DslStmt::Assign { .. }))
                                .nth(1)
                                .is_some()
                            {
                                let (then_body, else_body) = if take {
                                    (body, Vec::new())
                                } else {
                                    (Vec::new(), body)
                                };
                                out.push(DslStmt::If {
                                    cond: cond.clone(),
                                    then_body,
                                    else_body,
                                });
                            } else {
                                out.extend(body);
                            }
                        }
                        result
                    }
                    ConditionStatus::FuzzyBoundary { .. } => {
                        let (mut yes, then_body) = visit(then_body, true)?;
                        let (no, else_body) = visit(else_body, false)?;
                        yes.join_with(&no);
                        if emit_folded {
                            out.push(DslStmt::If {
                                cond: cond_info.simplified.unwrap_or_else(|| cond.clone()),
                                then_body,
                                else_body,
                            });
                        }
                        yes
                    }
                };
                // Refined observations belong only to the visited branch.
                state.vars = result.vars;
                state.alive = result.alive;
                state.payoffs = result.payoffs;
            }
        }
    }
    for (cash, before) in state.payoffs.iter_mut().zip(prefix) {
        *cash = before.checked_add(*cash)?;
    }
    Ok(out)
}

fn eval_expr_bounds(
    expr: &DslExpr,
    event_idx: usize,
    schedule: &[DslEvent],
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
                let hist_idx = resolve_hist_event_index(schedule, event_idx, *asset, *time)?;
                if hist_idx == event_idx {
                    state
                        .spots
                        .get(*asset)
                        .copied()
                        .ok_or(ScriptDomainError::MissingAssetDomain {
                            asset: *asset,
                            available: state.spots.len(),
                        })
                } else {
                    state
                        .fixing_history
                        .get(hist_idx)
                        .and_then(|row| row.get(*asset))
                        .copied()
                        .ok_or(ScriptDomainError::MissingAssetDomain {
                            asset: *asset,
                            available: state.spots.len(),
                        })
                }
            }
        }
        DslExpr::Neg(x) => Ok(eval_expr_bounds(x, event_idx, schedule, env, state)?.checked_neg()),
        DslExpr::Ln(x) => eval_expr_bounds(x, event_idx, schedule, env, state)?.checked_ln(),
        DslExpr::Exp(x) => eval_expr_bounds(x, event_idx, schedule, env, state)?.checked_exp(),
        DslExpr::Sqrt(x) => eval_expr_bounds(x, event_idx, schedule, env, state)?.checked_sqrt(),
        DslExpr::Abs(x) => Ok(eval_expr_bounds(x, event_idx, schedule, env, state)?.checked_abs()),
        DslExpr::Add(a, b) => {
            let la = eval_expr_bounds(a, event_idx, schedule, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, schedule, env, state)?;
            la.checked_add(lb)
        }
        DslExpr::Sub(a, b) => {
            let la = eval_expr_bounds(a, event_idx, schedule, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, schedule, env, state)?;
            la.checked_sub(lb)
        }
        DslExpr::Mul(a, b) => {
            let la = eval_expr_bounds(a, event_idx, schedule, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, schedule, env, state)?;
            la.checked_mul(lb)
        }
        DslExpr::Div(a, b) => {
            let la = eval_expr_bounds(a, event_idx, schedule, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, schedule, env, state)?;
            la.checked_div(lb)
        }
        DslExpr::Min(a, b) => {
            let la = eval_expr_bounds(a, event_idx, schedule, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, schedule, env, state)?;
            Ok(la.min_bounds(lb))
        }
        DslExpr::Max(a, b) => {
            let la = eval_expr_bounds(a, event_idx, schedule, env, state)?;
            let lb = eval_expr_bounds(b, event_idx, schedule, env, state)?;
            Ok(la.max_bounds(lb))
        }
        DslExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            let lx = eval_expr_bounds(x, event_idx, schedule, env, state)?;
            let lt = eval_expr_bounds(threshold, event_idx, schedule, env, state)?;
            lx.smooth_step_bounds(lt, *half_width)
        }
        DslExpr::Barrier {
            x,
            threshold,
            half_width,
        } => {
            let lx = eval_expr_bounds(x, event_idx, schedule, env, state)?;
            let lt = IntervalBounds::point(*threshold)?;
            lx.smooth_step_bounds(lt, *half_width)
        }
        DslExpr::CondExp { expr, basis } => {
            for b in basis {
                let _ = eval_expr_bounds(b, event_idx, schedule, env, state)?;
            }
            eval_expr_bounds(expr, event_idx, schedule, env, state)?;
            // A fitted regression can extrapolate beyond its target range.
            // Only finiteness is guaranteed by the batch evaluator.
            IntervalBounds::new(-f64::MAX, f64::MAX)
        }
    }
}

fn eval_cond_bounds(
    cond: &DslCond,
    event_idx: usize,
    schedule: &[DslEvent],
    env: &ScriptDomainEnv,
    state: &AbstractState,
) -> Result<CondEvalInfo, ScriptDomainError> {
    let hw = env.default_half_width.max(0.0);
    match cond {
        DslCond::Compare { lhs, op, rhs } => {
            let l = eval_expr_bounds(lhs, event_idx, schedule, env, state)?;
            let r = eval_expr_bounds(rhs, event_idx, schedule, env, state)?;
            let (margin, strict) = match op {
                CmpOp::Gt => (l.comparison_margin(r), true),
                CmpOp::Ge => (l.comparison_margin(r), false),
                CmpOp::Lt => (r.comparison_margin(l), true),
                CmpOp::Le => (r.comparison_margin(l), false),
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
            let c = eval_cond_bounds(inner, event_idx, schedule, env, state)?;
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
            let ca = eval_cond_bounds(a, event_idx, schedule, env, state)?;
            let cb = eval_cond_bounds(b, event_idx, schedule, env, state)?;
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
            let ca = eval_cond_bounds(a, event_idx, schedule, env, state)?;
            let cb = eval_cond_bounds(b, event_idx, schedule, env, state)?;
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

/// Refine variable, current spot, and historical fixing bounds inside a `then`
/// (`when_true = true`) or `else` (`when_true = false`) branch.
#[allow(clippy::too_many_arguments)]
fn refine_state_for_cond(
    cond: &DslCond,
    when_true: bool,
    half_width: f64,
    event_idx: usize,
    schedule: &[DslEvent],
    env: &ScriptDomainEnv,
    state: &mut AbstractState,
) {
    let hw = half_width.max(0.0);
    match cond {
        DslCond::Not(inner) => {
            refine_state_for_cond(inner, !when_true, hw, event_idx, schedule, env, state);
        }
        DslCond::And(a, b) => {
            if when_true {
                refine_state_for_cond(a, true, hw, event_idx, schedule, env, state);
                refine_state_for_cond(b, true, hw, event_idx, schedule, env, state);
            }
        }
        DslCond::Or(a, b) => {
            if !when_true {
                refine_state_for_cond(a, false, hw, event_idx, schedule, env, state);
                refine_state_for_cond(b, false, hw, event_idx, schedule, env, state);
            }
        }
        DslCond::Compare { lhs, op, rhs } => {
            let effective_ge = match (op, when_true) {
                (CmpOp::Gt | CmpOp::Ge, true) | (CmpOp::Lt | CmpOp::Le, false) => true,
                (CmpOp::Lt | CmpOp::Le, true) | (CmpOp::Gt | CmpOp::Ge, false) => false,
            };
            if let Ok(rhs_b) = eval_expr_bounds(rhs, event_idx, schedule, env, state) {
                let c = if effective_ge {
                    add_down(rhs_b.lo, -hw)
                } else {
                    add_up(rhs_b.hi, hw)
                };
                if c.is_finite() {
                    apply_target_refinement(lhs, c, effective_ge, event_idx, schedule, env, state);
                }
            }
            if let Ok(lhs_b) = eval_expr_bounds(lhs, event_idx, schedule, env, state) {
                let c = if !effective_ge {
                    add_down(lhs_b.lo, -hw)
                } else {
                    add_up(lhs_b.hi, hw)
                };
                if c.is_finite() {
                    apply_target_refinement(rhs, c, !effective_ge, event_idx, schedule, env, state);
                }
            }
        }
    }
}

fn outward(c: f64, lower: bool) -> f64 {
    if lower { c.next_down() } else { c.next_up() }
}

// A comparison constrains the rounded result. Check the first excluded
// input against the actual operation. If it can still pass, expand the
// result by one ulp before inverting the bound (including rounded zero).
fn inverse_arithmetic_bound(
    expr: &DslExpr,
    right: bool,
    c: f64,
    lower: bool,
    other: IntervalBounds,
) -> Option<(f64, bool)> {
    use DslExpr::*;
    let reverse = match expr {
        Add(..) => false,
        Sub(..) => right,
        Div(..) if right => return None,
        Mul(..) | Div(..) if !other.contains_zero() => other.hi < 0.,
        _ => return None,
    };
    let input_lower = lower != reverse;
    let inverse = |value| {
        let v = IntervalBounds::point(value).ok()?;
        let bounds = match expr {
            Add(..) => v.checked_sub(other),
            Sub(..) if right => other.checked_sub(v),
            Sub(..) => v.checked_add(other),
            Mul(..) => v.checked_div(other),
            Div(..) => v.checked_mul(other),
            _ => return None,
        }
        .ok()?;
        Some(if input_lower { bounds.lo } else { bounds.hi })
    };
    let mut bound = inverse(c)?;
    let probe = outward(bound, input_lower);
    if probe.is_finite()
        && [other.lo, other.hi].into_iter().any(|k| {
            let value = match expr {
                Add(..) => probe + k,
                Sub(..) if right => k - probe,
                Sub(..) => probe - k,
                Mul(..) => probe * k,
                Div(..) => probe / k,
                _ => return false,
            };
            if lower { value >= c } else { value <= c }
        })
    {
        bound = inverse(outward(c, lower))?;
    }
    Some((bound, input_lower))
}

fn apply_target_refinement(
    target: &DslExpr,
    c: f64,
    is_lower: bool,
    event_idx: usize,
    schedule: &[DslEvent],
    env: &ScriptDomainEnv,
    state: &mut AbstractState,
) {
    if !c.is_finite() {
        return;
    }
    match target {
        DslExpr::Spot(a) => {
            apply_interval_bound(state.spots.get_mut(*a), c, is_lower);
            apply_interval_bound(
                state
                    .fixing_history
                    .get_mut(event_idx)
                    .and_then(|row| row.get_mut(*a)),
                c,
                is_lower,
            );
        }
        DslExpr::Var(v) => apply_interval_bound(state.vars.get_mut(*v), c, is_lower),
        DslExpr::Fixing { asset, fixing }
            if *fixing <= event_idx && env.historical.get(*asset, *fixing).is_none() =>
        {
            apply_interval_bound(
                state
                    .fixing_history
                    .get_mut(*fixing)
                    .and_then(|row| row.get_mut(*asset)),
                c,
                is_lower,
            );
            if *fixing == event_idx {
                apply_interval_bound(state.spots.get_mut(*asset), c, is_lower);
            }
        }
        DslExpr::Hist { asset, time, .. } if *time > 0.0 => {
            if let Ok(k) = resolve_hist_event_index(schedule, event_idx, *asset, *time) {
                apply_interval_bound(
                    state
                        .fixing_history
                        .get_mut(k)
                        .and_then(|row| row.get_mut(*asset)),
                    c,
                    is_lower,
                );
                if k == event_idx {
                    apply_interval_bound(state.spots.get_mut(*asset), c, is_lower);
                }
            }
        }
        DslExpr::Neg(inner) => {
            apply_target_refinement(inner, -c, !is_lower, event_idx, schedule, env, state);
        }
        DslExpr::Ln(inner) | DslExpr::Exp(inner) => {
            // Match the two-ulp padding used for each forward transcendental.
            let Ok(edge) = IntervalBounds::point(outward(outward(c, is_lower), is_lower)) else {
                return;
            };
            let inverse = if matches!(target, DslExpr::Ln(_)) {
                edge.checked_exp()
            } else {
                edge.checked_ln()
            };
            if let Ok(interval) = inverse {
                let bound = if is_lower { interval.lo } else { interval.hi };
                apply_target_refinement(inner, bound, is_lower, event_idx, schedule, env, state);
            }
        }
        DslExpr::Sqrt(inner) if c >= 0.0 => {
            let square = if is_lower { mul_down } else { mul_up };
            let mut bound = square(c, c);
            let probe = outward(bound, is_lower);
            if probe >= 0.
                && (if is_lower {
                    probe.sqrt() >= c
                } else {
                    probe.sqrt() <= c
                })
            {
                let edge = outward(c, is_lower);
                bound = square(edge, edge);
            }
            apply_target_refinement(inner, bound, is_lower, event_idx, schedule, env, state);
        }
        DslExpr::Abs(inner) if !is_lower && c >= 0.0 => {
            apply_target_refinement(inner, -c, true, event_idx, schedule, env, state);
            apply_target_refinement(inner, c, false, event_idx, schedule, env, state);
        }
        DslExpr::Add(a, b) | DslExpr::Sub(a, b) | DslExpr::Mul(a, b) | DslExpr::Div(a, b) => {
            for (expr, other, right) in [(a, b, false), (b, a, true)] {
                if let Ok(k) = eval_expr_bounds(other, event_idx, schedule, env, state)
                    && let Some((bound, lower)) =
                        inverse_arithmetic_bound(target, right, c, is_lower, k)
                {
                    apply_target_refinement(expr, bound, lower, event_idx, schedule, env, state);
                }
            }
        }
        DslExpr::Min(a, b) if is_lower => {
            apply_target_refinement(a, c, true, event_idx, schedule, env, state);
            apply_target_refinement(b, c, true, event_idx, schedule, env, state);
        }
        DslExpr::Max(a, b) if !is_lower => {
            apply_target_refinement(a, c, false, event_idx, schedule, env, state);
            apply_target_refinement(b, c, false, event_idx, schedule, env, state);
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
pub(crate) fn smooth_step_c2_real<T: Real>(
    x: T,
    threshold: T,
    half_width: f64,
    strict_at_zero: bool,
) -> T {
    if strict_at_zero && half_width <= 0. {
        return if x.val() > threshold.val() {
            T::one()
        } else {
            T::zero()
        };
    }
    x.smooth_heaviside_c2(threshold, half_width)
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

/// Target specification of a compiled LSMC regression node lowered from
/// `DslExpr::CondExp` (`DirectReg`) or `DslStmt::Exercise` (`ExerciseFuture`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmcTargetKind {
    /// Direct conditional expectation `E(target_reg | basis_regs)`.
    DirectReg(u16),
    /// Continuation value of all discounted future cashflows after an early-exercise
    /// decision, normalized by survival entering the exercise point.
    ExerciseFuture {
        /// Dedicated addition of all earlier payments, reset during training.
        pv_before_reg: u16,
        alive_before_reg: u16,
        exercise_payoff_reg: u16,
        weight_reg: u16,
    },
}

/// Metadata for a single LSMC regression node (`SsaOpcode::Continuation`) inside a
/// [`CompiledMultiAssetScript`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledAmcNode {
    pub id: u16,
    pub event_idx: usize,
    pub dst_reg: u16,
    pub basis_regs: Vec<u16>,
    pub target_kind: AmcTargetKind,
    pub half_width: f64,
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
    pub amc_nodes: Vec<CompiledAmcNode>,
}

impl CompiledMultiAssetScript {
    #[inline]
    pub fn has_amc_nodes(&self) -> bool {
        !self.amc_nodes.is_empty()
    }

    #[inline]
    pub fn amc_node_count(&self) -> usize {
        self.amc_nodes.len()
    }
    #[inline]
    pub fn instruction_count(&self) -> usize {
        self.ssa.instructions.len()
    }

    /// Event-major spot count. Invalid, overflowing layouts saturate at `usize::MAX`.
    #[inline]
    pub fn num_spot_slots(&self) -> usize {
        self.num_events.saturating_mul(self.num_assets)
    }

    /// Total SSA input slots, including discount factors and FX, saturating on overflow.
    #[inline]
    pub fn num_slots(&self) -> usize {
        let extra = self
            .multi_currency
            .as_ref()
            .map_or(0, MultiCurrencySlotLayout::extra_slot_count);
        self.num_spot_slots().saturating_add(extra)
    }

    /// Event-major index for an in-range event and asset, saturating on overflow.
    #[inline]
    pub fn slot_index(&self, event_idx: usize, asset_idx: usize) -> usize {
        event_idx
            .saturating_mul(self.num_assets)
            .saturating_add(asset_idx)
    }

    fn validate_slots(&self) -> Result<usize, ScriptingCompileError> {
        if self.num_events == 0
            || self.event_times.len() != self.num_events
            || self.event_times.iter().any(|&t| !t.is_finite() || t < 0.)
            || self.event_times.windows(2).any(|w| w[0] >= w[1])
            || !self.half_width.is_finite()
            || self.half_width < 0.
            || !self.discount_rate.is_finite()
        {
            return Err(ScriptingCompileError::InvalidPath(
                "invalid compiled schedule or market inputs".into(),
            ));
        }
        self.ssa.validate_with_continuations(0, Some(self))?;
        let slots = self.num_slots();
        if self.ssa.num_assets > slots
            || self.ssa.fixing_count > self.num_events
            || (self.ssa.fixing_count != 0
                && self.ssa.instructions.iter().any(
                    |op| matches!(op, SsaOpcode::Fixing { asset, .. } if *asset >= self.num_assets),
                ))
        {
            return Err(ScriptingCompileError::InvalidPath(
                "SSA input exceeds the slot layout".into(),
            ));
        }
        Ok(slots)
    }

    fn validate_path<T: Real>(&self, path_spots: &[T]) -> Result<(), ScriptingCompileError> {
        let slots = self.validate_slots()?;
        if path_spots.len() < slots {
            return Err(ScriptingCompileError::InvalidPath(format!(
                "path_spots has {} elements, expected at least {}",
                path_spots.len(),
                slots
            )));
        }
        if path_spots[..slots].iter().any(|x| !x.all_lanes_finite()) {
            return Err(ScriptingCompileError::NonFinite("path spot input"));
        }
        if path_spots[self.num_spot_slots()..slots]
            .iter()
            .any(|x| x.val() <= 0.)
        {
            return Err(ScriptingCompileError::InvalidPath(
                "DF and FX slots must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Evaluate a single flattened path (`path_spots[event_idx * num_assets + asset_idx]`).
    pub fn eval_path(&self, path_spots: &[f64]) -> Result<f64, ScriptingCompileError> {
        self.validate_path(path_spots)?;
        Ok(self.forward_registers(path_spots)?[self.ssa.outputs[0] as usize])
    }

    /// Evaluate one path over an AD scalar, rolling back a failed recording.
    /// Recorded payouts request wide accumulation of shared input risk.
    pub fn eval_path_generic<T: Real>(&self, slot_inputs: &[T]) -> Result<T, ScriptDomainError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_path(slot_inputs).map_err(|e| match e {
                ScriptingCompileError::InvalidPath(_) | ScriptingCompileError::NonFinite(_) => {
                    ScriptDomainError::InvalidEvaluationInput(e.to_string())
                }
                _ => e.into(),
            })?;
            let amount = self.forward_registers_generic(slot_inputs)?[self.ssa.outputs[0] as usize];
            // Compensating cash in the forward pass does not compensate
            // the reverse sum of separate payments into one underlying.
            if amount.shares_recorded_node(&amount) {
                return Ok(T::lift_jet2(
                    &[amount],
                    amount.val(),
                    &ql_ad::Jet2Term {
                        grad: [ql_ad::ScaledJetCoeff::from_f64(1.)],
                        ..ql_ad::Jet2Term::zero()
                    },
                ));
            }
            Ok(amount)
        })
    }

    fn forward_registers(&self, path_spots: &[f64]) -> Result<Vec<f64>, ScriptingCompileError> {
        // The scalar API classifies division by zero as a non-finite register.
        self.forward_registers_generic(path_spots)
            .map_err(|_| ScriptingCompileError::NonFinite("SSA register"))
    }

    // Called after scalar or SoA validation, once per path.
    fn forward_registers_generic<T: Real>(
        &self,
        path_spots: &[T],
    ) -> Result<Vec<T>, ScriptDomainError> {
        let mut regs = vec![T::zero(); self.ssa.registers];
        for (pc, op) in self.ssa.instructions.iter().enumerate() {
            match *op {
                SsaOpcode::Const(v) => regs[pc] = T::from_f64(v),
                SsaOpcode::Asset(i) => regs[pc] = path_spots[i],
                SsaOpcode::Fixing { asset, fixing } => {
                    regs[pc] = path_spots[self.slot_index(fixing, asset)];
                }
                SsaOpcode::Var(_) => regs[pc] = T::zero(),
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
                    let den = regs[b as usize];
                    if den.val() == 0.0 {
                        return Err(ScriptDomainError::InvalidEvaluationInput(
                            "division by zero during generic SSA evaluation".into(),
                        ));
                    }
                    regs[dst as usize] = regs[a as usize] / den;
                }
                SsaOpcode::Max { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].max_val(regs[b as usize]);
                }
                SsaOpcode::Min { dst, a, b } => {
                    regs[dst as usize] = regs[a as usize].min_val(regs[b as usize]);
                }
                SsaOpcode::Ln { dst, x } => {
                    let vx = regs[x as usize];
                    if vx.val() <= 0.0 {
                        return Err(ScriptDomainError::InvalidEvaluationInput(
                            "ln of non-positive value during generic SSA evaluation".into(),
                        ));
                    }
                    regs[dst as usize] = vx.ln();
                }
                SsaOpcode::Exp { dst, x } => {
                    regs[dst as usize] = regs[x as usize].exp();
                }
                SsaOpcode::Sqrt { dst, x } => {
                    let vx = regs[x as usize];
                    if vx.val() < 0.0 {
                        return Err(ScriptDomainError::InvalidEvaluationInput(
                            "sqrt of negative value during generic SSA evaluation".into(),
                        ));
                    }
                    regs[dst as usize] = vx.sqrt();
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
                        smooth_barrier(regs[x as usize], T::from_f64(threshold), half_width);
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    regs[dst as usize] =
                        smooth_barrier(regs[x as usize], regs[threshold as usize], half_width);
                }
                SsaOpcode::Continuation { dst, .. } => {
                    if !self.amc_nodes.is_empty() {
                        return Err(ScriptDomainError::InvalidEvaluationInput(
                            "Continuation/Exercise SSA opcodes require batch LSMC evaluation via eval_amc_cg_aad"
                                .into(),
                        ));
                    }
                    regs[dst as usize] = T::zero();
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    let iv = regs[intrinsic as usize];
                    let cv = regs[continuation as usize];
                    let (w, survive) = exercise_pair(iv - cv, half_width);
                    regs[dst as usize] = w * iv + survive * cv;
                }
            }
        }
        if regs.iter().any(|x| !x.all_lanes_finite()) {
            return Err(ScriptingCompileError::NonFinite("SSA generic register").into());
        }
        Ok(regs)
    }

    pub(crate) fn validate_soa(
        &self,
        asset_slices: &[&[f64]],
    ) -> Result<(usize, usize), ScriptingCompileError> {
        let slots = self.validate_slots()?;
        let n_paths = asset_slices.first().map_or(0, |s| s.len());
        if n_paths == 0
            || asset_slices.len() < slots
            || asset_slices[..slots].iter().any(|s| s.len() != n_paths)
        {
            return Err(ScriptingCompileError::InvalidPath(
                "asset SoA slices must be non-empty, equally long, and cover all SSA input slots"
                    .into(),
            ));
        }
        if asset_slices[..slots]
            .iter()
            .any(|slice| slice.iter().any(|x| !x.is_finite()))
        {
            return Err(ScriptingCompileError::NonFinite("path spot input"));
        }
        if asset_slices[self.num_spot_slots()..slots]
            .iter()
            .any(|slice| slice.iter().any(|&x| x <= 0.))
        {
            return Err(ScriptingCompileError::InvalidPath(
                "DF and FX slots must be positive".into(),
            ));
        }
        Ok((slots, n_paths))
    }

    /// Evaluate an SoA batch of paths (`asset_slices.len() >= num_events * num_assets`,
    /// each slice of length `n_paths`) using 8-wide [`F64x8`] SIMD execution.
    pub fn eval_f64x8(&self, asset_slices: &[&[f64]]) -> Result<Vec<f64>, ScriptingCompileError> {
        let (_, n_paths) = self.validate_soa(asset_slices)?;
        let mut out = vec![0.0; n_paths];
        let mut simd_regs = vec![F64x8::splat(0.0); self.ssa.registers];
        for (i, chunk) in out.chunks_mut(8).enumerate() {
            let lanes =
                self.forward_simd_registers(asset_slices, i * 8, chunk.len(), &mut simd_regs)?;
            chunk.copy_from_slice(&lanes.to_array()[..chunk.len()]);
        }

        Ok(out)
    }

    /// Evaluate a single path and run a zero-tape SSA reverse-mode adjoint sweep,
    /// returning `(pv, d_pv_d_path_spots)`.
    pub fn eval_path_aad(
        &self,
        path_spots: &[f64],
    ) -> Result<(f64, Vec<f64>), ScriptingCompileError> {
        self.validate_path(path_spots)?;
        self.eval_validated_path_aad(path_spots, &mut Adjoints::new(self))
    }

    fn eval_validated_path_aad(
        &self,
        path_spots: &[f64],
        bar_regs: &mut Adjoints<f64>,
    ) -> Result<(f64, Vec<f64>), ScriptingCompileError> {
        let slots = self.num_slots();
        let regs = self.forward_registers(path_spots)?;
        let out_reg = self.ssa.outputs[0] as usize;
        let pv = regs[out_reg];

        let mut bar_spots = vec![0.0; slots];
        bar_regs.add(out_reg, 1.0);

        for (pc, op) in self.ssa.instructions.iter().enumerate().rev() {
            match *op {
                SsaOpcode::Const(_) | SsaOpcode::Var(_) | SsaOpcode::Continuation { .. } => {}
                SsaOpcode::Asset(i) => {
                    bar_spots[i] += bar_regs.value(pc);
                }
                SsaOpcode::Fixing { asset, fixing } => {
                    bar_spots[self.slot_index(fixing, asset)] += bar_regs.value(pc);
                }
                SsaOpcode::Add { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    bar_regs.add(a as usize, bar);
                    bar_regs.add(b as usize, bar);
                }
                SsaOpcode::Sub { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    if a == b || bar == 0.0 {
                        continue;
                    }
                    bar_regs.add(a as usize, bar);
                    bar_regs.add(b as usize, -bar);
                }
                SsaOpcode::Mul { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    bar_regs.add(a as usize, bar * regs[b as usize]);
                    bar_regs.add(b as usize, bar * regs[a as usize]);
                }
                SsaOpcode::Div { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    // The forward pass already checked the divisor. For x/x,
                    // cancel the two partials before touching x's adjoint.
                    if a == b || bar == 0.0 {
                        continue;
                    }
                    let ra = regs[a as usize];
                    let rb = regs[b as usize];
                    bar_regs.add(a as usize, bar / rb);
                    if ra != 0. {
                        let rb2 = rb * rb;
                        let wb = -ra / rb2;
                        bar_regs.add(
                            b as usize,
                            if rb2.is_normal() && wb.is_normal() {
                                bar * wb
                            } else {
                                scaled_divisor_adjoint(bar, ra, rb)
                            },
                        );
                    }
                }
                SsaOpcode::Max { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    if regs[a as usize] >= regs[b as usize] {
                        bar_regs.add(a as usize, bar);
                    } else {
                        bar_regs.add(b as usize, bar);
                    }
                }
                SsaOpcode::Min { dst, a, b } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    if regs[a as usize] <= regs[b as usize] {
                        bar_regs.add(a as usize, bar);
                    } else {
                        bar_regs.add(b as usize, bar);
                    }
                }
                SsaOpcode::Ln { dst, x } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    let rx = regs[x as usize];
                    if rx <= 0.0 {
                        return Err(ScriptingCompileError::NonFinite("ln reverse gradient"));
                    }
                    bar_regs.add(x as usize, bar / rx);
                }
                SsaOpcode::Exp { dst, x } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    bar_regs.add(x as usize, bar * regs[dst as usize]);
                }
                SsaOpcode::Sqrt { dst, x } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    let r = regs[dst as usize];
                    if r > 0.0 {
                        bar_regs.add(x as usize, bar * (0.5 / r));
                    }
                }
                SsaOpcode::Abs { dst, x } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    let rx = regs[x as usize];
                    // Match the right-continuous Real::abs derivative at ±0.
                    bar_regs.add(x as usize, if rx >= 0.0 { bar } else { -bar });
                }
                SsaOpcode::SmoothBarrier {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    let bar = bar_regs.value(dst as usize);
                    if half_width == 0.0 || bar == 0.0 {
                        continue;
                    }
                    bar_regs.add(
                        x as usize,
                        smooth_barrier_vjp(regs[x as usize] - threshold, half_width, bar),
                    );
                }
                SsaOpcode::SmoothStep {
                    dst,
                    x,
                    threshold,
                    half_width,
                } => {
                    let bar = bar_regs.value(dst as usize);
                    if x == threshold || half_width == 0.0 || bar == 0.0 {
                        continue;
                    }
                    let bg = smooth_barrier_vjp(
                        regs[x as usize] - regs[threshold as usize],
                        half_width,
                        bar,
                    );
                    bar_regs.add(x as usize, bg);
                    bar_regs.add(threshold as usize, -bg);
                }
                SsaOpcode::Exercise {
                    dst,
                    intrinsic,
                    continuation,
                    half_width,
                } => {
                    let bar = bar_regs.value(dst as usize);
                    if bar == 0.0 {
                        continue;
                    }
                    let iv = regs[intrinsic as usize];
                    let cv = regs[continuation as usize];
                    let diff = iv - cv;
                    let (w, survive) = exercise_pair(diff, half_width);
                    let dw_diff = smooth_barrier_vjp(diff, half_width, diff);
                    bar_regs.add(intrinsic as usize, bar * (w + dw_diff));
                    bar_regs.add(continuation as usize, bar * (survive - dw_diff));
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
        let (slots, n_paths) = self.validate_soa(asset_slices)?;
        let mut pvs = Vec::with_capacity(n_paths);
        let mut grads_by_slot = vec![vec![0.0; n_paths]; slots];
        let mut path_buf = vec![0.0; slots];
        let mut bar_regs = Adjoints::<f64>::new(self);
        for path_idx in 0..n_paths {
            for slot in 0..slots {
                path_buf[slot] = asset_slices[slot][path_idx];
            }
            bar_regs.clear();
            let (pv, grad) = self.eval_validated_path_aad(&path_buf, &mut bar_regs)?;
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
        let step = amc_lsmc_step_forward(
            exercise_intrinsic,
            &continuation_realized,
            basis_phi,
            n_basis,
            ridge,
            self.half_width,
        )?;
        Ok(step.values)
    }
}

#[inline]
pub(crate) fn scaled_divisor_adjoint(bar: f64, a: f64, b: f64) -> f64 {
    // Neither b² nor the local partial needs to fit before applying the seed.
    (ql_ad::ScaledJetCoeff::from_f64(-bar) * a / b / b).to_f64()
}

#[inline]
pub(crate) fn simd_smooth_barrier(x: F64x8, threshold: F64x8, half_width: f64) -> F64x8 {
    ql_ad::smooth_c2_simd(x - threshold, half_width).0
}

impl SsaBuilder {
    fn const_of(&self, reg: u16) -> Option<f64> {
        match self.instructions.get(reg as usize)? {
            SsaOpcode::Const(value) => Some(*value),
            _ => None,
        }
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
        self.intern(SsaKey::Add(x, y), |dst| SsaOpcode::Add { dst, a, b })
    }

    fn emit_sub(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b)) {
            return self.emit_const(va - vb);
        }
        if self.const_of(b) == Some(0.0) {
            return Ok(a);
        }
        self.intern(SsaKey::Sub(a, b), |dst| SsaOpcode::Sub { dst, a, b })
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
        self.intern(SsaKey::Mul(x, y), |dst| SsaOpcode::Mul { dst, a, b })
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
        self.intern(SsaKey::Div(a, b), |dst| SsaOpcode::Div { dst, a, b })
    }

    fn emit_max(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if a == b {
            return Ok(a);
        }
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b)) {
            return self.emit_const(va.max(vb));
        }
        self.intern(SsaKey::Max(a, b), |dst| SsaOpcode::Max { dst, a, b })
    }

    fn emit_min(&mut self, a: u16, b: u16) -> Result<u16, ScriptingCompileError> {
        if a == b {
            return Ok(a);
        }
        if let (Some(va), Some(vb)) = (self.const_of(a), self.const_of(b)) {
            return self.emit_const(va.min(vb));
        }
        self.intern(SsaKey::Min(a, b), |dst| SsaOpcode::Min { dst, a, b })
    }

    fn emit_ln(&mut self, x: u16) -> Result<u16, ScriptingCompileError> {
        if let Some(vx) = self.const_of(x)
            && vx > 0.0
        {
            return self.emit_const(vx.ln());
        }
        self.intern(SsaKey::Ln(x), |dst| SsaOpcode::Ln { dst, x })
    }

    fn emit_exp(&mut self, x: u16) -> Result<u16, ScriptingCompileError> {
        if let Some(vx) = self.const_of(x) {
            let e = vx.exp();
            if e.is_finite() {
                return self.emit_const(e);
            }
        }
        self.intern(SsaKey::Exp(x), |dst| SsaOpcode::Exp { dst, x })
    }

    fn emit_sqrt(&mut self, x: u16) -> Result<u16, ScriptingCompileError> {
        if let Some(vx) = self.const_of(x)
            && vx >= 0.0
        {
            return self.emit_const(vx.sqrt());
        }
        self.intern(SsaKey::Sqrt(x), |dst| SsaOpcode::Sqrt { dst, x })
    }

    fn emit_abs(&mut self, x: u16) -> Result<u16, ScriptingCompileError> {
        if let Some(vx) = self.const_of(x) {
            return self.emit_const(vx.abs());
        }
        self.intern(SsaKey::Abs(x), |dst| SsaOpcode::Abs { dst, x })
    }

    fn emit_continuation(&mut self, id: u16) -> Result<u16, ScriptingCompileError> {
        self.push_op(|dst| SsaOpcode::Continuation {
            dst,
            continuation: id,
        })
    }

    fn emit_unique_smooth_barrier(
        &mut self,
        x: u16,
        threshold: f64,
        half_width: f64,
    ) -> Result<u16, ScriptingCompileError> {
        self.push_op(|dst| SsaOpcode::SmoothBarrier {
            dst,
            x,
            threshold: normalize_zero(threshold),
            half_width: normalize_zero(half_width),
        })
    }

    fn emit_smooth_barrier(
        &mut self,
        x: u16,
        threshold: f64,
        half_width: f64,
    ) -> Result<u16, ScriptingCompileError> {
        if let Some(vx) = self.const_of(x) {
            return self.emit_const(smooth_barrier(vx, threshold, half_width));
        }
        self.emit_barrier(x, threshold, half_width)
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
        self.emit_step(x, threshold, half_width)
    }

    // Mirror blend_state. Use the hard selector as an anchor, with the
    // remaining weight between −½ and ½ even for opposite-signed amounts.
    fn emit_blend(
        &mut self,
        cond: SsaCondition,
        a: u16,
        b: u16,
        fuzzy: bool,
    ) -> Result<u16, ScriptingCompileError> {
        let SsaCondition { yes, no, .. } = cond;
        if !fuzzy || a == b || self.const_of(yes) == Some(0.) || self.const_of(no) == Some(0.) {
            return self.emit_mux(yes, a, b);
        }
        let side = self.emit_smooth_barrier(yes, 0.5, 0.)?;
        let anchor = self.emit_mux(side, a, b)?;
        let zero = self.emit_const(0.)?;
        let neg_no = self.emit_sub(zero, no)?;
        let offset = self.emit_mux(side, neg_no, yes)?;
        let da = self.emit_mul(offset, a)?;
        let db = self.emit_mul(offset, b)?;
        let correction = self.emit_sub(da, db)?;
        self.emit_add(anchor, correction)
    }

    // Match survival_weight. In the center the two cash weights should sum
    // to one. Beyond the midpoint use the small opposite tail directly.
    fn emit_survival(
        &mut self,
        x: u16,
        barrier: f64,
        half_width: f64,
        weight: u16,
    ) -> Result<u16, ScriptingCompileError> {
        let complement = self.one_minus(weight)?;
        if half_width == 0. {
            return Ok(complement);
        }
        // First float x with rounded x−barrier > half_width/2. Keep the
        // halfway rounding boundary even when the barrier cancels it.
        let w = ql_ad::ScaledJetCoeff::from_f64;
        let edge = 0.5 * half_width;
        let cut = (w(barrier) + w(edge) + (w(edge.next_up()) - w(edge)) * 0.5).to_f64();
        let first = if cut - barrier > edge {
            cut
        } else {
            cut.next_up()
        };
        if !first.is_finite() {
            return Ok(complement);
        }
        let tail = self.emit_smooth_barrier(x, first, 0.)?;
        let threshold = self.emit_const(barrier)?;
        let opposite = self.emit_smooth_step(threshold, x, half_width)?;
        self.emit_mux(tail, opposite, complement)
    }

    fn one_minus(&mut self, weight: u16) -> Result<u16, ScriptingCompileError> {
        let one = self.emit_const(1.)?;
        self.emit_sub(one, weight)
    }

    fn emit_supported(
        &mut self,
        activity: u16,
        value: u16,
        fallback: u16,
    ) -> Result<u16, ScriptingCompileError> {
        let zero = self.emit_const(0.)?;
        let inactive = self.emit_smooth_step(zero, activity, 0.)?;
        self.emit_mux(inactive, fallback, value)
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
        if self.const_of(v_else) == Some(0.0) {
            return self.emit_mul(w, v_then);
        }
        let one_minus_w = self.one_minus(w)?;
        if self.const_of(v_then) == Some(0.0) {
            return self.emit_mul(one_minus_w, v_else);
        }
        let lhs = self.emit_mul(w, v_then)?;
        let rhs = self.emit_mul(one_minus_w, v_else)?;
        self.emit_add(lhs, rhs)
    }
}

#[derive(Clone)]
struct SsaLoweringState {
    vars: Vec<u16>,
    alive: u16,
    branch_activity: Option<u16>,
    half_width: f64,
}

impl SsaLoweringState {
    fn branch(
        &self,
        builder: &mut SsaBuilder,
        activity: u16,
    ) -> Result<Self, ScriptingCompileError> {
        let activity = match self.branch_activity {
            Some(parent) => builder.emit_min(parent, activity)?,
            None => activity,
        };
        Ok(Self {
            branch_activity: Some(activity),
            ..self.clone()
        })
    }

    // The straight-line program executes both sides. Substitute a safe operand only
    // on inactive paths and leave the fuzzy weight for the final branch merge.
    fn operand(
        &self,
        builder: &mut SsaBuilder,
        value: u16,
        fallback: f64,
    ) -> Result<u16, ScriptingCompileError> {
        let Some(activity) = self.branch_activity else {
            return Ok(value);
        };
        if builder.const_of(value) == Some(fallback) {
            return Ok(value);
        }
        let fallback = builder.emit_const(fallback)?;
        if self.half_width == 0.0 {
            return builder.emit_mux(activity, value, fallback);
        }
        builder.emit_supported(activity, value, fallback)
    }

    fn sum_operand(
        &self,
        builder: &mut SsaBuilder,
        a: u16,
        b: u16,
    ) -> Result<u16, ScriptingCompileError> {
        // Skip masking if one addend cannot overflow even the largest finite input.
        if [a, b].into_iter().any(|r| {
            builder
                .const_of(r)
                .is_some_and(|v| (v.abs() + f64::MAX).is_finite())
        }) {
            return Ok(a);
        }
        self.operand(builder, a, 0.0)
    }

    fn cash_total(
        &self,
        builder: &mut SsaBuilder,
        terms: &mut Vec<u16>,
    ) -> Result<u16, ScriptingCompileError> {
        terms.retain(|&v| builder.const_of(v) != Some(0.));
        let compensate = terms.len() > 2 && terms[1..].iter().any(|&r| r != terms[0]);
        let mut hi = builder.emit_const(0.)?;
        let mut lo = hi;
        for (i, &term) in terms.iter().enumerate() {
            let prev = self.sum_operand(builder, hi, term)?;
            hi = builder.emit_add(prev, term)?;
            // The final addition rounds once. Only earlier additions can hide
            // an amount that a later payment would reveal by cancellation.
            if !compensate || i + 1 == terms.len() || builder.const_of(prev) == Some(0.) {
                continue;
            }
            // Knuth TwoSum in existing SSA operations, including the AD lanes.
            let v = builder.emit_sub(hi, prev)?;
            let z = builder.emit_sub(hi, v)?;
            let a = builder.emit_sub(prev, z)?;
            let b = builder.emit_sub(term, v)?;
            let error = builder.emit_add(a, b)?;
            lo = builder.emit_add(lo, error)?;
        }
        builder.emit_add(hi, lo)
    }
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
    let spot_slots = checked_slots::<&[f64]>(num_events.saturating_mul(num_assets))?;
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
    let mut totals = Vec::new();
    builder.emit_const(0.)?;

    let mut state = SsaLoweringState {
        vars: var_regs,
        alive,
        branch_activity: None,
        half_width: cfg.half_width,
    };
    let mut amc_nodes = Vec::new();

    for (event_idx, ev) in prog.events.iter().enumerate() {
        let mut step = SsaEvent {
            event_idx,
            schedule: &prog.events,
            num_assets,
            cfg,
            mc_layout: mc_layout.as_ref(),
            builder: &mut builder,
            amc_nodes: &mut amc_nodes,
        };
        let subtotal = step.block(&ev.statements, &mut totals, false, &mut state)?;
        if builder.const_of(subtotal) != Some(0.) {
            totals.push(subtotal);
        }
    }

    let total_pv = state.cash_total(&mut builder, &mut totals)?;
    let extra_slots = mc_layout
        .as_ref()
        .map_or(0, MultiCurrencySlotLayout::extra_slot_count);
    let total_slots = checked_slots::<&[f64]>(spot_slots.saturating_add(extra_slots))?;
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
        amc_nodes,
    })
}

// Within the open transition band, both one-sided C2 tails are strictly
// positive, even if the larger one rounds to one. Use min/max for activity
// so a product of many tiny positive weights cannot mask an invalid operand.
#[derive(Copy, Clone)]
struct SsaCondition {
    yes: u16,
    no: u16,
    then_activity: u16,
    else_activity: u16,
}

impl SsaCondition {
    fn negate(self) -> Self {
        Self {
            yes: self.no,
            no: self.yes,
            then_activity: self.else_activity,
            else_activity: self.then_activity,
        }
    }
}

// Recursive branches fork the payoff state. They share the event's
// observations, market layout, SSA registers and continuation order.
struct SsaEvent<'a> {
    event_idx: usize,
    schedule: &'a [DslEvent],
    num_assets: usize,
    cfg: &'a ScriptLoweringConfig,
    mc_layout: Option<&'a MultiCurrencySlotLayout>,
    builder: &'a mut SsaBuilder,
    amc_nodes: &'a mut Vec<CompiledAmcNode>,
}

impl SsaEvent<'_> {
    fn cashflow(
        &mut self,
        amt: u16,
        state: &SsaLoweringState,
        currency_index: usize,
        discount_time: f64,
    ) -> Result<u16, ScriptDomainError> {
        let event_idx = self.event_idx;
        let event_time = self.schedule[event_idx].time;
        let amt = if self.mc_layout.is_some() || self.cfg.discount_rate < 0.0 {
            state.operand(self.builder, amt, 0.0)?
        } else {
            amt
        };
        let Some(layout) = self.mc_layout else {
            if currency_index != 0 {
                return Err(ScriptDomainError::MultiCurrencyUnsupportedInSsa { currency_index });
            }
            let df = CurrencyDiscountCurve::FlatRate(self.cfg.discount_rate).df(discount_time)?;
            let df_reg = self.builder.emit_const(df)?;
            return Ok(self.builder.emit_mul(amt, df_reg)?);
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
            let fx_reg = self.builder.emit_asset(fx_slot)?;
            let pay_t = normalize_zero(discount_time);
            let ev_t = normalize_zero(event_time);
            let eff_df = if pay_t.to_bits() == ev_t.to_bits() {
                let df0 = layout.df_slot_index(0, pay_t).ok_or_else(|| {
                    ScriptDomainError::InvalidEvaluationInput(format!(
                        "missing domestic DF slot at t={pay_t}"
                    ))
                })?;
                self.builder.emit_asset(df0)?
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
                let r_df0_ev = self.builder.emit_asset(df0_ev)?;
                let r_dfc_pay = self.builder.emit_asset(dfc_pay)?;
                let r_dfc_ev = self.builder.emit_asset(dfc_ev)?;
                let r_dfc_ev = state.operand(self.builder, r_dfc_ev, 1.0)?;
                let r_df0_ev = state.operand(self.builder, r_df0_ev, 0.0)?;
                let fwd_df = self.builder.emit_div(r_dfc_pay, r_dfc_ev)?;
                self.builder.emit_mul(r_df0_ev, fwd_df)?
            };
            let converted = self.builder.emit_mul(amt, fx_reg)?;
            return Ok(self.builder.emit_mul(converted, eff_df)?);
        }

        let df_slot = layout
            .df_slot_index(currency_index, discount_time)
            .ok_or_else(|| {
                ScriptDomainError::InvalidEvaluationInput(format!(
                    "missing DF slot for currency {currency_index} at t={discount_time}"
                ))
            })?;
        let df_reg = self.builder.emit_asset(df_slot)?;
        let disc_amt = self.builder.emit_mul(amt, df_reg)?;
        if let Some(fx_slot) = fx_slot_opt {
            let fx_reg = self.builder.emit_asset(fx_slot)?;
            Ok(self.builder.emit_mul(disc_amt, fx_reg)?)
        } else {
            Ok(disc_amt)
        }
    }

    fn block(
        &mut self,
        stmts: &[DslStmt],
        totals: &mut Vec<u16>,
        in_if_branch: bool,
        state: &mut SsaLoweringState,
    ) -> Result<u16, ScriptDomainError> {
        let mut terms = Vec::new();
        for stmt in stmts {
            match stmt {
                DslStmt::Assign { var, expr } => {
                    let val = self.expression(expr, state)?;
                    state.vars[*var] = val;
                }
                DslStmt::Pay {
                    amount,
                    currency_index,
                    discount_time,
                } => {
                    let amt = self.expression(amount, state)?;
                    let weighted = self.builder.emit_mul(state.alive, amt)?;
                    let disc_amt =
                        self.cashflow(weighted, state, *currency_index, *discount_time)?;
                    terms.push(disc_amt);
                }
                DslStmt::Autocall {
                    spot_expr,
                    barrier,
                    half_width,
                    redemption,
                    discount_time,
                } => {
                    let x = self.expression(spot_expr, state)?;
                    let w_ac = self.builder.emit_smooth_barrier(x, *barrier, *half_width)?;
                    let red = self.expression(redemption, state)?;
                    let trigger = self.builder.emit_mul(state.alive, w_ac)?;
                    let weighted = self.builder.emit_mul(trigger, red)?;
                    let red_df = self.cashflow(weighted, state, 0, *discount_time)?;
                    terms.push(red_df);

                    let survive = self.builder.emit_survival(x, *barrier, *half_width, w_ac)?;
                    state.alive = self.builder.emit_mul(state.alive, survive)?;
                }
                DslStmt::Exercise {
                    payoff,
                    currency_index,
                    discount_time,
                    half_width,
                    basis,
                } => {
                    if in_if_branch {
                        return Err(ScriptDomainError::InvalidEvaluationInput(
                            "DslStmt::Exercise cannot be nested inside DslStmt::If".into(),
                        ));
                    }
                    // Give past cash its own register. Training can then clear the
                    // prefix without affecting shared expressions or losing small coupons.
                    let a = state.cash_total(self.builder, totals)?;
                    let b = state.cash_total(self.builder, &mut terms)?;
                    let pv_before_reg = self.builder.push_op(|dst| SsaOpcode::Add { dst, a, b })?;
                    totals.clear();
                    totals.push(pv_before_reg);
                    terms.clear();
                    let alive_before_reg = state.alive;
                    let raw_payoff = self.expression(payoff, state)?;
                    let h_reg =
                        self.cashflow(raw_payoff, state, *currency_index, *discount_time)?;
                    let mut basis_regs = Vec::with_capacity(basis.len().max(3));
                    if basis.is_empty() {
                        let c1 = self.builder.emit_const(1.0)?;
                        let s0 = self.builder.emit_asset(self.event_idx * self.num_assets)?;
                        let s0_sq = self.builder.emit_mul(s0, s0)?;
                        basis_regs.extend([c1, s0, s0_sq]);
                    } else {
                        for b_expr in basis {
                            basis_regs.push(self.expression(b_expr, state)?);
                        }
                    }
                    let id = u16::try_from(self.amc_nodes.len()).map_err(|_| {
                        ScriptDomainError::InvalidEvaluationInput(
                            "too many AMC regression nodes in script".into(),
                        )
                    })?;
                    let c_hat_reg = self.builder.emit_continuation(id)?;
                    let eff_hw = if *half_width > 0.0 {
                        *half_width
                    } else {
                        self.cfg.half_width
                    };
                    let diff_reg = self.builder.emit_sub(h_reg, c_hat_reg)?;
                    let w_reg = self
                        .builder
                        .emit_unique_smooth_barrier(diff_reg, 0.0, eff_hw)?;
                    self.amc_nodes.push(CompiledAmcNode {
                        id,
                        event_idx: self.event_idx,
                        dst_reg: c_hat_reg,
                        basis_regs,
                        target_kind: AmcTargetKind::ExerciseFuture {
                            pv_before_reg,
                            alive_before_reg,
                            exercise_payoff_reg: h_reg,
                            weight_reg: w_reg,
                        },
                        half_width: eff_hw,
                    });

                    let trig_pay = self.builder.emit_mul(w_reg, h_reg)?;
                    let weighted = self.builder.emit_mul(state.alive, trig_pay)?;
                    terms.push(weighted);

                    let survive = self.builder.emit_survival(diff_reg, 0., eff_hw, w_reg)?;
                    state.alive = self.builder.emit_mul(state.alive, survive)?;
                }
                DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let condition = self.condition(cond, state)?;
                    let mut then_state = state.branch(self.builder, condition.then_activity)?;
                    let pv_then = self.block(then_body, totals, true, &mut then_state)?;

                    let mut else_state = state.branch(self.builder, condition.else_activity)?;
                    let pv_else = self.block(else_body, totals, true, &mut else_state)?;

                    let fuzzy = state.half_width > 0.;
                    for (i, var) in state.vars.iter_mut().enumerate() {
                        *var = self.builder.emit_blend(
                            condition,
                            then_state.vars[i],
                            else_state.vars[i],
                            fuzzy,
                        )?;
                    }
                    state.alive = self.builder.emit_blend(
                        condition,
                        then_state.alive,
                        else_state.alive,
                        fuzzy,
                    )?;
                    let branch_pv = self
                        .builder
                        .emit_blend(condition, pv_then, pv_else, fuzzy)?;
                    terms.push(branch_pv);
                }
            }
        }
        Ok(state.cash_total(self.builder, &mut terms)?)
    }

    fn condition(
        &mut self,
        cond: &DslCond,
        state: &SsaLoweringState,
    ) -> Result<SsaCondition, ScriptDomainError> {
        let hw = self.cfg.half_width;
        match cond {
            DslCond::Compare { lhs, op, rhs } => {
                let l = self.expression(lhs, state)?;
                let r = self.expression(rhs, state)?;
                let (x, threshold) = match op {
                    CmpOp::Gt | CmpOp::Ge => (l, r),
                    CmpOp::Lt | CmpOp::Le => (r, l),
                };
                let (yes, no) = if hw > 0.0 {
                    (
                        self.builder.emit_smooth_step(x, threshold, hw)?,
                        self.builder.emit_smooth_step(threshold, x, hw)?,
                    )
                } else if matches!(op, CmpOp::Gt | CmpOp::Lt) {
                    let no = self.builder.emit_smooth_step(threshold, x, 0.)?;
                    (self.builder.one_minus(no)?, no)
                } else {
                    let yes = self.builder.emit_smooth_step(x, threshold, 0.)?;
                    (yes, self.builder.one_minus(yes)?)
                };
                Ok(SsaCondition {
                    yes,
                    no,
                    then_activity: yes,
                    else_activity: no,
                })
            }
            DslCond::Not(inner) => Ok(self.condition(inner, state)?.negate()),
            DslCond::And(a, b) | DslCond::Or(a, b) => {
                // Use the same De Morgan expansion as FuzzyTruth.
                let flip = |c: SsaCondition| {
                    if matches!(cond, DslCond::Or(..)) {
                        c.negate()
                    } else {
                        c
                    }
                };
                let a = flip(self.condition(a, state)?);
                let b = flip(self.condition(b, state)?);
                let then_activity = self.builder.emit_min(a.then_activity, b.then_activity)?;
                let else_activity = self.builder.emit_max(a.else_activity, b.else_activity)?;
                let (yes, no) = if hw == 0. {
                    (then_activity, else_activity)
                } else {
                    let extra = self.builder.emit_mul(a.yes, b.no)?;
                    let yes = self.builder.emit_mul(a.yes, b.yes)?;
                    let no = self.builder.emit_add(a.no, extra)?;
                    // When either operand is false the complement is exactly one,
                    // even if the other operand's two tails round independently.
                    let one = self.builder.emit_const(1.)?;
                    (yes, self.builder.emit_supported(then_activity, no, one)?)
                };
                Ok(flip(SsaCondition {
                    yes,
                    no,
                    then_activity,
                    else_activity,
                }))
            }
        }
    }

    fn expression(
        &mut self,
        expr: &DslExpr,
        state: &SsaLoweringState,
    ) -> Result<u16, ScriptDomainError> {
        match expr {
            DslExpr::Const(v) => Ok(self.builder.emit_const(*v)?),
            DslExpr::Var(idx) => Ok(state.vars[*idx]),
            DslExpr::Spot(asset) => Ok(self
                .builder
                .emit_asset(self.event_idx * self.num_assets + *asset)?),
            DslExpr::Fixing { asset, fixing } => {
                if let Some(v) = self.cfg.historical.get(*asset, *fixing) {
                    Ok(self.builder.emit_const(v)?)
                } else {
                    Ok(self
                        .builder
                        .emit_asset(*fixing * self.num_assets + *asset)?)
                }
            }
            DslExpr::Hist { asset, time, value } => {
                if *time <= 0.0 {
                    Ok(self.builder.emit_const(*value)?)
                } else {
                    let hist_idx =
                        resolve_hist_event_index(self.schedule, self.event_idx, *asset, *time)?;
                    Ok(self
                        .builder
                        .emit_asset(hist_idx * self.num_assets + *asset)?)
                }
            }
            DslExpr::Neg(x) => {
                let rx = self.expression(x, state)?;
                let zero = self.builder.emit_const(0.0)?;
                Ok(self.builder.emit_sub(zero, rx)?)
            }
            DslExpr::Ln(x) => {
                let rx = self.expression(x, state)?;
                let rx = state.operand(self.builder, rx, 1.0)?;
                Ok(self.builder.emit_ln(rx)?)
            }
            DslExpr::Exp(x) => {
                let rx = self.expression(x, state)?;
                let rx = state.operand(self.builder, rx, 0.0)?;
                Ok(self.builder.emit_exp(rx)?)
            }
            DslExpr::Sqrt(x) => {
                let rx = self.expression(x, state)?;
                let rx = state.operand(self.builder, rx, 1.0)?;
                Ok(self.builder.emit_sqrt(rx)?)
            }
            DslExpr::Abs(x) => {
                let rx = self.expression(x, state)?;
                Ok(self.builder.emit_abs(rx)?)
            }
            DslExpr::Add(a, b) => {
                let ra = self.expression(a, state)?;
                let rb = self.expression(b, state)?;
                {
                    let ra = state.sum_operand(self.builder, ra, rb)?;
                    Ok(self.builder.emit_add(ra, rb)?)
                }
            }
            DslExpr::Sub(a, b) => {
                let ra = self.expression(a, state)?;
                let rb = self.expression(b, state)?;
                let ra = if ra == rb {
                    ra
                } else {
                    state.sum_operand(self.builder, ra, rb)?
                };
                Ok(self.builder.emit_sub(ra, rb)?)
            }
            DslExpr::Mul(a, b) => {
                let ra = self.expression(a, state)?;
                let rb = self.expression(b, state)?;
                let ra = if [ra, rb]
                    .into_iter()
                    .any(|r| self.builder.const_of(r).is_some_and(|v| v.abs() <= 1.0))
                {
                    ra
                } else {
                    state.operand(self.builder, ra, 0.0)?
                };
                Ok(self.builder.emit_mul(ra, rb)?)
            }
            DslExpr::Div(a, b) => {
                let ra = self.expression(a, state)?;
                let rb = self.expression(b, state)?;
                // Preserve a shared register when masking an inactive divisor.
                let den = state.operand(self.builder, rb, 1.0)?;
                let num = if ra == rb { den } else { ra };
                Ok(self.builder.emit_div(num, den)?)
            }
            DslExpr::Min(a, b) => {
                let ra = self.expression(a, state)?;
                let rb = self.expression(b, state)?;
                Ok(self.builder.emit_min(ra, rb)?)
            }
            DslExpr::Max(a, b) => {
                let ra = self.expression(a, state)?;
                let rb = self.expression(b, state)?;
                Ok(self.builder.emit_max(ra, rb)?)
            }
            DslExpr::SmoothStep {
                x,
                threshold,
                half_width,
            } => {
                let rx = self.expression(x, state)?;
                let rt = self.expression(threshold, state)?;
                Ok(self.builder.emit_smooth_step(rx, rt, *half_width)?)
            }
            DslExpr::Barrier {
                x,
                threshold,
                half_width,
            } => {
                let rx = self.expression(x, state)?;
                Ok(self
                    .builder
                    .emit_smooth_barrier(rx, *threshold, *half_width)?)
            }
            DslExpr::CondExp { expr, basis } => {
                // Fit only the paths reaching this expression. The branch blend
                // already applies the fuzzy weight, so use binary support here.
                let active;
                let state = if self.builder.const_of(state.alive) == Some(1.) {
                    state
                } else {
                    let activity = if state.half_width == 0. {
                        let zero = self.builder.emit_const(0.)?;
                        let dead = self.builder.emit_smooth_step(zero, state.alive, 0.)?;
                        self.builder.one_minus(dead)?
                    } else {
                        state.alive
                    };
                    active = state.branch(self.builder, activity)?;
                    &active
                };
                let target_reg = self.expression(expr, state)?;
                let target_reg = state.operand(self.builder, target_reg, 0.)?;
                let mut basis_regs = Vec::with_capacity(basis.len());
                for b_expr in basis {
                    let basis_reg = self.expression(b_expr, state)?;
                    basis_regs.push(state.operand(self.builder, basis_reg, 0.)?);
                }
                let id = u16::try_from(self.amc_nodes.len()).map_err(|_| {
                    ScriptDomainError::InvalidEvaluationInput(
                        "too many AMC regression nodes in script".into(),
                    )
                })?;
                let dst = self.builder.emit_continuation(id)?;
                self.amc_nodes.push(CompiledAmcNode {
                    id,
                    event_idx: self.event_idx,
                    dst_reg: dst,
                    basis_regs,
                    target_kind: AmcTargetKind::DirectReg(target_reg),
                    half_width: 0.0,
                });
                Ok(dst)
            }
        }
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
            validate_stmt_structure(
                st,
                event_idx,
                &prog.events,
                num_vars,
                historical,
                single_currency_only,
            )?;
        }
    }
    Ok(())
}

fn validate_stmt_structure(
    st: &DslStmt,
    event_idx: usize,
    schedule: &[DslEvent],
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
            validate_expr_structure(expr, event_idx, schedule, num_vars, historical)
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
            validate_expr_structure(amount, event_idx, schedule, num_vars, historical)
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
            validate_expr_structure(spot_expr, event_idx, schedule, num_vars, historical)?;
            validate_expr_structure(redemption, event_idx, schedule, num_vars, historical)
        }
        DslStmt::Exercise {
            payoff,
            currency_index,
            discount_time,
            half_width,
            basis,
        } => {
            if single_currency_only && *currency_index != 0 {
                return Err(ScriptDomainError::MultiCurrencyUnsupportedInSsa {
                    currency_index: *currency_index,
                });
            }
            if !discount_time.is_finite()
                || *discount_time < 0.0
                || !half_width.is_finite()
                || *half_width < 0.0
            {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "exercise discount_time and half_width must be finite and non-negative".into(),
                ));
            }
            validate_expr_structure(payoff, event_idx, schedule, num_vars, historical)?;
            for b in basis {
                validate_expr_structure(b, event_idx, schedule, num_vars, historical)?;
            }
            Ok(())
        }
        DslStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            validate_cond_structure(cond, event_idx, schedule, num_vars, historical)?;
            for s in then_body.iter().chain(else_body.iter()) {
                validate_stmt_structure(
                    s,
                    event_idx,
                    schedule,
                    num_vars,
                    historical,
                    single_currency_only,
                )?;
            }
            Ok(())
        }
    }
}

fn validate_cond_structure(
    cond: &DslCond,
    event_idx: usize,
    schedule: &[DslEvent],
    num_vars: usize,
    historical: &HistoricalFixings,
) -> Result<(), ScriptDomainError> {
    match cond {
        DslCond::Compare { lhs, rhs, .. } => {
            validate_expr_structure(lhs, event_idx, schedule, num_vars, historical)?;
            validate_expr_structure(rhs, event_idx, schedule, num_vars, historical)
        }
        DslCond::And(a, b) | DslCond::Or(a, b) => {
            validate_cond_structure(a, event_idx, schedule, num_vars, historical)?;
            validate_cond_structure(b, event_idx, schedule, num_vars, historical)
        }
        DslCond::Not(c) => validate_cond_structure(c, event_idx, schedule, num_vars, historical),
    }
}

fn validate_expr_structure(
    expr: &DslExpr,
    event_idx: usize,
    schedule: &[DslEvent],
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
            let observed = historical.get(*asset, *fixing);
            if observed.is_some_and(|x| !x.is_finite()) {
                return Err(ScriptDomainError::InvalidFixingReference {
                    asset: *asset,
                    fixing: *fixing,
                    reason: "historical fixing must be finite".into(),
                });
            }
            if observed.is_none() && *fixing > event_idx {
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
        DslExpr::Hist { asset, time, value } => {
            if !time.is_finite() || !value.is_finite() {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "non-finite historical fixing parameter".into(),
                ));
            }
            if *time > 0.0 {
                let _ = resolve_hist_event_index(schedule, event_idx, *asset, *time)?;
            }
            Ok(())
        }
        DslExpr::Neg(x) | DslExpr::Ln(x) | DslExpr::Exp(x) | DslExpr::Sqrt(x) | DslExpr::Abs(x) => {
            validate_expr_structure(x, event_idx, schedule, num_vars, historical)
        }
        DslExpr::Add(a, b)
        | DslExpr::Sub(a, b)
        | DslExpr::Mul(a, b)
        | DslExpr::Div(a, b)
        | DslExpr::Min(a, b)
        | DslExpr::Max(a, b) => {
            validate_expr_structure(a, event_idx, schedule, num_vars, historical)?;
            validate_expr_structure(b, event_idx, schedule, num_vars, historical)
        }
        DslExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            if !half_width.is_finite() || *half_width < 0.0 {
                return Err(ScriptDomainError::InvalidHalfWidth(*half_width));
            }
            validate_expr_structure(x, event_idx, schedule, num_vars, historical)?;
            validate_expr_structure(threshold, event_idx, schedule, num_vars, historical)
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
            validate_expr_structure(x, event_idx, schedule, num_vars, historical)
        }
        DslExpr::CondExp { expr, basis } => {
            if basis.is_empty() {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "CondExp E(expr | basis...) requires at least one basis expression".into(),
                ));
            }
            validate_expr_structure(expr, event_idx, schedule, num_vars, historical)?;
            for b in basis {
                validate_expr_structure(b, event_idx, schedule, num_vars, historical)?;
            }
            Ok(())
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

// A one-shot evaluation borrows the same program and history that an
// owned compilation would copy. Validate either view before calling a curve.
struct FuzzyProgram<'a> {
    program: &'a ScriptDslProgram,
    historical: &'a HistoricalFixings,
    num_assets: usize,
    num_currencies: usize,
    half_width: f64,
    batch: bool,
}

impl DslEvent {
    /// Check that all cashflows settle at or after their observation, allowing
    /// roundoff of 1e-12 × (1 + |time|). Apply this to traded cashflows.
    /// The low-level evaluator also accepts synthetic discount times.
    pub fn validate_payment_times(&self) -> Result<(), ScriptDomainError> {
        fn check(stmts: &[DslStmt], time: f64, earliest: f64) -> Result<(), ScriptDomainError> {
            for stmt in stmts {
                match stmt {
                    DslStmt::Assign { .. } => {}
                    DslStmt::If {
                        then_body,
                        else_body,
                        ..
                    } => {
                        check(then_body, time, earliest)?;
                        check(else_body, time, earliest)?;
                    }
                    DslStmt::Pay { discount_time, .. }
                    | DslStmt::Autocall { discount_time, .. }
                    | DslStmt::Exercise { discount_time, .. } => {
                        if !discount_time.is_finite() || *discount_time < earliest {
                            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                                "discount_time {discount_time} must be finite and at or after event time {time}"
                            )));
                        }
                    }
                }
            }
            Ok(())
        }

        if !self.time.is_finite() || self.time < 0. {
            return Err(ScriptDomainError::InvalidEvaluationInput(format!(
                "invalid observation time {}",
                self.time
            )));
        }
        let earliest = (self.time - 1e-12 * (1. + self.time)).max(0.);
        check(&self.statements, self.time, earliest)
    }
}

impl ScriptDslProgram {
    fn fuzzy_program<'a>(
        &'a self,
        half_width: f64,
        historical: &'a HistoricalFixings,
    ) -> Result<FuzzyProgram<'a>, ScriptDomainError> {
        if !half_width.is_finite() || half_width < 0. {
            return Err(ScriptDomainError::InvalidHalfWidth(half_width));
        }
        validate_program_structure(self, historical, false)?;
        let req = self.requirements();
        checked_slots::<f64>(self.events.len().saturating_mul(req.assets))?;
        Ok(FuzzyProgram {
            program: self,
            historical,
            num_assets: req.assets,
            num_currencies: checked_slots::<f64>(req.currencies)?,
            half_width,
            batch: req.batch,
        })
    }

    /// Validate a fuzzy payoff without copying the script or its fixing history.
    /// Returns the minimum number of assets and currencies, in that order.
    pub fn validate_fuzzy(
        &self,
        half_width: f64,
        historical: &HistoricalFixings,
    ) -> Result<(usize, usize), ScriptDomainError> {
        let view = self.fuzzy_program(half_width, historical)?;
        Ok((view.num_assets, view.num_currencies))
    }
}

impl CompiledDslProgram {
    fn checked_view(&self) -> Result<FuzzyProgram<'_>, ScriptDomainError> {
        // The schedule, slots and fixing history are publicly mutable.
        let mut view = self
            .program
            .fuzzy_program(self.half_width, &self.historical)?;
        if view.num_assets > self.num_assets || view.num_currencies > self.num_currencies {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "script exceeds the compiled slot layout".into(),
            ));
        }
        view.num_assets = self.num_assets;
        view.num_currencies = self.num_currencies;
        Ok(view)
    }
}

/// Compile and validate a [`ScriptDslProgram`] for generic `<T: Real>` multi-currency
/// fuzzy evaluation.
pub fn compile_dsl_fuzzy(
    prog: &ScriptDslProgram,
    half_width: f64,
    historical: HistoricalFixings,
) -> Result<CompiledDslProgram, ScriptDomainError> {
    let (num_assets, num_currencies) = prog.validate_fuzzy(half_width, &historical)?;
    Ok(CompiledDslProgram {
        program: prog.clone(),
        num_assets,
        num_currencies,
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

#[derive(Copy, Clone)]
enum FuzzyTruth<T> {
    Zero,
    One,
    Fuzzy { yes: T, no: T },
}

impl<T: Real> FuzzyTruth<T> {
    fn negate(self) -> Self {
        match self {
            Self::Zero => Self::One,
            Self::One => Self::Zero,
            Self::Fuzzy { yes, no } => Self::Fuzzy { yes: no, no: yes },
        }
    }

    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Zero, _) | (_, Self::Zero) => Self::Zero,
            (Self::One, c) | (c, Self::One) => c,
            (Self::Fuzzy { yes: a, no: b }, Self::Fuzzy { yes: c, no: d }) => Self::Fuzzy {
                yes: a * c,
                no: b + a * d,
            },
        }
    }
}

#[derive(Clone)]
struct GenericEvalState<T> {
    vars: Vec<T>,
    alive: T,
}

/// Evaluate a fuzzy-compiled multi-currency DSL script over any AD scalar `<T: Real>`
/// (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar<f64>`), using a caller-supplied discount-factor
/// oracle `df_fn(currency_index, discount_time)` returning finite, positive factors.
pub fn evaluate_compiled_dsl_path_with_df<T, F>(
    compiled: &CompiledDslProgram,
    path_spots: &[T],
    fx_spots: &[T],
    df_fn: F,
) -> Result<DslPathEvalResult<T>, ScriptDomainError>
where
    T: Real,
    F: Fn(usize, f64) -> Result<T, ScriptDomainError>,
{
    evaluate_fuzzy_with_df(&compiled.checked_view()?, path_spots, fx_spots, df_fn)
}

// One IF contributes one selected branch's cash. A fuzzy blend still
// returns a single subtotal to its enclosing sequence.
fn payment_count(stmts: &[DslStmt]) -> usize {
    stmts
        .iter()
        .map(|s| match s {
            DslStmt::If {
                then_body,
                else_body,
                ..
            } => payment_count(then_body).max(payment_count(else_body)),
            DslStmt::Assign { .. } => 0,
            _ => 1,
        })
        .sum()
}

struct CashTotals<T> {
    native: Vec<T>,
    reported: Option<T>,
}

// Native balances feed the currency report. For longer multi-currency
// scripts keep a reporting-currency sum before rounding native balances.
struct CashAccumulator<'a, T: Real> {
    native: Vec<T>,
    ordered: Vec<OrderedRiskSum<T>>,
    fx: &'a [T],
    converted: Vec<(ScaledJetCoeff, [T; 2])>,
}

impl<'a, T: Real> CashAccumulator<'a, T> {
    fn new(n: usize, compensate: bool, fx: &'a [T]) -> Result<Self, ScriptDomainError> {
        let mut ordered = Vec::new();
        if compensate {
            ordered.try_reserve_exact(n).map_err(|_| {
                ScriptDomainError::InvalidEvaluationInput("script slot allocation failed".into())
            })?;
            ordered.resize_with(n, OrderedRiskSum::default);
        }
        Ok(Self {
            native: slot_buffer(n, T::zero())?,
            ordered,
            fx,
            converted: Vec::new(),
        })
    }

    fn post(&mut self, c: usize, amount: T) {
        self.record(c, amount);
        if !self.fx.is_empty() {
            self.converted
                .push((ScaledJetCoeff::from_f64(1.), [amount, self.fx[c]]));
        }
    }

    fn record(&mut self, c: usize, amount: T) {
        if let Some(acc) = self.ordered.get_mut(c) {
            // Preserve the finite running-cash guard without recording a second sum.
            self.native[c] = T::from_f64(self.native[c].val() + amount.val());
            acc.add(amount);
        } else {
            self.native[c] += amount;
        }
    }

    fn merge(&mut self, subtotal: CashTotals<T>) {
        if let Some(total) = subtotal.reported {
            self.converted
                .push((ScaledJetCoeff::from_f64(1.), [total, T::one()]));
            for (c, v) in subtotal.native.into_iter().enumerate() {
                self.record(c, v);
            }
        } else {
            for (c, v) in subtotal.native.into_iter().enumerate() {
                self.post(c, v);
            }
        }
    }

    fn finish(mut self) -> Result<CashTotals<T>, ScriptDomainError> {
        for (total, acc) in self.native.iter_mut().zip(self.ordered) {
            if total.val().is_finite() {
                *total = acc.value();
            }
        }
        if self.native.iter().any(|v| !v.all_lanes_finite()) {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "non-finite currency PV during script evaluation".into(),
            ));
        }
        // Conversion can overflow before offsetting foreign amounts meet.
        // Pass the native balances to the enclosing scope if that happens.
        let reported = if self.fx.is_empty() {
            None
        } else {
            TapeScope::rollback_on_err(|| {
                let total = T::sum_products(&self.converted);
                total.all_lanes_finite().then_some(total).ok_or(())
            })
            .ok()
        };
        Ok(CashTotals {
            native: self.native,
            reported,
        })
    }
}
fn evaluate_fuzzy_with_df<T: Real>(
    compiled: &FuzzyProgram<'_>,
    path_spots: &[T],
    fx_spots: &[T],
    df_fn: impl Fn(usize, f64) -> Result<T, ScriptDomainError>,
) -> Result<DslPathEvalResult<T>, ScriptDomainError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let num_events = compiled.program.events.len();
        let num_assets = compiled.num_assets;
        let num_ccy = checked_slots::<T>(compiled.num_currencies)?;
        let required_spots = checked_slots::<T>(num_events.saturating_mul(num_assets))?;
        if compiled.batch {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "Exercise and CondExp require batch LSMC evaluation via eval_amc_cg_aad".into(),
            ));
        }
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

        let checked_df = |ccy, t: f64| {
            let df = df_fn(ccy, t)?;
            if !df.all_lanes_finite() || df.val() <= 0. {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "discount factor must be finite and positive".into(),
                ));
            }
            Ok(df)
        };
        let mut state = GenericEvalState {
            vars: compiled
                .program
                .vars
                .iter()
                .map(|v| T::from_f64(v.initial_value))
                .collect(),
            alive: T::one(),
        };
        let with_fx = num_ccy > 1
            && compiled
                .program
                .events
                .iter()
                .map(|ev| payment_count(&ev.statements))
                .sum::<usize>()
                > 2;
        let fx = if with_fx { fx_spots } else { &[] };
        let mut sums = CashAccumulator::new(num_ccy, num_events > 2, fx)?;

        for (event_idx, ev) in compiled.program.events.iter().enumerate() {
            let block_pv = eval_generic_block(
                &ev.statements,
                event_idx,
                compiled,
                path_spots,
                fx,
                &checked_df,
                &mut state,
            )?;
            sums.merge(block_pv);
        }
        let CashTotals {
            native: per_currency_pv,
            reported,
        } = sums.finish()?;
        let domestic_total = reported.unwrap_or_else(|| {
            let mut total = T::zero();
            for (i, &cash) in per_currency_pv.iter().enumerate() {
                total += cash * fx_spots.get(i).copied().unwrap_or(T::one());
            }
            total
        });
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
    validate_rates(discount_rates, compiled.num_currencies)?;
    evaluate_compiled_dsl_path_with_df(compiled, path_spots, fx_spots, |ccy, dt| {
        Ok(discount_factor_for_ccy(discount_rates, ccy, dt))
    })
}

fn validate_rates<T: Real>(discount_rates: &[T], num_ccy: usize) -> Result<(), ScriptDomainError> {
    checked_slots::<T>(num_ccy)?;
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
    Ok(())
}

/// Borrow and evaluate a [`ScriptDslProgram`] with active-tape rollback on error.
pub fn evaluate_dsl_generic<T: Real>(
    prog: &ScriptDslProgram,
    half_width: f64,
    historical: Option<&HistoricalFixings>,
    path_spots: &[T],
    discount_rates: &[T],
    fx_spots: &[T],
) -> Result<DslPathEvalResult<T>, ScriptDomainError> {
    let empty = HistoricalFixings::default();
    let view = prog.fuzzy_program(half_width, historical.unwrap_or(&empty))?;
    validate_rates(discount_rates, view.num_currencies)?;
    evaluate_fuzzy_with_df(&view, path_spots, fx_spots, |ccy, dt| {
        Ok(discount_factor_for_ccy(discount_rates, ccy, dt))
    })
}

// A convex combination anchored at the nearer endpoint preserves equal
// values exactly, including when their derivatives differ.
fn blend_state<T: Real>(yes: T, no: T, a: T, b: T) -> T {
    let (anchor, offset) = if yes.val() >= 0.5 { (a, -no) } else { (b, yes) };
    anchor + (offset * a - offset * b)
}

fn eval_generic_block<T, F>(
    stmts: &[DslStmt],
    event_idx: usize,
    compiled: &FuzzyProgram<'_>,
    path_spots: &[T],
    fx: &[T],
    df_fn: &F,
    state: &mut GenericEvalState<T>,
) -> Result<CashTotals<T>, ScriptDomainError>
where
    T: Real,
    F: Fn(usize, f64) -> Result<T, ScriptDomainError>,
{
    let num_ccy = compiled.num_currencies;
    let compensate = stmts
        .iter()
        .filter(|s| !matches!(s, DslStmt::Assign { .. }))
        .nth(2)
        .is_some();
    let mut block_pv = CashAccumulator::new(num_ccy, compensate, fx)?;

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
                let df = df_fn(*currency_index, *discount_time)?;
                let contrib = state.alive * amt * df;
                if !contrib.all_lanes_finite() {
                    return Err(ScriptDomainError::InvalidEvaluationInput(
                        "non-finite cashflow contribution".into(),
                    ));
                }
                block_pv.post(*currency_index, contrib);
            }
            DslStmt::Autocall {
                spot_expr,
                barrier,
                half_width,
                redemption,
                discount_time,
            } => {
                let x = eval_generic_expr(spot_expr, event_idx, compiled, path_spots, &state.vars)?;
                let (w_ac, survive) = exercise_pair(x - T::from_f64(*barrier), *half_width);
                let red =
                    eval_generic_expr(redemption, event_idx, compiled, path_spots, &state.vars)?;
                let df = df_fn(0, *discount_time)?;
                let contrib = state.alive * w_ac * red * df;
                if !contrib.all_lanes_finite() {
                    return Err(ScriptDomainError::InvalidEvaluationInput(
                        "non-finite autocall contribution".into(),
                    ));
                }
                block_pv.post(0, contrib);
                state.alive *= survive;
            }
            DslStmt::Exercise { .. } => {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "DslStmt::Exercise requires batch LSMC evaluation via CompiledMultiAssetScript::eval_amc_cg_aad"
                        .into(),
                ));
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => match eval_generic_cond(cond, event_idx, compiled, path_spots, &state.vars)? {
                truth @ (FuzzyTruth::One | FuzzyTruth::Zero) => {
                    let body = if matches!(truth, FuzzyTruth::One) {
                        then_body
                    } else {
                        else_body
                    };
                    let selected = eval_generic_block(
                        body, event_idx, compiled, path_spots, fx, df_fn, state,
                    )?;
                    block_pv.merge(selected);
                }
                FuzzyTruth::Fuzzy { yes, no } => {
                    let mut then_state = state.clone();
                    let mut pv_then = eval_generic_block(
                        then_body,
                        event_idx,
                        compiled,
                        path_spots,
                        fx,
                        df_fn,
                        &mut then_state,
                    )?;

                    let mut else_state = state.clone();
                    let pv_else = eval_generic_block(
                        else_body,
                        event_idx,
                        compiled,
                        path_spots,
                        fx,
                        df_fn,
                        &mut else_state,
                    )?;

                    for i in 0..state.vars.len() {
                        if block_modifies_var(then_body, i) || block_modifies_var(else_body, i) {
                            state.vars[i] =
                                blend_state(yes, no, then_state.vars[i], else_state.vars[i]);
                        }
                    }
                    if block_has_autocall(then_body) || block_has_autocall(else_body) {
                        state.alive = blend_state(yes, no, then_state.alive, else_state.alive);
                    }
                    for (a, b) in pv_then.native.iter_mut().zip(pv_else.native) {
                        *a = blend_state(yes, no, *a, b);
                    }
                    pv_then.reported = pv_then
                        .reported
                        .zip(pv_else.reported)
                        .map(|(a, b)| blend_state(yes, no, a, b));
                    block_pv.merge(pv_then);
                }
            },
        }
    }
    block_pv.finish()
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
        DslStmt::Pay { .. } | DslStmt::Autocall { .. } | DslStmt::Exercise { .. } => false,
    })
}

#[inline]
fn block_has_autocall(stmts: &[DslStmt]) -> bool {
    stmts.iter().any(|st| match st {
        DslStmt::Autocall { .. } | DslStmt::Exercise { .. } => true,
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
    compiled: &FuzzyProgram<'_>,
    path_spots: &[T],
    vars: &[T],
) -> Result<FuzzyTruth<T>, ScriptDomainError> {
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
                    FuzzyTruth::One
                } else {
                    FuzzyTruth::Zero
                });
            }
            if diff.val() <= -hw {
                Ok(FuzzyTruth::Zero)
            } else if diff.val() >= hw {
                Ok(FuzzyTruth::One)
            } else {
                // Both branches participate even if one probability rounds
                // to one. Evaluate its tiny complement from the opposite edge.
                Ok(FuzzyTruth::Fuzzy {
                    yes: smooth_step_c2_real(diff, T::zero(), hw, strict),
                    no: smooth_step_c2_real(-diff, T::zero(), hw, strict),
                })
            }
        }
        DslCond::Not(inner) => {
            Ok(eval_generic_cond(inner, event_idx, compiled, path_spots, vars)?.negate())
        }
        DslCond::And(a, b) | DslCond::Or(a, b) => {
            let lhs = eval_generic_cond(a, event_idx, compiled, path_spots, vars)?;
            let rhs = eval_generic_cond(b, event_idx, compiled, path_spots, vars)?;
            Ok(if matches!(cond, DslCond::And(..)) {
                lhs.and(rhs)
            } else {
                lhs.negate().and(rhs.negate()).negate()
            })
        }
    }
}

fn eval_generic_expr<T: Real>(
    expr: &DslExpr,
    event_idx: usize,
    compiled: &FuzzyProgram<'_>,
    path_spots: &[T],
    vars: &[T],
) -> Result<T, ScriptDomainError> {
    let eval = |e| eval_generic_expr(e, event_idx, compiled, path_spots, vars);
    let spot = |event: usize, asset: usize| path_spots[event * compiled.num_assets + asset];
    let val = match expr {
        DslExpr::Const(v) => T::from_f64(*v),
        DslExpr::Var(idx) => vars[*idx],
        DslExpr::Spot(asset) => spot(event_idx, *asset),
        DslExpr::Fixing { asset, fixing } => {
            if let Some(v) = compiled.historical.get(*asset, *fixing) {
                T::from_f64(v)
            } else {
                spot(*fixing, *asset)
            }
        }
        DslExpr::Hist { asset, time, value } => {
            if *time <= 0.0 {
                T::from_f64(*value)
            } else {
                let hist_idx =
                    resolve_hist_event_index(&compiled.program.events, event_idx, *asset, *time)?;
                spot(hist_idx, *asset)
            }
        }
        DslExpr::Neg(x) => -eval(x)?,
        DslExpr::Ln(x) => {
            let vx = eval(x)?;
            if vx.val() <= 0.0 {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "ln of non-positive value during path evaluation".into(),
                ));
            }
            vx.ln()
        }
        DslExpr::Exp(x) => eval(x)?.exp(),
        DslExpr::Sqrt(x) => {
            let vx = eval(x)?;
            if vx.val() < 0.0 {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "sqrt of negative value during path evaluation".into(),
                ));
            }
            vx.sqrt()
        }
        DslExpr::Abs(x) => eval(x)?.abs(),
        DslExpr::CondExp { .. } => {
            return Err(ScriptDomainError::InvalidEvaluationInput(
                "DslExpr::CondExp requires batch LSMC evaluation via CompiledMultiAssetScript::eval_amc_cg_aad"
                    .into(),
            ));
        }
        DslExpr::Add(a, b) => eval(a)? + eval(b)?,
        DslExpr::Sub(a, b) => eval(a)? - eval(b)?,
        DslExpr::Mul(a, b) => eval(a)? * eval(b)?,
        DslExpr::Div(a, b) => {
            let num = eval(a)?;
            let den = eval(b)?;
            if den.val() == 0.0 {
                return Err(ScriptDomainError::InvalidEvaluationInput(
                    "division by zero during path evaluation".into(),
                ));
            }
            num / den
        }
        DslExpr::Min(a, b) => eval(a)?.min_val(eval(b)?),
        DslExpr::Max(a, b) => eval(a)?.max_val(eval(b)?),
        DslExpr::SmoothStep {
            x,
            threshold,
            half_width,
        } => {
            let vx = eval(x)?;
            let vt = eval(threshold)?;
            smooth_step_c2_real(vx, vt, *half_width, false)
        }
        DslExpr::Barrier {
            x,
            threshold,
            half_width,
        } => {
            let vx = eval(x)?;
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
