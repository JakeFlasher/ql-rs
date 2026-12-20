//! Worst-of basket performance swaps ([`DatedWorstOfBasketSwap`]), strike-resettable
//! European options ([`DatedStrikeResettableOption`]), forward volatility agreements
//! ([`DatedForwardVolatilityAgreement`]), and discrete auto-delta-hedged European option
//! P&L attribution ([`AnalyticAutoDeltaHedgedOptionEngine`]), all generic over `T: Real`.
//!
//! References upstream ORE/QuantExt `worstofbasketswap.{hpp,cpp}`, `strikeresettableoption.hpp`,
//! `forwardvolatilityagreement.hpp`, and `analyticeuropeanengineautodeltahedge.hpp`.

use nalgebra::DMatrix;
use ql_ad::{CONST_IDX, Real, TapeScope, TapeVar};
use ql_instruments::{
    DatedEquityMarket, DatedEquityMarketError, EquityDiscountCurve, EquityVarianceCurve, OptionType,
};
use ql_math::quadrature::{GaussLegendreRule, gauss_legendre};
use ql_math::sample_moments::AntitheticStats;
use ql_math::{MathError, PhiloxRng, bivariate_normal_cdf, probabilist_gauss_hermite};
use ql_mc::{MAX_SOBOL_DIMENSION, SobolGenerator};
use ql_time::{Date, DayCounter};
use thiserror::Error;

const ZERO_VAR_TOL: f64 = 1e-30;
const PSD_EIG_TOL: f64 = 1e-10;
const CHOL_PIVOT_TOL: f64 = 1e-14;
const SENS_ZERO_TOL: f64 = 1e-12;
const Z_CUTOFF: f64 = 9.0;
const MAX_GL_PANEL: f64 = 3.5;

/// Errors returned by worst-of basket swap, strike-resettable option, FVA, and
/// auto-delta-hedged option constructors and pricing engines.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum WorstOfResettableFvaError {
    #[error("invalid contract terms, schedule, or configuration: {0}")]
    InvalidInput(&'static str),
    #[error("invalid or non-PSD correlation matrix: {0}")]
    InvalidCorrelation(&'static str),
    #[error("calendar-variance arbitrage: total variance decreases from start to expiry")]
    CalendarVarianceArbitrage,
    #[error("missing historical spot fixing on {0}")]
    MissingFixing(Date),
    #[error("moving AD parameter at a deterministic zero-variance or singular boundary kink")]
    DeterministicKink,
    #[error("non-finite valuation or sensitivity result")]
    Numerical,
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Quadrature(#[from] MathError),
}

type Result<T> = std::result::Result<T, WorstOfResettableFvaError>;

// =============================================================================
// Shared Validation, Smoothing, Black-76, Spline, and Quadrature Primitives
// =============================================================================

#[inline]
fn inv(m: &'static str) -> WorstOfResettableFvaError {
    WorstOfResettableFvaError::InvalidInput(m)
}
#[inline]
fn req<T: Real>(xs: &[T], ok: fn(f64) -> bool, m: &'static str) -> Result<()> {
    xs.iter()
        .all(|x| x.all_lanes_finite() && ok(x.val()))
        .then_some(())
        .ok_or_else(|| inv(m))
}
#[inline]
fn req_pos<T: Real>(xs: &[T], m: &'static str) -> Result<()> {
    req(xs, |v| v > 0.0, m)
}
#[inline]
fn req_nonneg<T: Real>(xs: &[T], m: &'static str) -> Result<()> {
    req(xs, |v| v >= 0.0, m)
}
#[inline]
fn req_finite<T: Real>(xs: &[T], m: &'static str) -> Result<()> {
    req(xs, |_| true, m)
}
#[inline]
fn check_num<T: Real>(xs: &[T]) -> Result<()> {
    xs.iter()
        .all(|x| x.all_lanes_finite())
        .then_some(())
        .ok_or(WorstOfResettableFvaError::Numerical)
}
#[inline]
fn signed_abs<T: Real>(x: T) -> T {
    if x.val() >= 0.0 { x } else { -x }
}

/// Checks whether `x` has material derivative sensitivity (`> 1e-12 * max(|scale|, 1)`),
/// distinguishing genuine AD kinks from zero-gradient `ArenaTape` graph reachability and
/// floating-point cancellation roundoff on `Dual` / `Dual2`.
fn has_material_sensitivity<T: Real>(x: T, scale: f64) -> bool {
    if !x.all_lanes_finite() {
        return true;
    }
    if !x.has_nonzero_derivative_lanes() {
        return false;
    }
    let tol = SENS_ZERO_TOL * scale.abs().max(1.0);
    if !tol.is_finite() || tol <= 0.0 {
        return true;
    }
    let mut tape_sens: Option<bool> = None;
    let _: std::result::Result<(), ()> = TapeScope::rollback_on_err(|| {
        let len_before = TapeScope::try_with_active(|t| t.len());
        let probe = -x;
        if let Some(len0) = len_before
            && let Some(ans) = TapeScope::try_with_active(|t| {
                if t.len() > len0 {
                    let tv = TapeVar {
                        val: probe.val(),
                        idx: (t.len() - 1) as u32,
                        tape_id: t.tape_id,
                    };
                    let sens = t.try_gradient_from(tv).is_none_or(|adj| {
                        t.ops.iter().enumerate().any(|(i, op)| {
                            op.lhs == CONST_IDX
                                && op.rhs == CONST_IDX
                                && op.w_lhs == 0.0
                                && op.w_rhs == 0.0
                                && {
                                    let g = adj.get(i).abs();
                                    !g.is_finite() || g > tol
                                }
                        })
                    });
                    Some(sens)
                } else {
                    None
                }
            })
            .flatten()
        {
            tape_sens = Some(ans);
        }
        Err(())
    });
    if let Some(ans) = tape_sens {
        return ans;
    }
    let scaled = ((x - T::from_f64(x.val())) * (1.0 / tol)) * f64::MAX;
    !scaled.all_lanes_finite()
}

/// Square root of non-negative variance `v`, rejecting AD perturbations at `v == 0`.
#[inline]
fn safe_sqrt_var<T: Real>(v: T) -> Result<T> {
    if !v.all_lanes_finite() || v.val() < 0.0 {
        return Err(inv("negative or non-finite variance"));
    }
    if v.val() <= ZERO_VAR_TOL {
        return (!has_material_sensitivity(v, 1.0))
            .then_some(T::zero())
            .ok_or(WorstOfResettableFvaError::DeterministicKink);
    }
    Ok(v.sqrt())
}

/// Logistic indicator $\sigma(x / \varepsilon)$ (`eps > 0`) or crisp $\mathbf{1}_{x \ge 0}$ (`eps <= 0`).
#[inline]
fn indicator_ge_zero<T: Real>(x: T, eps: f64) -> T {
    if eps <= 0.0 {
        return T::from_f64((x.val() >= 0.0) as u8 as f64);
    }
    let u = x / eps;
    match u.val() {
        v if v >= 40.0 => T::one(),
        v if v <= -40.0 => T::zero(),
        v if v >= 0.0 => T::one() / (T::one() + (-u).exp()),
        _ => {
            let e = u.exp();
            e / (T::one() + e)
        }
    }
}

/// Smooth softplus $\varepsilon \ln(1 + e^{x/\varepsilon})$ (`eps > 0`) or exact $\max(x, 0)$.
#[inline]
fn smooth_pos_part<T: Real>(x: T, eps: f64) -> T {
    if eps <= 0.0 {
        return x.max_val(T::zero());
    }
    let u = x / eps;
    match u.val() {
        v if v >= 40.0 => x,
        v if v <= -40.0 => T::zero(),
        v if v >= 0.0 => x + (-u).exp().ln_1p() * eps,
        _ => u.exp().ln_1p() * eps,
    }
}

/// Monotonicity-preserving log-sum-exp soft minimum $m - \tau \ln \sum_j e^{-(x_j - m)/\tau} \le m$.
#[inline]
fn soft_min_lse<T: Real>(xs: &[T], temp: f64) -> T {
    let m = xs.iter().copied().skip(1).fold(xs[0], |a, b| a.min_val(b));
    if temp <= 0.0 || xs.len() == 1 {
        return m;
    }
    let mv = m.val();
    let sum = xs
        .iter()
        .copied()
        .filter(|x| x.val() - mv <= 50.0 * temp)
        .fold(T::zero(), |a, x| a + (-(x - m) / temp).exp());
    m - sum.ln() * temp
}

/// Undiscounted Black-76 option (`is_straddle == false`) or straddle (`is_straddle == true`).
#[inline]
fn bs_unit<T: Real>(kind: OptionType, straddle: bool, fwd: T, strike: T, s: T) -> Result<T> {
    if s.val() <= ZERO_VAR_TOL {
        let diff = if straddle || matches!(kind, OptionType::Call) {
            fwd - strike
        } else {
            strike - fwd
        };
        if diff.val().abs() <= 1e-14
            && (has_material_sensitivity(diff, strike.val().abs())
                || has_material_sensitivity(s, 1.0))
        {
            return Err(WorstOfResettableFvaError::DeterministicKink);
        }
        return Ok(if straddle {
            signed_abs(diff)
        } else {
            diff.max_val(T::zero())
        });
    }
    let d1 = ((fwd / strike).ln() + s * s * 0.5) / s;
    let d2 = d1 - s;
    let ge = d1.val() >= 0.0;
    let otm = if ge {
        strike * (-d2).norm_cdf() - fwd * (-d1).norm_cdf()
    } else {
        fwd * d1.norm_cdf() - strike * d2.norm_cdf()
    };
    Ok(if straddle {
        (if ge { fwd - strike } else { strike - fwd }) + otm * 2.0
    } else {
        match (kind, ge) {
            (OptionType::Call, true) => (fwd - strike) + otm,
            (OptionType::Call, false) | (OptionType::Put, true) => otm,
            (OptionType::Put, false) => (strike - fwd) + otm,
        }
    })
}

/// Uniform-grid not-a-knot cubic spline on `[0, u_max]` with constant `f64` knots.
struct NotAKnotSpline<T: Real> {
    u_max: f64,
    h: f64,
    y: Vec<T>,
    m: Vec<T>,
}

impl<T: Real> NotAKnotSpline<T> {
    fn fit(u_max: f64, y: Vec<T>) -> Self {
        let n = y.len();
        debug_assert!(n >= 4 && u_max > 0.0);
        let h = u_max / (n - 1) as f64;
        let inv_h2 = 1.0 / (h * h);
        let mut m = vec![T::zero(); n];
        m[1] = (y[2] - y[1] * 2.0 + y[0]) * inv_h2;
        m[n - 2] = (y[n - 1] - y[n - 2] * 2.0 + y[n - 3]) * inv_h2;
        if n > 4 {
            let k_len = n - 4;
            let (mut cp, mut dp) = (vec![0.0_f64; k_len], vec![T::zero(); k_len]);
            let scale = 6.0 * inv_h2;
            for k in 0..k_len {
                let i = k + 2;
                let mut rhs = (y[i + 1] - y[i] * 2.0 + y[i - 1]) * scale;
                if k == 0 {
                    rhs -= m[1];
                }
                if k + 1 == k_len {
                    rhs -= m[n - 2];
                }
                let denom = if k == 0 { 4.0 } else { 4.0 - cp[k - 1] };
                cp[k] = if k + 1 < k_len { 1.0 / denom } else { 0.0 };
                dp[k] = if k == 0 {
                    rhs / denom
                } else {
                    (rhs - dp[k - 1]) / denom
                };
            }
            m[n - 3] = dp[k_len - 1];
            for k in (0..k_len - 1).rev() {
                m[k + 2] = dp[k] - m[k + 3] * cp[k];
            }
        }
        m[0] = m[1] * 2.0 - m[2];
        m[n - 1] = m[n - 2] * 2.0 - m[n - 3];
        Self { u_max, h, y, m }
    }

    #[inline]
    fn eval_or_tail(&self, u: T, r_to_exp: T, alpha: T, is_min: bool, kind: OptionType) -> T {
        let uv = u.val();
        if uv <= 0.0 {
            return self.y[0];
        }
        if uv >= self.u_max {
            return if is_min && matches!(kind, OptionType::Call) {
                r_to_exp - alpha * (-u).exp()
            } else {
                T::zero()
            };
        }
        let idx = ((uv / self.h).floor() as usize).min(self.y.len() - 2);
        let u0 = idx as f64 * self.h;
        let a = (T::from_f64(u0 + self.h) - u) / self.h;
        let b = (u - T::from_f64(u0)) / self.h;
        a * self.y[idx]
            + b * self.y[idx + 1]
            + ((a * a * a - a) * self.m[idx] + (b * b * b - b) * self.m[idx + 1])
                * (self.h * self.h / 6.0)
    }
}

/// Integrates $\int_a^b f(z)\,\phi(z)\,dz$ via composite Gauss–Legendre panels with AD-active `a, b`.
#[inline]
fn integrate_normal_panels<T: Real>(
    a: T,
    b: T,
    gl: &GaussLegendreRule,
    mut f: impl FnMut(T) -> Result<T>,
) -> Result<T> {
    let span = b.val() - a.val();
    if span <= 1e-15 {
        return Ok(T::zero());
    }
    let panels = ((span / MAX_GL_PANEL).ceil() as usize).max(1);
    let inv_p = 1.0 / panels as f64;
    let total_span = b - a;
    let half_w = total_span * (0.5 * inv_p);
    let mut sum = T::zero();
    for p in 0..panels {
        let mid = a + total_span * ((p as f64 + 0.5) * inv_p);
        let mut psum = T::zero();
        for (&xi, &wi) in gl.nodes().iter().zip(gl.weights()) {
            let z = mid + half_w * xi;
            psum += f(z)? * z.norm_pdf() * wi;
        }
        sum += psum * half_w;
    }
    Ok(sum)
}

/// Validates and computes lower-triangular Cholesky $L$ ($L L^\top = \Sigma$) for PSD correlation $\Sigma$.
fn validate_and_cholesky_corr<T: Real>(corr: &[Vec<T>], d: usize) -> Result<Vec<T>> {
    use WorstOfResettableFvaError::InvalidCorrelation as BadCorr;
    if d == 0 || corr.len() != d || corr.iter().any(|r| r.len() != d) {
        return Err(BadCorr(
            "correlation matrix dimensions must equal asset count d >= 1",
        ));
    }
    let mut primal = DMatrix::<f64>::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            let entry = corr[i][j];
            if !entry.all_lanes_finite() {
                return Err(BadCorr("correlation matrix entries must be finite"));
            }
            let v = entry.val();
            if (i == j && (v - 1.0).abs() > 1e-12)
                || (i != j && (v.abs() > 1.0 + 1e-12 || (v - corr[j][i].val()).abs() > 1e-12))
            {
                return Err(BadCorr(
                    "correlation must be symmetric with unit diagonal in [-1, 1]",
                ));
            }
            primal[(i, j)] = 0.5 * (v + corr[j][i].val());
        }
    }
    let min_eig = primal.symmetric_eigenvalues().min();
    if !min_eig.is_finite() || min_eig < -PSD_EIG_TOL {
        return Err(BadCorr("correlation matrix is not positive semi-definite"));
    }
    let mut l = vec![T::zero(); d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = if i == j {
                corr[i][i]
            } else {
                (corr[i][j] + corr[j][i]) * 0.5
            };
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if s.val() > CHOL_PIVOT_TOL {
                    l[i * d + i] = s.sqrt();
                } else if s.val() >= -PSD_EIG_TOL {
                    if has_material_sensitivity(s, 1.0) {
                        return Err(WorstOfResettableFvaError::DeterministicKink);
                    }
                } else {
                    return Err(BadCorr(
                        "correlation matrix failed PSD Cholesky factorization",
                    ));
                }
            } else if l[j * d + j].val() > CHOL_PIVOT_TOL {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    Ok(l)
}

// =============================================================================
// 1. DatedWorstOfBasketSwap (OREData::WorstOfBasketSwap)
// =============================================================================

/// Single observation / coupon / funding / autocall period of a [`DatedWorstOfBasketSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorstOfSwapObsDate<T: Real = f64> {
    pub observation_date: Date,
    pub payment_date: Date,
    pub accrual_fraction: f64,
    pub coupon_barrier: T,
    pub coupon_rate: T,
    pub autocall_barrier: Option<T>,
    pub floating_spread: T,
    pub floating_rate_override: Option<T>,
}

impl<T: Real> WorstOfSwapObsDate<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        observation_date: Date,
        payment_date: Date,
        accrual_fraction: f64,
        coupon_barrier: T,
        coupon_rate: T,
        autocall_barrier: Option<T>,
        floating_spread: T,
    ) -> Self {
        Self {
            observation_date,
            payment_date,
            accrual_fraction,
            coupon_barrier,
            coupon_rate,
            autocall_barrier,
            floating_spread,
            floating_rate_override: None,
        }
    }

    pub fn with_floating_rate_override(mut self, rate: T) -> Self {
        self.floating_rate_override = Some(rate);
        self
    }
}

/// Knock-in observation style for the maturity downside put of a [`DatedWorstOfBasketSwap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorstOfSwapKnockInStyle {
    #[default]
    None,
    European,
    Bermudan,
}

/// Single equity underlying input for [`WorstOfSwapMarket`].
#[derive(Clone, Debug)]
pub struct WorstOfSwapAsset<T: Real = f64> {
    pub spot: T,
    pub carry_curve: EquityDiscountCurve<T>,
    pub variance_curve: EquityVarianceCurve<T>,
}

/// Multi-asset dated market for [`DatedWorstOfBasketSwap`].
#[derive(Clone, Debug)]
pub struct WorstOfSwapMarket<T: Real = f64> {
    pub as_of: Date,
    pub day_counter: DayCounter,
    pub discount_curve: EquityDiscountCurve<T>,
    pub assets: Vec<WorstOfSwapAsset<T>>,
    pub correlation: Vec<Vec<T>>,
}

impl<T: Real> WorstOfSwapMarket<T> {
    /// Builds a flat-rate, flat-dividend, flat-volatility multi-asset market through `horizon_date`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_flat(
        as_of: Date,
        horizon_date: Date,
        day_counter: DayCounter,
        rate: T,
        spots: &[T],
        div_yields: &[T],
        vols: &[T],
        correlation: Vec<Vec<T>>,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let d = spots.len();
            let t = day_counter.year_fraction(as_of, horizon_date, None, None);
            if d == 0
                || div_yields.len() != d
                || vols.len() != d
                || horizon_date <= as_of
                || !t.is_finite()
                || t <= 0.0
            {
                return Err(inv("invalid flat market dimensions or horizon"));
            }
            req_finite(&[rate], "rate must be finite")?;
            req_pos(spots, "spots must be > 0")?;
            req_finite(div_yields, "dividend yields must be finite")?;
            req_pos(vols, "volatilities must be > 0")?;

            let dc = &day_counter;
            let flat_disc = |y: T| {
                EquityDiscountCurve::from_log_discounts(
                    as_of,
                    dc.clone(),
                    vec![(horizon_date, -y * t)],
                )
            };
            let discount_curve = flat_disc(rate)?;
            let assets = (0..d)
                .map(|j| {
                    Ok(WorstOfSwapAsset {
                        spot: spots[j],
                        carry_curve: flat_disc(div_yields[j])?,
                        variance_curve: EquityVarianceCurve::new(
                            as_of,
                            dc.clone(),
                            vec![(horizon_date, vols[j] * vols[j] * t)],
                        )?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let _ = validate_and_cholesky_corr(&correlation, d)?;
            Ok(Self {
                as_of,
                day_counter,
                discount_curve,
                assets,
                correlation,
            })
        })
    }
}

/// Quasi-Monte Carlo and pathwise-AD smoothing configuration for [`DatedWorstOfBasketSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorstOfSwapMcConfig {
    pub num_paths: usize,
    pub antithetic: bool,
    pub indicator_eps: f64,
    pub smooth_min_temp: f64,
    pub fallback_seed: u64,
}

impl Default for WorstOfSwapMcConfig {
    fn default() -> Self {
        Self {
            num_paths: 4_096,
            antithetic: true,
            indicator_eps: 0.0,
            smooth_min_temp: 0.0,
            fallback_seed: 0x574F_5253_544F_4631,
        }
    }
}

/// Dated multi-asset worst-of performance swap (`OREData::WorstOfBasketSwap`).
///
/// Sign convention: `swap_npv = structured_leg_npv - downside_put_npv - funding_leg_npv`.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedWorstOfBasketSwap<T: Real = f64> {
    pub notional: T,
    pub initial_levels: Vec<T>,
    pub schedule: Vec<WorstOfSwapObsDate<T>>,
    pub memory_coupon: bool,
    pub knock_in_style: WorstOfSwapKnockInStyle,
    pub knock_in_barrier: T,
    pub put_strike: T,
}

/// Valuation decomposition for [`DatedWorstOfBasketSwap`].
#[derive(Clone, Debug, PartialEq)]
pub struct WorstOfBasketSwapValuation<T: Real = f64> {
    pub swap_npv: T,
    pub structured_leg_npv: T,
    pub funding_leg_npv: T,
    pub downside_put_npv: T,
    pub autocall_probabilities: Vec<T>,
    /// Path dispersion diagnostic for a single deterministic Sobol sequence.
    pub std_error: f64,
    pub num_paths: usize,
}

impl<T: Real> DatedWorstOfBasketSwap<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        notional: T,
        initial_levels: Vec<T>,
        schedule: Vec<WorstOfSwapObsDate<T>>,
        memory_coupon: bool,
        knock_in_style: WorstOfSwapKnockInStyle,
        knock_in_barrier: T,
        put_strike: T,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let swap = Self {
                notional,
                initial_levels,
                schedule,
                memory_coupon,
                knock_in_style,
                knock_in_barrier,
                put_strike,
            };
            swap.validate()?;
            Ok(swap)
        })
    }

    pub fn validate(&self) -> Result<()> {
        TapeScope::rollback_on_err(|| {
            req_pos(&[self.notional], "notional must be > 0")?;
            if self.initial_levels.is_empty() || self.schedule.is_empty() {
                return Err(inv("initial_levels and schedule must be non-empty"));
            }
            req_pos(&self.initial_levels, "initial_levels must be > 0")?;
            let ki_req = if matches!(self.knock_in_style, WorstOfSwapKnockInStyle::None) {
                req_nonneg
            } else {
                req_pos
            };
            ki_req(
                &[self.knock_in_barrier, self.put_strike],
                "invalid KI barrier/strike",
            )?;
            let mut prev: Option<(Date, Date)> = None;
            for o in &self.schedule {
                if !o.accrual_fraction.is_finite()
                    || o.accrual_fraction <= 0.0
                    || o.payment_date < o.observation_date
                    || prev.is_some_and(|(po, pp)| o.observation_date <= po || o.payment_date < pp)
                {
                    return Err(inv("invalid observation/payment date or accrual_fraction"));
                }
                req_nonneg(
                    &[o.coupon_barrier, o.coupon_rate],
                    "coupon_barrier/rate >= 0",
                )?;
                req_finite(&[o.floating_spread], "floating_spread must be finite")?;
                if let Some(ko) = o.autocall_barrier {
                    req_pos(&[ko], "autocall_barrier must be > 0")?;
                }
                if let Some(lr) = o.floating_rate_override {
                    req_finite(&[lr], "floating_rate_override must be finite")?;
                }
                prev = Some((o.observation_date, o.payment_date));
            }
            Ok(())
        })
    }

    /// Prices the worst-of basket swap using Cholesky-factored Sobol / antithetic QMC.
    pub fn price_qmc(
        &self,
        market: &WorstOfSwapMarket<T>,
        config: &WorstOfSwapMcConfig,
    ) -> Result<WorstOfBasketSwapValuation<T>> {
        TapeScope::rollback_on_err(|| self.price_qmc_inner(market, config))
    }

    fn price_qmc_inner(
        &self,
        market: &WorstOfSwapMarket<T>,
        config: &WorstOfSwapMcConfig,
    ) -> Result<WorstOfBasketSwapValuation<T>> {
        self.validate()?;
        if config.num_paths == 0
            || !config.indicator_eps.is_finite()
            || config.indicator_eps < 0.0
            || !config.smooth_min_temp.is_finite()
            || config.smooth_min_temp < 0.0
        {
            return Err(inv("invalid WorstOfSwapMcConfig"));
        }
        let (d, m) = (self.initial_levels.len(), self.schedule.len());
        if market.assets.len() != d || self.schedule[0].observation_date <= market.as_of {
            return Err(inv("asset count mismatch or observation date <= as_of"));
        }
        for a in &market.assets {
            req_pos(&[a.spot], "asset spots must be > 0")?;
        }
        let chol = validate_and_cholesky_corr(&market.correlation, d)?;

        let (mut drift, mut sigma) = (vec![T::zero(); m * d], vec![T::zero(); m * d]);
        let (mut df_pay, mut fund_rate) = (Vec::with_capacity(m), Vec::with_capacity(m));
        let mut prev_d = market.as_of;
        for (k, obs) in self.schedule.iter().enumerate() {
            let lr = market
                .discount_curve
                .log_discount_change(prev_d, obs.observation_date)?;
            df_pay.push(
                market
                    .discount_curve
                    .relative_discount(market.as_of, obs.payment_date)?,
            );
            let lk = obs
                .floating_rate_override
                .unwrap_or_else(|| ((-lr).exp() - T::one()) / obs.accrual_fraction);
            fund_rate.push((lk + obs.floating_spread) * obs.accrual_fraction);
            for j in 0..d {
                let lq = market.assets[j]
                    .carry_curve
                    .log_discount_change(prev_d, obs.observation_date)?;
                let var = market.assets[j]
                    .variance_curve
                    .variance_increment(prev_d, obs.observation_date)?;
                sigma[k * d + j] = safe_sqrt_var(var)?;
                drift[k * d + j] = lq - lr - var * 0.5;
            }
            prev_d = obs.observation_date;
        }

        let init_perf: Vec<T> = (0..d)
            .map(|j| market.assets[j].spot / self.initial_levels[j])
            .collect();
        let dim = m * d;
        let mut sobol = (dim <= MAX_SOBOL_DIMENSION)
            .then(|| SobolGenerator::try_new(dim).map_err(|_| inv("Sobol init failed")))
            .transpose()?;
        let philox = PhiloxRng::new(config.fallback_seed);
        let signs: &[f64] = if config.antithetic && config.num_paths > 1 {
            &[1.0, -1.0]
        } else {
            &[1.0]
        };
        let inv_s = 1.0 / signs.len() as f64;
        let n_samples = config.num_paths.div_ceil(signs.len());
        let (mut raw_z, mut perf, mut corr_z) =
            (vec![0.0_f64; dim], vec![T::zero(); d], vec![T::zero(); d]);
        let (mut ac_buf, mut sum_ac) = (vec![T::zero(); m], vec![T::zero(); m]);
        let (mut sum_st, mut sum_fu, mut sum_pu) = (T::zero(), T::zero(), T::zero());
        let mut stats = AntitheticStats::new(config.antithetic);
        let numerical = |_| WorstOfResettableFvaError::Numerical;
        let (eps, temp) = (config.indicator_eps, config.smooth_min_temp);

        let mut eval_path = |z_vec: &[f64], sign: f64, ac_out: &mut [T]| -> (T, T, T) {
            perf.copy_from_slice(&init_perf);
            let (mut alive, mut unpaid, mut ki_surv) = (T::one(), T::zero(), T::one());
            let (mut pv_st, mut pv_fu, mut last_w) = (T::zero(), T::zero(), T::zero());

            for (k, obs) in self.schedule.iter().enumerate() {
                // Asset-major Sobol layout: factor j uses coordinates j*m + k so factor 0 matches
                // single-asset coordinates across d (exact CRN monotonicity and rho->1 identity).
                for i in 0..d {
                    let mut zc = T::zero();
                    for j in 0..=i {
                        zc += chol[i * d + j] * (sign * z_vec[j * m + k]);
                    }
                    corr_z[i] = zc;
                }
                for i in 0..d {
                    perf[i] *= (drift[k * d + i] + sigma[k * d + i] * corr_z[i]).exp();
                }
                let w = soft_min_lse(&perf, temp);
                last_w = w;

                pv_fu += alive * df_pay[k] * fund_rate[k];
                let ind_cpn = indicator_ge_zero(w - obs.coupon_barrier, eps);
                let cpn = if self.memory_coupon {
                    let pool = unpaid + obs.coupon_rate;
                    unpaid = (T::one() - ind_cpn) * pool;
                    alive * ind_cpn * pool
                } else {
                    alive * ind_cpn * obs.coupon_rate
                };
                pv_st += df_pay[k] * cpn;

                if matches!(self.knock_in_style, WorstOfSwapKnockInStyle::Bermudan) {
                    ki_surv *= indicator_ge_zero(w - self.knock_in_barrier, eps);
                }
                if let Some(b_ko) = obs.autocall_barrier {
                    let ind_ko = indicator_ge_zero(w - b_ko, eps);
                    ac_out[k] = alive * ind_ko;
                    alive *= T::one() - ind_ko;
                } else {
                    ac_out[k] = T::zero();
                }
            }
            let ki_hit = match self.knock_in_style {
                WorstOfSwapKnockInStyle::None => return (pv_st, pv_fu, T::zero()),
                WorstOfSwapKnockInStyle::European => {
                    indicator_ge_zero(self.knock_in_barrier - last_w, eps)
                }
                WorstOfSwapKnockInStyle::Bermudan => T::one() - ki_surv,
            };
            (
                pv_st,
                pv_fu,
                df_pay[m - 1] * alive * ki_hit * smooth_pos_part(self.put_strike - last_w, eps),
            )
        };

        for s in 0..n_samples {
            if let Some(sobol_gen) = sobol.as_mut() {
                sobol_gen
                    .try_next_normal_point(&mut raw_z)
                    .map_err(|_| WorstOfResettableFvaError::Numerical)?;
            } else {
                for (ci, chunk) in raw_z.chunks_mut(4).enumerate() {
                    chunk.copy_from_slice(&philox.normal4(s as u64, ci as u32)[..chunk.len()]);
                }
            }
            let (mut st, mut fu, mut pu) = (T::zero(), T::zero(), T::zero());
            // An unpaired final draw retains the same weight as each paired path.
            for &sgn in signs.iter().take(config.num_paths - s * signs.len()) {
                let (a, b, c) = eval_path(&raw_z, sgn, &mut ac_buf);
                stats
                    .push((a.val() - c.val() - b.val()) * self.notional.val())
                    .map_err(numerical)?;
                st += a * inv_s;
                fu += b * inv_s;
                pu += c * inv_s;
                for k in 0..m {
                    sum_ac[k] += ac_buf[k] * inv_s;
                }
            }
            sum_st += st;
            sum_fu += fu;
            sum_pu += pu;
        }

        let inv_n = signs.len() as f64 / config.num_paths as f64;
        let (st, fu, pu) = (
            sum_st * self.notional * inv_n,
            sum_fu * self.notional * inv_n,
            sum_pu * self.notional * inv_n,
        );
        let swap_npv = st - pu - fu;
        let autocall_probabilities: Vec<T> = sum_ac.into_iter().map(|p| p * inv_n).collect();
        let (_, std_error) = stats.finish().map_err(numerical)?;
        check_num(&[swap_npv, st, fu, pu])?;
        check_num(&autocall_probabilities)?;
        Ok(WorstOfBasketSwapValuation {
            swap_npv,
            structured_leg_npv: st,
            funding_leg_npv: fu,
            downside_put_npv: pu,
            autocall_probabilities,
            std_error,
            num_paths: config.num_paths,
        })
    }
}

// =============================================================================
// 2. DatedStrikeResettableOption (OREData::StrikeResettableOption)
// =============================================================================

/// Direction in which discrete strike resets ratchet $K_{\text{eff}}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrikeResetDirection {
    /// Downward ratchet $K_{\text{eff}} = \min(K_0, \min_r \alpha S_{t_r})$ (standard Call reset).
    MinimumStrike,
    /// Upward ratchet $K_{\text{eff}} = \max(K_0, \max_r \alpha S_{t_r})$ (standard Put reset).
    MaximumStrike,
}

/// Quadrature and spline configuration for multi-date [`DatedStrikeResettableOption`] pricing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrikeResetGridConfig {
    pub grid_points: usize,
    pub gl_points: usize,
    pub gh_points: usize,
    pub n_std: f64,
}

impl Default for StrikeResetGridConfig {
    fn default() -> Self {
        Self {
            grid_points: 160,
            gl_points: 24,
            gh_points: 32,
            n_std: 9.0,
        }
    }
}

/// Dated European strike-resettable option (`OREData::StrikeResettableOption`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedStrikeResettableOption<T: Real = f64> {
    pub option_type: OptionType,
    pub reset_direction: StrikeResetDirection,
    pub initial_strike: T,
    pub reset_proportion: T,
    pub reset_dates: Vec<Date>,
    pub expiry_date: Date,
    pub settlement_date: Date,
    pub notional: T,
}

/// Valuation output for [`DatedStrikeResettableOption`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrikeResettableValuation<T: Real = f64> {
    pub price: T,
    pub vanilla_price: T,
    pub reset_premium: T,
    pub effective_initial_strike: T,
}

#[inline]
fn market_log_fwd<T: Real>(m: &DatedEquityMarket<T>, a: Date, b: Date) -> Result<T> {
    Ok(m.carry.log_discount_change(a, b)? - m.risk_free.log_discount_change(a, b)?)
}

/// Undiscounted $\mathbb{E}[\mathbf{1}_{\{S \in [lo, hi]\}} (c_1 S + c_0)]$ for lognormal $S$.
fn lognormal_band_lin<T: Real>(fwd: T, sig: T, lo: Option<T>, hi: Option<T>, c1: T, c0: T) -> T {
    if let (Some(l), Some(h)) = (lo, hi)
        && l.val() >= h.val()
    {
        return T::zero();
    }
    let cdf_band = |shift: T| -> T {
        let (dn, up) = (
            lo.map(|l| ((l / fwd).ln() + shift) / sig),
            hi.map(|h| ((h / fwd).ln() + shift) / sig),
        );
        match (dn, up) {
            (None, None) => T::one(),
            (None, Some(b)) => b.norm_cdf(),
            (Some(a), None) => (-a).norm_cdf(),
            (Some(a), Some(b)) if a.val() + b.val() > 0.0 => (-a).norm_cdf() - (-b).norm_cdf(),
            (Some(a), Some(b)) => b.norm_cdf() - a.norm_cdf(),
        }
    };
    let vh = sig * sig * 0.5;
    c1 * fwd * cdf_band(-vh) + c0 * cdf_band(vh)
}

impl<T: Real> DatedStrikeResettableOption<T> {
    pub fn new(
        option_type: OptionType,
        reset_direction: StrikeResetDirection,
        initial_strike: T,
        reset_proportion: T,
        reset_dates: Vec<Date>,
        expiry_date: Date,
        settlement_date: Date,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let opt = Self {
                option_type,
                reset_direction,
                initial_strike,
                reset_proportion,
                reset_dates,
                expiry_date,
                settlement_date,
                notional: T::one(),
            };
            opt.validate()?;
            Ok(opt)
        })
    }

    pub fn new_call(k0: T, reset_dates: Vec<Date>, expiry: Date, settle: Date) -> Result<Self> {
        let (k, d) = (OptionType::Call, StrikeResetDirection::MinimumStrike);
        Self::new(k, d, k0, T::one(), reset_dates, expiry, settle)
    }

    pub fn new_put(k0: T, reset_dates: Vec<Date>, expiry: Date, settle: Date) -> Result<Self> {
        let (k, d) = (OptionType::Put, StrikeResetDirection::MaximumStrike);
        Self::new(k, d, k0, T::one(), reset_dates, expiry, settle)
    }

    pub fn with_reset_proportion(mut self, reset_proportion: T) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            self.reset_proportion = reset_proportion;
            self.validate().map(|()| self)
        })
    }

    pub fn with_notional(mut self, notional: T) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            self.notional = notional;
            self.validate().map(|()| self)
        })
    }

    pub fn validate(&self) -> Result<()> {
        TapeScope::rollback_on_err(|| {
            req_pos(
                &[self.initial_strike, self.reset_proportion, self.notional],
                "strike/alpha/notional > 0",
            )?;
            if self.reset_dates.is_empty()
                || self.reset_dates.windows(2).any(|w| w[0] >= w[1])
                || *self.reset_dates.last().unwrap() >= self.expiry_date
                || self.settlement_date < self.expiry_date
            {
                return Err(inv("invalid strike-resettable option date ordering"));
            }
            Ok(())
        })
    }

    fn resolve_seasoned(
        &self,
        as_of: Date,
        spot: T,
        hist_in: &[(Date, T)],
    ) -> Result<(T, Vec<Date>)> {
        req_pos(&[spot], "spot must be > 0")?;
        if as_of > self.expiry_date {
            return Err(inv("as_of cannot be after expiry_date"));
        }
        let mut hist = hist_in.to_vec();
        for &(_, v) in &hist {
            req_pos(&[v], "historical fixing > 0")?;
        }
        hist.sort_by_key(|&(d, _)| d);
        if hist.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(inv("duplicate historical fixing date"));
        }
        let (mut k_eff, mut future) = (self.initial_strike, Vec::new());
        for &rd in &self.reset_dates {
            if rd <= as_of {
                let f = hist
                    .binary_search_by_key(&rd, |&(d, _)| d)
                    .ok()
                    .map(|i| hist[i].1);
                let s_fix = if rd < as_of {
                    f.ok_or(WorstOfResettableFvaError::MissingFixing(rd))?
                } else {
                    f.unwrap_or(spot)
                };
                let cand = self.reset_proportion * s_fix;
                k_eff = match self.reset_direction {
                    StrikeResetDirection::MinimumStrike => k_eff.min_val(cand),
                    StrikeResetDirection::MaximumStrike => k_eff.max_val(cand),
                };
            } else {
                future.push(rd);
            }
        }
        Ok((k_eff, future))
    }

    /// Exact closed-form analytical Gray–Whaley / Haug bivariate-normal formula for $m = 1$.
    pub fn price_analytic_single_reset(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
    ) -> Result<StrikeResettableValuation<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let (k0, future) = self.resolve_seasoned(as_of, spot, historical_fixings)?;
            if future.len() != 1 {
                return Err(inv("analytic single-reset requires one future reset date"));
            }
            let (d1, d2) = (future[0], self.expiry_date);
            let df_pay = market
                .risk_free
                .relative_discount(as_of, self.settlement_date)?;
            let (r1, r12) = (
                market_log_fwd(market, as_of, d1)?.exp(),
                market_log_fwd(market, d1, d2)?.exp(),
            );
            let r2 = r1 * r12;
            let (v1, v12) = (
                market.variance.variance_increment(as_of, d1)?,
                market.variance.variance_increment(d1, d2)?,
            );
            let v2 = v1 + v12;
            let (sig1, sig12, sig2) = (safe_sqrt_var(v1)?, safe_sqrt_var(v12)?, safe_sqrt_var(v2)?);
            let alpha = self.reset_proportion;
            let vanilla_price =
                df_pay * bs_unit(self.option_type, false, spot * r2, k0, sig2)? * self.notional;
            let undiscounted = if v1.val() <= ZERO_VAR_TOL {
                let s1 = spot * r1;
                let k_eff = match self.reset_direction {
                    StrikeResetDirection::MinimumStrike => k0.min_val(alpha * s1),
                    StrikeResetDirection::MaximumStrike => k0.max_val(alpha * s1),
                };
                bs_unit(self.option_type, false, s1 * r12, k_eff, sig12)?
            } else if v12.val() <= ZERO_VAR_TOL {
                let (k_star, k_ex) = (k0 / alpha, k0 / r12);
                let a1 = ((spot * r1 / k_star).ln() + v1 * 0.5) / sig1;
                let (c1, c0) = match self.option_type {
                    OptionType::Call => (r12, -k0),
                    OptionType::Put => (-r12, k0),
                };
                let (lo, hi) = match (self.option_type, self.reset_direction) {
                    (OptionType::Call, StrikeResetDirection::MinimumStrike) => {
                        (Some(k_star.max_val(k_ex)), None)
                    }
                    (OptionType::Put, StrikeResetDirection::MaximumStrike) => {
                        (None, Some(k_star.min_val(k_ex)))
                    }
                    (OptionType::Call, StrikeResetDirection::MaximumStrike) => {
                        (Some(k_ex), Some(k_star))
                    }
                    (OptionType::Put, StrikeResetDirection::MinimumStrike) => {
                        (Some(k_star), Some(k_ex))
                    }
                };
                let prob = match self.reset_direction {
                    StrikeResetDirection::MinimumStrike => (-a1).norm_cdf(),
                    StrikeResetDirection::MaximumStrike => a1.norm_cdf(),
                };
                lognormal_band_lin(spot * r1, sig1, lo, hi, c1, c0)
                    + spot * r1 * prob * bs_unit(self.option_type, false, r12, alpha, T::zero())?
            } else {
                let rho = sig1 / sig2;
                let a1 = ((spot * r1 / (k0 / alpha)).ln() + v1 * 0.5) / sig1;
                let (a2, b1) = (a1 - sig1, ((spot * r2 / k0).ln() + v2 * 0.5) / sig2);
                let b2 = b1 - sig2;
                let fwd_opt = bs_unit(self.option_type, false, r12, alpha, sig12)?;
                let sc = if matches!(self.option_type, OptionType::Call) {
                    1.0
                } else {
                    -1.0
                };
                let sd = if matches!(self.reset_direction, StrikeResetDirection::MinimumStrike) {
                    1.0
                } else {
                    -1.0
                };
                (spot * r2 * bivariate_normal_cdf(a1 * sd, b1 * sc, rho * (sd * sc))
                    - k0 * bivariate_normal_cdf(a2 * sd, b2 * sc, rho * (sd * sc)))
                    * sc
                    + spot * r1 * (-a1 * sd).norm_cdf() * fwd_opt
            };
            let price = df_pay * undiscounted * self.notional;
            let reset_premium = price - vanilla_price;
            check_num(&[price, vanilla_price, reset_premium, k0])?;
            Ok(StrikeResettableValuation {
                price,
                vanilla_price,
                reset_premium,
                effective_initial_strike: k0,
            })
        })
    }

    /// Multi-date ($m \ge 1$) 1D homogeneity-reduced Markov spline + quadrature pricer.
    pub fn price_markov_quadrature(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
        config: &StrikeResetGridConfig,
    ) -> Result<StrikeResettableValuation<T>> {
        TapeScope::rollback_on_err(|| {
            self.price_markov_quadrature_inner(as_of, spot, historical_fixings, market, config)
        })
    }

    fn price_markov_quadrature_inner(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
        config: &StrikeResetGridConfig,
    ) -> Result<StrikeResettableValuation<T>> {
        self.validate()?;
        if config.grid_points < 16
            || config.gl_points < 8
            || config.gh_points < 8
            || !config.n_std.is_finite()
            || config.n_std < 4.0
        {
            return Err(inv("invalid StrikeResetGridConfig"));
        }
        let (k0, future) = self.resolve_seasoned(as_of, spot, historical_fixings)?;
        let df_pay = market
            .risk_free
            .relative_discount(as_of, self.settlement_date)?;
        let r_tot = market_log_fwd(market, as_of, self.expiry_date)?.exp();
        let sig_tot = safe_sqrt_var(
            market
                .variance
                .variance_increment(as_of, self.expiry_date)?,
        )?;
        let vanilla_price =
            df_pay * bs_unit(self.option_type, false, spot * r_tot, k0, sig_tot)? * self.notional;

        if future.is_empty() {
            check_num(&[vanilla_price, k0])?;
            return Ok(StrikeResettableValuation {
                price: vanilla_price,
                vanilla_price,
                reset_premium: T::zero(),
                effective_initial_strike: k0,
            });
        }

        let m = future.len();
        let mut dates = Vec::with_capacity(m + 2);
        dates.push(as_of);
        dates.extend_from_slice(&future);
        dates.push(self.expiry_date);

        let mut steps = Vec::with_capacity(m + 1);
        for r in 0..=m {
            let lr = market_log_fwd(market, dates[r], dates[r + 1])?;
            let v = market.variance.variance_increment(dates[r], dates[r + 1])?;
            steps.push((lr.exp(), lr + v * 0.5, safe_sqrt_var(v)?));
        }
        let mut r_to_exp = vec![T::one(); m + 1];
        r_to_exp[m] = steps[m].0;
        for r in (0..m).rev() {
            r_to_exp[r] = steps[r].0 * r_to_exp[r + 1];
        }

        let alpha = self.reset_proportion;
        let gl = gauss_legendre(config.gl_points);
        let gh = probabilist_gauss_hermite(config.gh_points)?;
        let gh_cut =
            Z_CUTOFF.max(gh.nodes().iter().map(|z| z.abs()).fold(0.0_f64, f64::max) + 0.25);
        let is_min = matches!(self.reset_direction, StrikeResetDirection::MinimumStrike);
        let sgn = if is_min { 1.0 } else { -1.0 };
        let use_put_excess = !is_min && matches!(self.option_type, OptionType::Put);

        let eval_term = |u: T| -> Result<T> {
            let (kind, k_rat) = if use_put_excess {
                (OptionType::Call, alpha * u.exp())
            } else {
                (self.option_type, alpha * (-u * sgn).exp())
            };
            bs_unit(kind, false, steps[m].0, k_rat, steps[m].2)
        };

        let raw_umax =
            (r_tot.val() / alpha.val()).ln().abs() + config.n_std * sig_tot.val().max(0.15) + 2.5;
        let u_max = (raw_umax * 2.0).ceil() * 0.5;
        let (n_grid, h_grid) = (config.grid_points, u_max / (config.grid_points - 1) as f64);

        let step_back =
            |r: usize, u: T, next_0: T, eval_next: &dyn Fn(T) -> Result<T>| -> Result<T> {
                let (rr, mu_eff, sig) = (steps[r].0, steps[r].1 * sgn, steps[r].2);
                if sig.val() <= ZERO_VAR_TOL {
                    let u_n = u + mu_eff;
                    if use_put_excess {
                        let g_n = if u_n.val() <= 0.0 {
                            next_0 + alpha - r_to_exp[r + 1]
                        } else {
                            eval_next(u_n)? + alpha * u_n.exp() - r_to_exp[r + 1]
                        };
                        return Ok(rr * g_n - (alpha * u.exp() - r_to_exp[r]));
                    }
                    return Ok(rr
                        * if u_n.val() <= 0.0 {
                            next_0
                        } else {
                            eval_next(u_n)?
                        });
                }
                let w_star = -(u + mu_eff) / sig;
                let wsv = w_star.val();
                let term_zero = r == m - 1 && steps[m].2.val() <= ZERO_VAR_TOL;
                let smooth_int = if wsv >= Z_CUTOFF {
                    T::zero()
                } else if wsv <= -gh_cut && !term_zero {
                    let mut acc = T::zero();
                    for (&wn, &ww) in gh.nodes().iter().zip(gh.weights()) {
                        acc += eval_next(u + mu_eff + sig * wn)? * ww;
                    }
                    acc
                } else {
                    let lo_w = if wsv < -Z_CUTOFF {
                        T::from_f64(-Z_CUTOFF)
                    } else {
                        w_star
                    };
                    let hi_w = T::from_f64(Z_CUTOFF);
                    let mut f_w = |w: T| eval_next(u + mu_eff + sig * w);
                    if term_zero {
                        let wk = ((alpha / steps[m].0).ln() * sgn - u - mu_eff) / sig;
                        if wk.val() > lo_w.val() + 1e-12 && wk.val() < hi_w.val() - 1e-12 {
                            integrate_normal_panels(lo_w, wk, &gl, &mut f_w)?
                                + integrate_normal_panels(wk, hi_w, &gl, &mut f_w)?
                        } else {
                            integrate_normal_panels(lo_w, hi_w, &gl, f_w)?
                        }
                    } else {
                        integrate_normal_panels(lo_w, hi_w, &gl, f_w)?
                    }
                };
                if use_put_excess {
                    let g_n0 = next_0 + alpha - r_to_exp[r + 1];
                    Ok(rr * (g_n0 * w_star.norm_cdf() + smooth_int)
                        - alpha * u.exp() * (w_star - sig).norm_cdf()
                        + r_to_exp[r] * w_star.norm_cdf())
                } else {
                    Ok(rr * (next_0 * w_star.norm_cdf() + smooth_int))
                }
            };

        let u0 = if is_min {
            (alpha * spot / k0).ln()
        } else {
            (k0 / (alpha * spot)).ln()
        };
        let term_0 = eval_term(T::zero())?;
        let reduced_0 = if m == 1 {
            step_back(0, u0, term_0, &eval_term)?
        } else {
            let fit_grid =
                |r: usize, n0: T, f: &dyn Fn(T) -> Result<T>| -> Result<NotAKnotSpline<T>> {
                    let ys: Result<Vec<T>> = (0..n_grid)
                        .map(|i| step_back(r, T::from_f64(i as f64 * h_grid), n0, f))
                        .collect();
                    Ok(NotAKnotSpline::fit(u_max, ys?))
                };
            let mut spline = fit_grid(m - 1, term_0, &eval_term)?;
            for r in (1..m - 1).rev() {
                let (nr, n0) = (r_to_exp[r + 1], spline.y[0]);
                let f = |u_a: T| Ok(spline.eval_or_tail(u_a, nr, alpha, is_min, self.option_type));
                spline = fit_grid(r, n0, &f)?;
            }
            let (nr, n0) = (r_to_exp[1], spline.y[0]);
            let f = |u_a: T| Ok(spline.eval_or_tail(u_a, nr, alpha, is_min, self.option_type));
            step_back(0, u0, n0, &f)?
        };

        let undisc = if use_put_excess {
            reduced_0 + k0 / spot - r_tot
        } else {
            reduced_0
        };
        let price = df_pay * spot * undisc * self.notional;
        let reset_premium = price - vanilla_price;
        check_num(&[price, vanilla_price, reset_premium, k0])?;
        Ok(StrikeResettableValuation {
            price,
            vanilla_price,
            reset_premium,
            effective_initial_strike: k0,
        })
    }

    /// Dispatches to closed-form for $m = 1$ (vanilla for $m = 0$) and Markov spline for $m \ge 2$.
    pub fn price(
        &self,
        as_of: Date,
        spot: T,
        historical_fixings: &[(Date, T)],
        market: &DatedEquityMarket<T>,
        config: &StrikeResetGridConfig,
    ) -> Result<StrikeResettableValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let (_, future) = self.resolve_seasoned(as_of, spot, historical_fixings)?;
            if future.len() == 1 {
                self.price_analytic_single_reset(as_of, spot, historical_fixings, market)
            } else {
                self.price_markov_quadrature_inner(as_of, spot, historical_fixings, market, config)
            }
        })
    }
}

// =============================================================================
// 3. DatedForwardVolatilityAgreement (OREData::ForwardVolatilityAgreement)
// =============================================================================

/// Long or short side of a [`DatedForwardVolatilityAgreement`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FvaPosition {
    #[default]
    Long,
    Short,
}

impl FvaPosition {
    #[inline]
    pub fn sign(self) -> f64 {
        if matches!(self, Self::Long) {
            1.0
        } else {
            -1.0
        }
    }
}

/// Strike determination convention at forward start $t_1$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FvaStrikeBasis {
    /// $K = m \cdot F(t_1, t_2)$.
    #[default]
    Forward,
    /// $K = m \cdot S_{t_1}$.
    Spot,
}

/// Settlement payoff style of a [`DatedForwardVolatilityAgreement`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FvaPayoffStyle {
    /// Discounted BS forward straddle value at $\sigma_{\text{fwd}}$ minus contracted straddle at $K_\sigma$.
    #[default]
    ForwardStraddlePriceDiff,
    /// Linear forward vol difference $(\sigma_{\text{fwd,fair}} - K_\sigma) N_{\text{vega}}$ with optional convexity adjustment.
    ForwardVolDiff,
}

/// Volatility term-structure input for [`FvaMarket`].
#[derive(Clone, Copy, Debug)]
pub enum FvaVolInput<'a, T: Real = f64> {
    SpotVols { vol_start: T, vol_expiry: T },
    TotalVariances { var_start: T, var_expiry: T },
    VarianceCurve(&'a EquityVarianceCurve<T>),
}

/// Market inputs for pricing [`DatedForwardVolatilityAgreement`].
#[derive(Clone, Debug)]
pub struct FvaMarket<'a, T: Real = f64> {
    pub as_of: Date,
    pub day_counter: DayCounter,
    pub spot: T,
    pub discount_curve: &'a EquityDiscountCurve<T>,
    pub carry_curve: &'a EquityDiscountCurve<T>,
    pub vol_input: FvaVolInput<'a, T>,
}

/// Dated Forward Volatility Agreement (`OREData::ForwardVolatilityAgreement`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedForwardVolatilityAgreement<T: Real = f64> {
    pub position: FvaPosition,
    pub payoff_style: FvaPayoffStyle,
    pub strike_basis: FvaStrikeBasis,
    pub start_date: Date,
    pub expiry_date: Date,
    pub settlement_date: Date,
    pub strike_moneyness: T,
    pub strike_vol: T,
    pub notional: T,
    pub convexity_vol_of_vol: T,
}

/// Valuation result for [`DatedForwardVolatilityAgreement`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FvaValuation<T: Real = f64> {
    pub npv: T,
    pub fair_forward_vol: T,
    pub unadjusted_forward_vol: T,
    pub fair_straddle_premium: T,
    pub contracted_straddle_premium: T,
    pub discount_factor: T,
}

impl<T: Real> DatedForwardVolatilityAgreement<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        position: FvaPosition,
        payoff_style: FvaPayoffStyle,
        strike_basis: FvaStrikeBasis,
        start_date: Date,
        expiry_date: Date,
        settlement_date: Date,
        strike_moneyness: T,
        strike_vol: T,
        notional: T,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let fva = Self {
                position,
                payoff_style,
                strike_basis,
                start_date,
                expiry_date,
                settlement_date,
                strike_moneyness,
                strike_vol,
                notional,
                convexity_vol_of_vol: T::zero(),
            };
            fva.validate()?;
            Ok(fva)
        })
    }

    pub fn with_convexity_vol_of_vol(mut self, vol_of_vol: T) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            self.convexity_vol_of_vol = vol_of_vol;
            self.validate().map(|()| self)
        })
    }

    pub fn validate(&self) -> Result<()> {
        TapeScope::rollback_on_err(|| {
            req_pos(
                &[self.strike_moneyness, self.strike_vol, self.notional],
                "moneyness/strike_vol/notional > 0",
            )?;
            req_nonneg(&[self.convexity_vol_of_vol], "convexity_vol_of_vol >= 0")?;
            if self.expiry_date <= self.start_date || self.settlement_date < self.start_date {
                return Err(inv("invalid FVA start/expiry/settlement date ordering"));
            }
            Ok(())
        })
    }

    /// Evaluates the FVA, returning NPV, `fair_forward_vol`, and `fair_straddle_premium`.
    pub fn price(&self, market: &FvaMarket<'_, T>) -> Result<FvaValuation<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            req_pos(&[market.spot], "FVA spot must be > 0")?;
            if self.start_date <= market.as_of {
                return Err(inv("start_date must be strictly after as_of"));
            }
            let dc = &market.day_counter;
            let (t1, t2) = (
                dc.year_fraction(market.as_of, self.start_date, None, None),
                dc.year_fraction(market.as_of, self.expiry_date, None, None),
            );
            if !t1.is_finite() || !t2.is_finite() || t1 <= 0.0 || t2 <= t1 {
                return Err(inv("invalid FVA year fractions (require 0 < t1 < t2)"));
            }
            let tau = t2 - t1;
            let (w1, w2) = match market.vol_input {
                FvaVolInput::SpotVols {
                    vol_start,
                    vol_expiry,
                } => {
                    req_nonneg(&[vol_start, vol_expiry], "spot vols >= 0")?;
                    (vol_start * vol_start * t1, vol_expiry * vol_expiry * t2)
                }
                FvaVolInput::TotalVariances {
                    var_start,
                    var_expiry,
                } => {
                    req_nonneg(&[var_start, var_expiry], "total variances >= 0")?;
                    (var_start, var_expiry)
                }
                FvaVolInput::VarianceCurve(vc) => (
                    vc.variance_increment(market.as_of, self.start_date)?,
                    vc.variance_increment(market.as_of, self.expiry_date)?,
                ),
            };
            let w_fwd = w2 - w1;
            if !w_fwd.all_lanes_finite() {
                return Err(WorstOfResettableFvaError::Numerical);
            }
            if w_fwd.val() < 0.0 {
                return Err(WorstOfResettableFvaError::CalendarVarianceArbitrage);
            }
            let unadjusted_forward_vol = safe_sqrt_var(w_fwd / tau)?;
            let xi = self.convexity_vol_of_vol;
            let fair_forward_vol = if matches!(self.payoff_style, FvaPayoffStyle::ForwardVolDiff)
                && (xi.val() > 0.0 || xi.has_nonzero_derivative_lanes())
            {
                unadjusted_forward_vol * (-xi * xi * (t1 * 0.125)).exp()
            } else {
                unadjusted_forward_vol
            };

            let (dc_r, dc_q) = (market.discount_curve, market.carry_curve);
            let df_settle = dc_r.relative_discount(market.as_of, self.settlement_date)?;
            let df_q1 = dc_q.relative_discount(market.as_of, self.start_date)?;
            let df_r12 = dc_r.relative_discount(self.start_date, self.expiry_date)?;
            let df_q12 = dc_q.relative_discount(self.start_date, self.expiry_date)?;
            let post_df = if self.settlement_date > self.expiry_date {
                dc_r.relative_discount(self.expiry_date, self.settlement_date)?
            } else if self.settlement_date > self.start_date
                && self.settlement_date < self.expiry_date
            {
                dc_r.relative_discount(self.start_date, self.settlement_date)?
            } else {
                T::one()
            };
            let base = self.notional * market.spot * df_q1 * post_df;
            let (scale, unit_fwd) = match self.strike_basis {
                FvaStrikeBasis::Forward => (base * df_q12, T::one()),
                FvaStrikeBasis::Spot => (base * df_r12, df_q12 / df_r12),
            };
            let sqrt_tau = tau.sqrt();
            let fair_straddle_premium = scale
                * bs_unit(
                    OptionType::Call,
                    true,
                    unit_fwd,
                    self.strike_moneyness,
                    fair_forward_vol * sqrt_tau,
                )?;
            let contracted_straddle_premium = scale
                * bs_unit(
                    OptionType::Call,
                    true,
                    unit_fwd,
                    self.strike_moneyness,
                    self.strike_vol * sqrt_tau,
                )?;
            let sign = self.position.sign();
            let npv = match self.payoff_style {
                FvaPayoffStyle::ForwardStraddlePriceDiff => {
                    (fair_straddle_premium - contracted_straddle_premium) * sign
                }
                FvaPayoffStyle::ForwardVolDiff => {
                    df_settle * self.notional * (fair_forward_vol - self.strike_vol) * sign
                }
            };
            check_num(&[
                npv,
                fair_forward_vol,
                unadjusted_forward_vol,
                fair_straddle_premium,
                contracted_straddle_premium,
                df_settle,
            ])?;
            Ok(FvaValuation {
                npv,
                fair_forward_vol,
                unadjusted_forward_vol,
                fair_straddle_premium,
                contracted_straddle_premium,
                discount_factor: df_settle,
            })
        })
    }
}

// =============================================================================
// 4. AnalyticAutoDeltaHedgedOptionEngine (QuantExt AutoDeltaHedge)
// =============================================================================

/// Long or short option side for [`AnalyticAutoDeltaHedgedOptionEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoDeltaHedgePosition {
    #[default]
    Long,
    Short,
}

impl AutoDeltaHedgePosition {
    #[inline]
    pub fn sign(self) -> f64 {
        if matches!(self, Self::Long) {
            1.0
        } else {
            -1.0
        }
    }
}

/// Per-rebalance-step state and P&L attribution along a realized spot path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoDeltaHedgeStep<T: Real = f64> {
    pub time: f64,
    pub spot: T,
    pub option_value: T,
    pub delta: T,
    pub gamma: T,
    pub cash_account: T,
    pub rebalance_trade: T,
    pub transaction_cost: T,
    pub step_pnl: T,
    pub gamma_theta_attribution: T,
}

/// Complete pathwise P&L and attribution report returned by [`AnalyticAutoDeltaHedgedOptionEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct AutoDeltaHedgedReport<T: Real = f64> {
    pub initial_option_value: T,
    pub terminal_payoff: T,
    pub terminal_pnl: T,
    pub discounted_pnl: T,
    pub gamma_theta_attribution_terminal: T,
    pub total_transaction_costs_terminal: T,
    pub hedging_residual_terminal: T,
    pub expected_pnl_terminal: Option<T>,
    pub steps: Vec<AutoDeltaHedgeStep<T>>,
}

/// Discrete auto-delta-hedged European call/put engine (`QuantExt::AnalyticEuropeanEngineAutoDeltaHedge`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticAutoDeltaHedgedOptionEngine<T: Real = f64> {
    pub option_type: OptionType,
    pub position: AutoDeltaHedgePosition,
    pub strike: T,
    pub maturity: f64,
    pub rate: T,
    pub div_yield: T,
    pub hedge_vol: T,
    pub transaction_cost_rate: T,
    pub notional: T,
}

impl<T: Real> AnalyticAutoDeltaHedgedOptionEngine<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        option_type: OptionType,
        position: AutoDeltaHedgePosition,
        strike: T,
        maturity: f64,
        rate: T,
        div_yield: T,
        hedge_vol: T,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let eng = Self {
                option_type,
                position,
                strike,
                maturity,
                rate,
                div_yield,
                hedge_vol,
                transaction_cost_rate: T::zero(),
                notional: T::one(),
            };
            eng.validate()?;
            Ok(eng)
        })
    }

    pub fn with_transaction_cost_rate(mut self, kappa: T) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            self.transaction_cost_rate = kappa;
            self.validate().map(|()| self)
        })
    }

    pub fn with_notional(mut self, notional: T) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            self.notional = notional;
            self.validate().map(|()| self)
        })
    }

    pub fn validate(&self) -> Result<()> {
        TapeScope::rollback_on_err(|| {
            if !self.maturity.is_finite() || self.maturity <= 0.0 {
                return Err(inv("maturity must be finite and > 0"));
            }
            req_pos(
                &[self.strike, self.hedge_vol, self.notional],
                "strike/hedge_vol/notional > 0",
            )?;
            req_finite(
                &[self.rate, self.div_yield],
                "rate and div_yield must be finite",
            )?;
            req_nonneg(&[self.transaction_cost_rate], "transaction_cost_rate >= 0")
        })
    }

    fn bs_value_delta_gamma(&self, time: f64, spot: T, vol: T) -> Result<(T, T, T)> {
        let tau = self.maturity - time;
        if tau <= 1e-15 {
            let diff = spot - self.strike;
            if diff.val().abs() <= 1e-14 && has_material_sensitivity(diff, self.strike.val().abs())
            {
                return Err(WorstOfResettableFvaError::DeterministicKink);
            }
            let payoff = match self.option_type {
                OptionType::Call => diff.max_val(T::zero()),
                OptionType::Put => (-diff).max_val(T::zero()),
            };
            return Ok((payoff, T::zero(), T::zero()));
        }
        let s = vol * tau.sqrt();
        let (df_r, df_q) = ((-self.rate * tau).exp(), (-self.div_yield * tau).exp());
        let price = df_r
            * bs_unit(
                self.option_type,
                false,
                spot * (df_q / df_r),
                self.strike,
                s,
            )?;
        let d1 =
            ((spot / self.strike).ln() + (self.rate - self.div_yield + vol * vol * 0.5) * tau) / s;
        let delta = match self.option_type {
            OptionType::Call => df_q * d1.norm_cdf(),
            OptionType::Put => -df_q * (-d1).norm_cdf(),
        };
        Ok((price, delta, df_q * d1.norm_pdf() / (spot * s)))
    }

    /// Exact analytical $\mathbb{Q}$-expected terminal P&L at $T$ (with $\kappa = 0$).
    pub fn expected_terminal_pnl(&self, spot_0: T, realized_vol: T) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            let out = self.expected_discounted_pnl(spot_0, realized_vol)?
                * (self.rate * self.maturity).exp();
            check_num(&[out])?;
            Ok(out)
        })
    }

    /// Exact analytical $\mathbb{Q}$-expected discounted P&L at $t = 0$ (with $\kappa = 0$).
    pub fn expected_discounted_pnl(&self, spot_0: T, realized_vol: T) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            req_pos(
                &[spot_0, realized_vol],
                "spot_0 and realized_vol must be > 0",
            )?;
            let (v_r, _, _) = self.bs_value_delta_gamma(0.0, spot_0, realized_vol)?;
            let (v_h, _, _) = self.bs_value_delta_gamma(0.0, spot_0, self.hedge_vol)?;
            let out = (v_r - v_h) * self.notional * self.position.sign();
            check_num(&[out])?;
            Ok(out)
        })
    }

    /// Evaluates exact discrete self-financing delta-hedged P&L and gamma-theta-variance
    /// attribution along realized spot path `path = &[(t_k, S_{t_k})]` ($0 \le t_0 < \dots < t_N = T$).
    pub fn evaluate_path(
        &self,
        path: &[(f64, T)],
        realized_vol: Option<T>,
    ) -> Result<AutoDeltaHedgedReport<T>> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if path.len() < 2 {
                return Err(inv("realized spot path must contain at least 2 points"));
            }
            let (t0, tn) = (path[0].0, path[path.len() - 1].0);
            if !t0.is_finite()
                || t0 < 0.0
                || (tn - self.maturity).abs() > 1e-12
                || path[path.len() - 2].0 >= self.maturity
                || path
                    .windows(2)
                    .any(|w| !w[0].0.is_finite() || !w[1].0.is_finite() || w[1].0 <= w[0].0)
            {
                return Err(inv(
                    "path times must strictly increase from t_0 >= 0 to maturity",
                ));
            }
            for &(_, s) in path {
                req_pos(&[s], "path spots > 0")?;
            }
            if let Some(rv) = realized_vol {
                req_pos(&[rv], "realized_vol > 0")?;
            }

            let (n_steps, sign) = (path.len() - 1, self.position.sign());
            let scale = self.notional * sign;
            let has_tc = self.transaction_cost_rate.val() > 0.0
                || self.transaction_cost_rate.has_nonzero_derivative_lanes();

            let (v0, mut prev_delta, mut prev_gamma) =
                self.bs_value_delta_gamma(t0, path[0].1, self.hedge_vol)?;
            let (mut prev_v, mut prev_s, mut prev_t) = (v0, path[0].1, t0);
            let mut cash_unit = prev_delta * prev_s - v0;

            let mut steps = Vec::with_capacity(path.len());
            let mut push_step =
                |time, spot, option_value, delta, gamma, cash, trade, tc, pnl, gt| {
                    steps.push(AutoDeltaHedgeStep {
                        time,
                        spot,
                        option_value,
                        delta,
                        gamma,
                        cash_account: cash * sign,
                        rebalance_trade: trade * sign,
                        transaction_cost: tc,
                        step_pnl: pnl,
                        gamma_theta_attribution: gt,
                    });
                };
            push_step(
                t0,
                prev_s,
                v0,
                prev_delta,
                prev_gamma,
                cash_unit,
                prev_delta,
                T::zero(),
                T::zero(),
                T::zero(),
            );

            let (mut gt_term, mut tc_term) = (T::zero(), T::zero());
            for (idx, &(time, sk)) in path.iter().enumerate().skip(1) {
                // A rounded terminal timestamp still settles and unwinds at contractual expiry.
                let tk = if idx == n_steps { self.maturity } else { time };
                let dt = tk - prev_t;
                let (grow_r, grow_q) = ((self.rate * dt).exp(), (self.div_yield * dt).exp());
                let comp_to_t = (self.rate * (self.maturity - tk)).exp();
                let (vk, delta_k, gamma_k) = self.bs_value_delta_gamma(tk, sk, self.hedge_vol)?;
                let trade_unit = delta_k - prev_delta * grow_q;
                let tc_step = if idx < n_steps && has_tc {
                    self.transaction_cost_rate * signed_abs(trade_unit) * sk * self.notional
                } else {
                    T::zero()
                };
                let step_pnl =
                    (vk - prev_v * grow_r - prev_delta * (sk * grow_q - prev_s * grow_r)) * scale
                        - tc_step;
                let ret = (sk - prev_s) / prev_s;
                let gt_step = prev_gamma
                    * prev_s
                    * prev_s
                    * (ret * ret - self.hedge_vol * self.hedge_vol * dt)
                    * 0.5
                    * scale;
                gt_term += gt_step * comp_to_t;
                tc_term += tc_step * comp_to_t;
                cash_unit = cash_unit * grow_r + trade_unit * sk;
                push_step(
                    tk, sk, vk, delta_k, gamma_k, cash_unit, trade_unit, tc_step, step_pnl, gt_step,
                );
                (prev_v, prev_delta, prev_gamma, prev_s, prev_t) = (vk, delta_k, gamma_k, sk, tk);
            }

            let terminal_pnl = (prev_v + cash_unit) * scale - tc_term;
            let discounted_pnl = terminal_pnl * (-self.rate * (self.maturity - t0)).exp();
            let hedging_residual_terminal = terminal_pnl - (gt_term - tc_term);
            let expected_pnl_terminal = match realized_vol {
                Some(rv) if !has_tc => {
                    let (v_r, _, _) = self.bs_value_delta_gamma(t0, path[0].1, rv)?;
                    Some((v_r - v0) * (self.rate * (self.maturity - t0)).exp() * scale)
                }
                _ => None,
            };
            let (initial_option_value, terminal_payoff) =
                (v0 * self.notional, prev_v * self.notional);
            check_num(&[
                initial_option_value,
                terminal_payoff,
                terminal_pnl,
                discounted_pnl,
                gt_term,
                tc_term,
                hedging_residual_terminal,
            ])?;
            if let Some(ep) = expected_pnl_terminal {
                check_num(&[ep])?;
            }
            Ok(AutoDeltaHedgedReport {
                initial_option_value,
                terminal_payoff,
                terminal_pnl,
                discounted_pnl,
                gamma_theta_attribution_terminal: gt_term,
                total_transaction_costs_terminal: tc_term,
                hedging_residual_terminal,
                expected_pnl_terminal,
                steps,
            })
        })
    }
}
