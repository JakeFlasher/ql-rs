//! State-conditional Cross-Asset Model implied term structures
//! (`CrossAssetImpliedTermStructures`, `CamImpliedYieldCurve`, `CamImpliedSwaptionVol`,
//! `CamImpliedFxVol`, `CamImpliedEqVol`) and closed-form cross-asset LGM equity option
//! pricing (`AnalyticCrossAssetLgmEqEngine`, matching ORE `AnalyticXAssetLgmEquityOptionEngine`
//! plus native, composite, and quanto cross-currency settlement modes).

use super::jy_and_cirpp::{CrCirppComponent, InfJyComponent};
use super::lgm1f::{
    IrLgm1fParametrization, LgmSegment, eval_piecewise_at, merge_sorted_knots,
    price_swaption_with_sqrt_zeta,
};
use super::{CrossAssetCurveProvider, CrossAssetError, CrossAssetModel};
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::brent_solve;
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature::gauss_legendre;
use ql_time::Date;
use ql_vol::{black76_undiscounted, implied_black_vol, implied_normal_vol};

type CamResult<R> = Result<R, CrossAssetError>;

#[inline]
fn req(ok: bool, err: CrossAssetError) -> CamResult<()> {
    if ok { Ok(()) } else { Err(err) }
}
#[inline]
fn cfin<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(x.all_lanes_finite(), CrossAssetError::NonFiniteInput(label)).map(|()| x)
}
#[inline]
fn cpos<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(
        x.all_lanes_finite() && x.val() > 0.0,
        CrossAssetError::NonFiniteInput(label),
    )
    .map(|()| x)
}
#[inline]
fn cwin(t0: f64, t1: f64, strict: bool, msg: &'static str) -> CamResult<()> {
    let ok =
        t0.is_finite() && t1.is_finite() && t0 >= 0.0 && if strict { t1 > t0 } else { t1 >= t0 };
    req(ok, CrossAssetError::InvalidTimeWindow(msg))
}
#[inline]
fn check_ccy<T: Real>(m: &CrossAssetModel<T>, i: usize) -> CamResult<()> {
    req(
        i < m.num_currencies(),
        CrossAssetError::InvalidCurrencyIndex {
            index: i,
            count: m.num_currencies(),
        },
    )
}
#[inline]
fn check_fx<T: Real>(m: &CrossAssetModel<T>, j: usize) -> CamResult<()> {
    req(
        j < m.fx.len(),
        CrossAssetError::InvalidComponentIndex {
            index: j,
            count: m.fx.len(),
        },
    )
}
#[inline]
fn check_eq<T: Real>(m: &CrossAssetModel<T>, k: usize) -> CamResult<()> {
    req(
        k < m.eq.len(),
        CrossAssetError::InvalidComponentIndex {
            index: k,
            count: m.eq.len(),
        },
    )
}

fn checked_variance<T: Real>(v: T) -> CamResult<T> {
    req(
        v.all_lanes_finite() && v.val() > -1e-14,
        CrossAssetError::NonFiniteInput("invalid forward variance"),
    )?;
    Ok(if v.val() < 0.0 { T::zero() } else { v })
}

/// Time-averaged square of a piecewise-constant volatility over `[t0, t1]` without
/// cumulative-variance subtraction cancellation as `t1 -> t0+`.
fn avg_piecewise_vol_sq<T: Real>(times: &[f64], vols: &[T], t0: f64, t1: f64) -> T {
    let dt_tot = t1 - t0;
    if dt_tot <= 0.0 {
        let s = eval_piecewise_at(times, vols, t0.max(0.0));
        return s * s;
    }
    let mut acc = T::zero();
    let first = times.partition_point(|&t| t <= t0);
    for m in first..=times.len() {
        let a = t0.max(if m == 0 { 0.0 } else { times[m - 1] });
        let b = t1.min(if m < times.len() {
            times[m]
        } else {
            f64::INFINITY
        });
        if b > a {
            let s = vols[m];
            acc += s * s * ((b - a) / dt_tot);
        }
        if b == t1 {
            break;
        }
    }
    acc
}

/// Time-averaged 16-point Gauss-Legendre integral `(1/(t1 - t0)) * int_{t0}^{t1} f(u) du`
/// split at `knots`, smoothly reducing to `f(t0)` when `t1 <= t0`.
fn integrate_avg_1d<T: Real>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    mut f: impl FnMut(f64) -> T,
) -> T {
    let dt_tot = t1 - t0;
    if dt_tot <= 0.0 {
        return f(t0);
    }
    let rule = gauss_legendre(16);
    let rate = rate_scale.max(1.0);
    let mut total = T::zero();
    let first = knots.partition_point(|&k| k <= t0);
    let mut start = t0;
    for end in knots[first..]
        .iter()
        .copied()
        .take_while(|&k| k < t1)
        .chain([t1])
    {
        let span = end - start;
        let n_sub = ((span * rate).ceil() as usize).clamp(1, 64);
        let h = span / (n_sub as f64);
        for s in 0..n_sub {
            let sa = start + (s as f64) * h;
            let sb = if s + 1 == n_sub { end } else { sa + h };
            let (mid, half, mut sub) = (0.5 * (sa + sb), 0.5 * (sb - sa), T::zero());
            for (&qx, &qw) in rule.nodes().iter().zip(rule.weights()) {
                // Rounded nodes at a right-continuous volatility knot must stay on this panel.
                let u = (mid + half * qx).clamp(start, end.next_down());
                sub += f(u) * qw;
            }
            total += sub * (half / dt_tot);
        }
        start = end;
    }
    total
}

#[inline]
fn seg_alpha_at<T: Real>(seg: &LgmSegment<T>, a: f64) -> T {
    let tau = a - seg.start;
    if tau == 0.0 || (seg.alpha_rate.val() == 0.0 && !seg.alpha_rate.has_nonzero_derivative_lanes())
    {
        seg.alpha_start
    } else {
        seg.alpha_start * (seg.alpha_rate * tau).exp()
    }
}

/// Evaluates `int_{t0}^{t1} alpha(u)^2 du` directly segment-by-segment without subtraction loss.
fn ir_delta_zeta<T: Real>(ir: &IrLgm1fParametrization<T>, t0: f64, t1: f64) -> T {
    if t1 <= t0 {
        return T::zero();
    }
    let mut acc = T::zero();
    for seg in &ir.segments {
        let (a, b) = (t0.max(seg.start), t1.min(seg.end));
        if b > a {
            let dt = b - a;
            let aa = seg_alpha_at(seg, a);
            acc += aa * aa * decay_ratio(-seg.alpha_rate * (2.0 * dt)) * dt;
        }
    }
    acc
}

/// Evaluates `sqrt(Delta zeta(t0, t1))` while preserving right-hand tangent lanes at `alpha = 0`.
fn ir_sqrt_delta_zeta<T: Real>(ir: &IrLgm1fParametrization<T>, t0: f64, t1: f64) -> T {
    if t1 <= t0 {
        return T::zero();
    }
    let dz = ir_delta_zeta(ir, t0, t1);
    if dz.val() > 0.0 {
        return dz.sqrt();
    }
    let mut active: Option<T> = None;
    for seg in &ir.segments {
        let (a, b) = (t0.max(seg.start), t1.min(seg.end));
        if b > a && seg.alpha_start.has_nonzero_derivative_lanes() {
            if active.is_some() {
                return dz.sqrt();
            }
            let dt = b - a;
            let unit_var = decay_ratio(-seg.alpha_rate * (2.0 * dt)) * dt;
            active = Some(seg_alpha_at(seg, a) * unit_var.sqrt());
        }
    }
    active.unwrap_or(T::zero())
}

fn ir_avg_alpha_sq<T: Real>(ir: &IrLgm1fParametrization<T>, t0: f64, t1: f64) -> T {
    let dt = t1 - t0;
    if dt <= 0.0 {
        let a = ir.alpha(t0);
        a * a
    } else {
        ir_delta_zeta(ir, t0, t1) / dt
    }
}

fn ir_rate_scale<T: Real>(ir: &IrLgm1fParametrization<T>) -> f64 {
    ir.segments.iter().fold(1.0_f64, |m, s| {
        m.max(s.kappa.val().abs() * 2.0)
            .max(s.alpha_rate.val().abs() * 2.0)
    })
}

fn ir_zero_in_window<T: Real>(ir: &IrLgm1fParametrization<T>, t0: f64, t1: f64) -> bool {
    let dz = ir_delta_zeta(ir, t0, t1);
    dz.val() == 0.0 && !dz.has_nonzero_derivative_lanes()
}

fn validate_swap_schedule(t: f64, swap_start: f64, pay: &[f64], acc: &[f64]) -> CamResult<()> {
    cwin(t, swap_start, false, "swap requires 0 <= t <= swap_start")?;
    req(
        !pay.is_empty() && pay.len() == acc.len(),
        CrossAssetError::ParameterLengthMismatch("payment_times and accruals length mismatch"),
    )?;
    req(
        !pay.iter().any(|&p| !p.is_finite() || p <= swap_start)
            && !pay.windows(2).any(|w| w[1] <= w[0]),
        CrossAssetError::InvalidTimeWindow(
            "swap payment_times must be strictly increasing and > swap_start",
        ),
    )?;
    req(
        !acc.iter().any(|&a| !a.is_finite() || a <= 0.0),
        CrossAssetError::NonFiniteInput("swap accruals must be finite and > 0"),
    )
}

/// Internal absolute-time adapter exposing $P_i(t, T \mid z_i(t))$ to `price_swaption_with_sqrt_zeta`.
struct CondAbsCurve<'a, T: Real, C: YieldTermStructure<T>> {
    ir: &'a IrLgm1fParametrization<T>,
    curve: &'a C,
    t: f64,
    z: T,
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for CondAbsCurve<'_, T, C> {
    fn reference_date(&self) -> Date {
        self.curve.reference_date()
    }
    fn discount_factor(&self, big_t: f64) -> T {
        self.ir.discount_bond(self.curve, self.t, big_t, self.z)
    }
    fn zero_rate(&self, big_t: f64) -> T {
        let dt = big_t - self.t;
        if dt <= 1e-12 {
            self.ir.short_rate(self.curve, self.t, self.z)
        } else {
            -self.discount_factor(big_t).ln() / dt
        }
    }
    fn instantaneous_forward(&self, big_t: f64) -> T {
        let hp = self.ir.h_prime(big_t);
        self.curve.instantaneous_forward(big_t)
            + hp * self.z
            + self.ir.h(big_t) * hp * self.ir.zeta(self.t)
    }
}

// =============================================================================
// 1. State-Conditional Yield, Swaption Vol, FX Vol, and EQ Vol Structures
// =============================================================================

/// State-conditional swap par rate, annuity, and floating leg PV at horizon $(t, z_i(t))$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamImpliedSwapQuote<T: Real = f64> {
    pub par_rate: T,
    pub annuity: T,
    pub floating_leg_pv: T,
}

/// Swaption implied-volatility quoting convention for [`CamImpliedSwaptionVol`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CamImpliedSwaptionVolKind<T: Real = f64> {
    Normal,
    Black,
    ShiftedLognormal { shift: T },
}

/// State-conditional LGM-1F yield curve at horizon `t >= 0` and state `z_i(t)`,
/// implementing [`YieldTermStructure`] in relative tenor $\tau = T - t \ge 0$.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedYieldCurve<'a, T: Real, C: YieldTermStructure<T>> {
    ir: &'a IrLgm1fParametrization<T>,
    initial_curve: &'a C,
    horizon: f64,
    state_z: T,
}

impl<'a, T: Real, C: YieldTermStructure<T>> CamImpliedYieldCurve<'a, T, C> {
    /// Constructs a validated conditional LGM-1F yield term structure at `(horizon, state_z)`.
    pub fn try_new(
        ir: &'a IrLgm1fParametrization<T>,
        initial_curve: &'a C,
        horizon: f64,
        state_z: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "horizon t must be finite and >= 0")?;
            cfin(state_z, "LGM1F state z(t)")?;
            cpos(initial_curve.discount_factor(horizon), "P(0, t) > 0")?;
            Ok(Self {
                ir,
                initial_curve,
                horizon,
                state_z,
            })
        })
    }

    /// Updates `(horizon, state_z)` in place (matching ORE `move(t, z)`).
    pub fn move_state(&mut self, horizon: f64, state_z: T) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "horizon t must be finite and >= 0")?;
            cfin(state_z, "LGM1F state z(t)")?;
            cpos(self.initial_curve.discount_factor(horizon), "P(0, t) > 0")?;
            (self.horizon, self.state_z) = (horizon, state_z);
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn state_z(&self) -> T {
        self.state_z
    }

    /// Conditional zero-coupon discount factor $P(t, T \mid z(t))$ for $T \ge t$.
    pub fn discount_bond(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "discount_bond requires 0 <= t <= T",
            )?;
            let p0_t = cpos(
                self.initial_curve.discount_factor(self.horizon),
                "P(0, t) > 0",
            )?;
            let p0_m = cpos(self.initial_curve.discount_factor(maturity), "P(0, T) > 0")?;
            if maturity == self.horizon {
                return Ok(T::one());
            }
            let (ht, hm) = (self.ir.h(self.horizon), self.ir.h(maturity));
            let dh = hm - ht;
            let h2 = dh * (hm + ht);
            cpos(
                (p0_m / p0_t) * (-dh * self.state_z - h2 * self.ir.zeta(self.horizon) * 0.5).exp(),
                "conditional discount factor > 0",
            )
        })
    }

    /// Conditional instantaneous forward rate $f(t, T \mid z(t))$ for $T \ge t$.
    pub fn conditional_instantaneous_forward(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "forward rate requires 0 <= t <= T",
            )?;
            let f0 = cfin(
                self.initial_curve.instantaneous_forward(maturity),
                "f(0, T)",
            )?;
            let hp = self.ir.h_prime(maturity);
            Ok(f0 + hp * self.state_z + self.ir.h(maturity) * hp * self.ir.zeta(self.horizon))
        })
    }

    /// Conditional simply-compounded forward Ibor rate $L(t; T_1, T_2 \mid z(t))$ ($t \le T_1 < T_2$).
    pub fn forward_ibor_rate(&self, t1: f64, t2: f64, accrual: Option<f64>) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(self.horizon, t1, false, "Ibor requires 0 <= t <= T1 < T2")?;
            cwin(t1, t2, true, "Ibor requires 0 <= t <= T1 < T2")?;
            let tau = accrual.unwrap_or(t2 - t1);
            req(
                tau.is_finite() && tau > 0.0,
                CrossAssetError::NonFiniteInput("Ibor accrual must be > 0"),
            )?;
            let p1 = cpos(self.initial_curve.discount_factor(t1), "P(0, T1) > 0")?;
            let p2 = cpos(self.initial_curve.discount_factor(t2), "P(0, T2) > 0")?;
            let (h1, h2) = (self.ir.h(t1), self.ir.h(t2));
            let dh = h2 - h1;
            let log_r = (p1 / p2).ln()
                + dh * self.state_z
                + dh * (h2 + h1) * self.ir.zeta(self.horizon) * 0.5;
            Ok(log_r.exp_m1() / tau)
        })
    }

    /// Conditional par swap rate, annuity, and floating leg PV at `(t, z(t))`.
    pub fn swap_par_rate_and_annuity(
        &self,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
    ) -> CamResult<CamImpliedSwapQuote<T>> {
        TapeScope::rollback_on_err(|| {
            validate_swap_schedule(self.horizon, swap_start, payment_times, accruals)?;
            let p_start = self.discount_bond(swap_start)?;
            let (mut annuity, mut p_end) = (T::zero(), T::zero());
            for (&tp, &tau) in payment_times.iter().zip(accruals) {
                let df = self.discount_bond(tp)?;
                annuity += df * tau;
                p_end = df;
            }
            cpos(annuity, "conditional swap annuity > 0")?;
            let flt = p_start - p_end;
            Ok(CamImpliedSwapQuote {
                par_rate: flt / annuity,
                annuity,
                floating_leg_pv: flt,
            })
        })
    }
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for CamImpliedYieldCurve<'_, T, C> {
    fn reference_date(&self) -> Date {
        self.initial_curve.reference_date()
    }
    fn discount_factor(&self, tau: f64) -> T {
        if tau <= 0.0 {
            T::one()
        } else {
            self.ir.discount_bond(
                self.initial_curve,
                self.horizon,
                self.horizon + tau,
                self.state_z,
            )
        }
    }
    fn zero_rate(&self, tau: f64) -> T {
        if tau <= 1e-12 {
            self.ir
                .short_rate(self.initial_curve, self.horizon, self.state_z)
        } else {
            -self.discount_factor(tau).ln() / tau
        }
    }
    fn instantaneous_forward(&self, tau: f64) -> T {
        let big_t = self.horizon + tau.max(0.0);
        let hp = self.ir.h_prime(big_t);
        self.initial_curve.instantaneous_forward(big_t)
            + hp * self.state_z
            + self.ir.h(big_t) * hp * self.ir.zeta(self.horizon)
    }
}

/// State-conditional European swaption implied volatility evaluator at `(t, z_i(t))`
/// via Jamshidian decomposition on $P_i(t, \cdot \mid z_i(t))$ and $\zeta_i(T_{\mathrm{exp}}) - \zeta_i(t)$.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedSwaptionVol<'a, T: Real, C: YieldTermStructure<T>> {
    model: &'a CrossAssetModel<T>,
    ccy_idx: usize,
    initial_curve: &'a C,
    horizon: f64,
    state_z: T,
}

impl<'a, T: Real, C: YieldTermStructure<T>> CamImpliedSwaptionVol<'a, T, C> {
    /// Constructs a validated state-conditional swaption implied volatility evaluator.
    pub fn try_new(
        model: &'a CrossAssetModel<T>,
        ccy_idx: usize,
        initial_curve: &'a C,
        horizon: f64,
        state_z: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_ccy(model, ccy_idx)?;
            cwin(0.0, horizon, false, "swaption vol horizon t must be >= 0")?;
            cfin(state_z, "LGM1F state z(t)")?;
            cpos(initial_curve.discount_factor(horizon), "P(0, t) > 0")?;
            Ok(Self {
                model,
                ccy_idx,
                initial_curve,
                horizon,
                state_z,
            })
        })
    }

    /// Updates `(horizon, state_z)` in place.
    pub fn move_state(&mut self, horizon: f64, state_z: T) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "swaption vol horizon t must be >= 0")?;
            cfin(state_z, "LGM1F state z(t)")?;
            cpos(self.initial_curve.discount_factor(horizon), "P(0, t) > 0")?;
            (self.horizon, self.state_z) = (horizon, state_z);
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn state_z(&self) -> T {
        self.state_z
    }
    #[inline]
    pub fn currency_idx(&self) -> usize {
        self.ccy_idx
    }

    pub fn swap_par_rate_and_annuity(
        &self,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
    ) -> CamResult<CamImpliedSwapQuote<T>> {
        TapeScope::rollback_on_err(|| {
            CamImpliedYieldCurve::try_new(
                &self.model.ir[self.ccy_idx],
                self.initial_curve,
                self.horizon,
                self.state_z,
            )?
            .swap_par_rate_and_annuity(swap_start, payment_times, accruals)
        })
    }

    /// Exact conditional Jamshidian European swaption PV at `(t, z_i(t))`.
    pub fn swaption_price(
        &self,
        expiry: f64,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
        strike: Option<T>,
        is_payer: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                expiry,
                false,
                "swaption requires 0 <= t <= expiry",
            )?;
            validate_swap_schedule(expiry, swap_start, payment_times, accruals)?;
            let q = self.swap_par_rate_and_annuity(swap_start, payment_times, accruals)?;
            let k = match strike {
                Some(kv) => cfin(kv, "swaption strike")?,
                None => q.par_rate,
            };
            let ir = &self.model.ir[self.ccy_idx];
            let cond = CondAbsCurve {
                ir,
                curve: self.initial_curve,
                t: self.horizon,
                z: self.state_z,
            };
            price_swaption_with_sqrt_zeta(
                ir,
                &cond,
                swap_start,
                payment_times,
                accruals,
                k,
                is_payer,
                ir_sqrt_delta_zeta(ir, self.horizon, expiry),
            )
        })
    }

    fn eval_zero_var_primal(p0: f64, diff: f64, terms: &[(T, T)], dh_max: f64, x: f64) -> f64 {
        let sc = (-dh_max * x).max(0.0);
        if dh_max * x.abs() < 0.25 {
            terms.iter().fold(diff, |acc, &(wm, dhm)| {
                wm.val().mul_add((-dhm.val() * x).exp_m1(), acc)
            }) * (-sc).exp()
        } else {
            terms.iter().fold(-p0 * (-sc).exp(), |acc, &(wm, dhm)| {
                acc + wm.val() * (-dhm.val() * x - sc).exp()
            })
        }
    }

    fn zero_var_jamshidian_root(
        p0: T,
        diff: T,
        terms: &[(T, T)],
        last_accrual: f64,
        k_val: f64,
        min_edge: Option<f64>,
    ) -> CamResult<T> {
        let sign = diff.val().signum();
        if sign < 0.0 && 1.0 + k_val * last_accrual <= 0.0 {
            return Err(CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "swaption strike below LGM1F swap-rate lower bound",
            });
        }
        let dh_min = terms[0].1.val();
        let dh_max = terms[terms.len() - 1].1.val();
        let f_primal = |x: f64| Self::eval_zero_var_primal(p0.val(), diff.val(), terms, dh_max, x);
        let (mut prev, mut edge) = match min_edge {
            Some(x0) => (x0, (x0 * 2.0).max(0.1 / dh_max.max(1e-6))),
            None => (0.0, (0.1 / dh_max.max(1e-6)).clamp(1e-6, 1.0)),
        };
        let bound = (700.0 / dh_min.max(1e-9)).max(edge * 4.0).max(1e6);
        while f_primal(edge * sign) * sign > 0.0 && edge < bound {
            prev = edge;
            edge = (edge * 2.0).min(bound);
        }
        if f_primal(edge * sign) * sign > 0.0 {
            return Err(CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "failed to bracket zero-variance Jamshidian root",
            });
        }
        let a = (prev * sign).min(edge * sign);
        let b = (prev * sign).max(edge * sign);
        let tol = (1e-15 * diff.val().abs().min(1.0)).max(1e-30);
        let root = brent_solve(f_primal, a, b, tol, 200).map_err(|_| {
            CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "zero-variance Jamshidian root solve failed",
            }
        })?;

        let sc = (-dh_max * root).max(0.0);
        let x0_t = T::from_f64(root);
        let mut slope = T::zero();
        let mut curvature = 0.0_f64;
        for &(wm, dhm) in terms {
            let term = wm * (-dhm * x0_t - sc).exp();
            slope -= term * dhm;
            curvature += term.val() * dhm.val() * dhm.val();
        }
        let residual = |x: T| {
            if dh_max * root.abs() < 0.25 {
                terms
                    .iter()
                    .fold(diff, |acc, &(wm, dhm)| wm.mul_add((-dhm * x).exp_m1(), acc))
                    * (-sc).exp()
            } else {
                terms.iter().fold(-p0 * (-sc).exp(), |acc, &(wm, dhm)| {
                    acc + wm * (-dhm * x - sc).exp()
                })
            }
        };
        try_ift_lift_1d(root, residual, slope, curvature).map_err(|_| {
            CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "zero-variance Jamshidian IFT lift failed",
            }
        })
    }

    pub fn normal_vol(
        &self,
        expiry: f64,
        swap_start: f64,
        pay: &[f64],
        acc: &[f64],
        strike: Option<T>,
    ) -> CamResult<T> {
        self.implied_vol(
            expiry,
            swap_start,
            pay,
            acc,
            strike,
            CamImpliedSwaptionVolKind::Normal,
        )
    }

    pub fn black_vol(
        &self,
        expiry: f64,
        swap_start: f64,
        pay: &[f64],
        acc: &[f64],
        strike: Option<T>,
    ) -> CamResult<T> {
        self.implied_vol(
            expiry,
            swap_start,
            pay,
            acc,
            strike,
            CamImpliedSwaptionVolKind::Black,
        )
    }

    pub fn shifted_lognormal_vol(
        &self,
        expiry: f64,
        swap_start: f64,
        pay: &[f64],
        acc: &[f64],
        strike: Option<T>,
        shift: T,
    ) -> CamResult<T> {
        self.implied_vol(
            expiry,
            swap_start,
            pay,
            acc,
            strike,
            CamImpliedSwaptionVolKind::ShiftedLognormal { shift },
        )
    }

    /// State-conditional European swaption implied volatility (normal, Black, or shifted-lognormal)
    /// with smooth short-expiry asymptotic limit as $T_{\mathrm{exp}} \to t^+$.
    pub fn implied_vol(
        &self,
        expiry: f64,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
        strike: Option<T>,
        kind: CamImpliedSwaptionVolKind<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                expiry,
                false,
                "swaption vol requires 0 <= t <= expiry",
            )?;
            validate_swap_schedule(expiry, swap_start, payment_times, accruals)?;
            let ir = &self.model.ir[self.ccy_idx];
            let yts =
                CamImpliedYieldCurve::try_new(ir, self.initial_curve, self.horizon, self.state_z)?;
            let (p0, h0) = (yts.discount_bond(swap_start)?, ir.h(swap_start));
            let n = payment_times.len();
            let mut legs = Vec::with_capacity(n);
            let (mut annuity, mut p_end) = (T::zero(), T::zero());
            for (&tp, &tau) in payment_times.iter().zip(accruals) {
                let pm = yts.discount_bond(tp)?;
                annuity += pm * tau;
                p_end = pm;
                legs.push((pm, tau, ir.h(tp) - h0));
            }
            cpos(annuity, "conditional swap annuity > 0")?;
            let fwd = (p0 - p_end) / annuity;
            let k = match strike {
                Some(kv) => cfin(kv, "swaption strike")?,
                None => fwd,
            };
            let shift_opt = match kind {
                CamImpliedSwaptionVolKind::Normal => None,
                CamImpliedSwaptionVolKind::Black => Some(T::zero()),
                CamImpliedSwaptionVolKind::ShiftedLognormal { shift } => {
                    req(
                        shift.all_lanes_finite() && shift.val() >= 0.0,
                        CrossAssetError::NonFiniteInput("swaption shift must be >= 0"),
                    )?;
                    Some(shift)
                }
            };
            if let Some(s) = shift_opt {
                cpos(fwd + s, "shifted forward swap rate > 0")?;
                cpos(k + s, "shifted swap strike > 0")?;
            }

            let dt = expiry - self.horizon;
            let sqrt_dz = ir_sqrt_delta_zeta(ir, self.horizon, expiry);
            let alpha_bar = if dt <= 0.0 {
                ir.alpha(self.horizon)
            } else {
                let a2 = ir_avg_alpha_sq(ir, self.horizon, expiry);
                if a2.val() > 0.0 {
                    a2.sqrt()
                } else {
                    sqrt_dz / dt.sqrt()
                }
            };

            let is_atm =
                strike.is_none() || (k.val() - fwd.val()).abs() <= 1e-12 * fwd.val().abs().max(1.0);
            if is_atm {
                if dt <= 1e-9 || sqrt_dz.val() <= 0.0 {
                    if alpha_bar.val() == 0.0 && !alpha_bar.has_nonzero_derivative_lanes() {
                        return Ok(T::zero());
                    }
                    let (mut a1, mut a2_dh) = (T::zero(), T::zero());
                    for &(pm, tau, dhm) in &legs {
                        let pt_dh = pm * tau * dhm;
                        a1 += pt_dh;
                        a2_dh += pt_dh * dhm;
                    }
                    let (pn, _, dhn) = legs[n - 1];
                    let ds_dz = (pn * dhn + fwd * a1) / annuity;
                    let dist_over_x = if strike.is_none() {
                        ds_dz
                    } else {
                        let d2s_dz2 = (ds_dz * a1 * 2.0 - fwd * a2_dh - pn * dhn * dhn) / annuity;
                        ds_dz + (d2s_dz2 / (ds_dz * 2.0)) * (k - fwd)
                    };
                    let sig_n = dist_over_x * alpha_bar;
                    return Ok(match shift_opt {
                        None => sig_n,
                        Some(s) => sig_n / ((fwd + s + k + s) * 0.5),
                    });
                }
            } else {
                let mut terms = Vec::with_capacity(n);
                for (idx, &(pm, tau, dhm)) in legs.iter().enumerate() {
                    let ci = if idx + 1 == n {
                        k * tau + T::one()
                    } else {
                        k * tau
                    };
                    terms.push((ci * pm, dhm));
                }
                let diff = (k - fwd) * annuity;
                let sign = diff.val().signum();
                let dh_max = terms[n - 1].1.val();
                let deep_tail = dt > 1e-9
                    && sqrt_dz.val() > 0.0
                    && Self::eval_zero_var_primal(
                        p0.val(),
                        diff.val(),
                        &terms,
                        dh_max,
                        sign * 8.0 * sqrt_dz.val(),
                    ) * sign
                        > 0.0;
                if dt <= 1e-9 || sqrt_dz.val() <= 0.0 || deep_tail {
                    if alpha_bar.val() == 0.0 && !alpha_bar.has_nonzero_derivative_lanes() {
                        return Ok(T::zero());
                    }
                    let min_edge = if deep_tail {
                        Some(8.0 * sqrt_dz.val())
                    } else {
                        None
                    };
                    let x_star = Self::zero_var_jamshidian_root(
                        p0,
                        diff,
                        &terms,
                        accruals[n - 1],
                        k.val(),
                        min_edge,
                    )?;
                    return Ok(match shift_opt {
                        None => ((k - fwd) / x_star) * alpha_bar,
                        Some(s) => (((k - fwd) / (fwd + s)).ln_1p() / x_star) * alpha_bar,
                    });
                }
            }

            let is_payer = k.val() >= fwd.val();
            let cond = CondAbsCurve {
                ir,
                curve: self.initial_curve,
                t: self.horizon,
                z: self.state_z,
            };
            let pv = price_swaption_with_sqrt_zeta(
                ir,
                &cond,
                swap_start,
                payment_times,
                accruals,
                k,
                is_payer,
                sqrt_dz,
            )?;
            let undisc = pv / annuity;
            let dt_t = T::from_f64(dt);
            match shift_opt {
                None => implied_normal_vol(fwd, k, dt_t, undisc, is_payer).map_err(|_| {
                    CrossAssetError::CalibrationFailed {
                        step: 0,
                        reason: "swaption normal vol inversion failed",
                    }
                }),
                Some(s) => {
                    implied_black_vol(fwd + s, k + s, dt_t, undisc, is_payer).map_err(|_| {
                        CrossAssetError::CalibrationFailed {
                            step: 0,
                            reason: "swaption shifted-lognormal vol inversion failed",
                        }
                    })
                }
            }
        })
    }
}

/// Conditional cross-asset FX Black implied volatility over $[t, T]$ integrating domestic LGM,
/// foreign LGM, and FX spot diffusion variance, with smooth $\Delta T \to 0^+$ limit $\sigma_{x,j}(t)$.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedFxVol<'a, T: Real = f64> {
    model: &'a CrossAssetModel<T>,
    fx_idx: usize,
    horizon: f64,
}

impl<'a, T: Real> CamImpliedFxVol<'a, T> {
    pub fn try_new(model: &'a CrossAssetModel<T>, fx_idx: usize, horizon: f64) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_fx(model, fx_idx)?;
            cwin(0.0, horizon, false, "FX vol horizon t must be >= 0")?;
            Ok(Self {
                model,
                fx_idx,
                horizon,
            })
        })
    }

    pub fn move_time(&mut self, horizon: f64) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "FX vol horizon t must be >= 0")?;
            self.horizon = horizon;
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn fx_idx(&self) -> usize {
        self.fx_idx
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.fx[self.fx_idx].sigma(self.horizon)
    }

    /// Time-averaged coupled FX forward variance $V_{\mathrm{FX}}(t, T)/(T - t)$, smooth at $T = t$.
    pub fn average_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "FX variance requires 0 <= t <= T",
            )?;
            let ccy = self.fx_idx + 1;
            let (ir0, iri, fx) = (
                &self.model.ir[0],
                &self.model.ir[ccy],
                &self.model.fx[self.fx_idx],
            );
            if maturity == self.horizon {
                let s = fx.sigma(self.horizon);
                return checked_variance(s * s);
            }
            let (f0, fi, fx_f) = (
                self.model.ir_factor_idx(0),
                self.model.ir_factor_idx(ccy),
                self.model.fx_factor_idx(self.fx_idx),
            );
            let (r0i, r0x, rix) = (
                self.model.corr[f0][fi],
                self.model.corr[f0][fx_f],
                self.model.corr[fi][fx_f],
            );
            let knots = merge_sorted_knots(
                &merge_sorted_knots(ir0.knot_times(), iri.knot_times()),
                fx.knot_times(),
            );
            let rate = ir_rate_scale(ir0).max(ir_rate_scale(iri));
            let (h0_t, hi_t) = (ir0.h(maturity), iri.h(maturity));
            let avg_fx = avg_piecewise_vol_sq(fx.knot_times(), fx.vols(), self.horizon, maturity);
            let avg_ir = integrate_avg_1d(self.horizon, maturity, &knots, rate, |u| {
                let g0 = (h0_t - ir0.h(u)) * ir0.alpha(u);
                let gi = (hi_t - iri.h(u)) * iri.alpha(u);
                let sx = fx.sigma(u);
                g0 * g0 + gi * gi - r0i * g0 * gi * 2.0 + sx * (r0x * g0 - rix * gi) * 2.0
            });
            let tot = avg_fx + avg_ir;
            checked_variance(tot)
        })
    }

    pub fn forward_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "FX variance requires 0 <= t <= T",
            )?;
            let dt = maturity - self.horizon;
            if dt <= 0.0 {
                Ok(T::zero())
            } else {
                checked_variance(self.average_variance(maturity)? * dt)
            }
        })
    }

    /// Conditional Black FX implied volatility with smooth $T \to t^+$ limit $\sigma_{x,j}(t)$.
    pub fn implied_vol(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(self.horizon, maturity, false, "FX vol requires 0 <= t <= T")?;
            let (ccy, fx) = (self.fx_idx + 1, &self.model.fx[self.fx_idx]);
            if maturity == self.horizon {
                return Ok(fx.sigma(self.horizon));
            }
            let avg = self.average_variance(maturity)?;
            if avg.val() > 0.0 {
                return Ok(avg.sqrt());
            }
            let kt = fx.knot_times();
            let same =
                kt.partition_point(|&k| k <= self.horizon) == kt.partition_point(|&k| k < maturity);
            if same
                && ir_zero_in_window(&self.model.ir[0], self.horizon, maturity)
                && ir_zero_in_window(&self.model.ir[ccy], self.horizon, maturity)
            {
                return Ok(fx.sigma(self.horizon));
            }
            Ok(T::zero())
        })
    }

    pub fn conditional_forward(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        z_dom: T,
        z_for: T,
        log_fx_spot: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cfin(log_fx_spot, "FX log-spot state")?;
            let pd =
                CamImpliedYieldCurve::try_new(&self.model.ir[0], dom_curve, self.horizon, z_dom)?
                    .discount_bond(maturity)?;
            let pf = CamImpliedYieldCurve::try_new(
                &self.model.ir[self.fx_idx + 1],
                for_curve,
                self.horizon,
                z_for,
            )?
            .discount_bond(maturity)?;
            cpos(log_fx_spot.exp() * pf / pd, "conditional FX forward > 0")
        })
    }
}

/// Conditional cross-asset Equity Black implied volatility over $[t, T]$ integrating equity-ccy LGM
/// and equity spot diffusion variance, with smooth $\Delta T \to 0^+$ limit $\sigma_{S,k}(t)$.
#[derive(Clone, Copy, Debug)]
pub struct CamImpliedEqVol<'a, T: Real = f64> {
    model: &'a CrossAssetModel<T>,
    eq_idx: usize,
    horizon: f64,
}

impl<'a, T: Real> CamImpliedEqVol<'a, T> {
    pub fn try_new(model: &'a CrossAssetModel<T>, eq_idx: usize, horizon: f64) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_eq(model, eq_idx)?;
            cwin(0.0, horizon, false, "EQ vol horizon t must be >= 0")?;
            Ok(Self {
                model,
                eq_idx,
                horizon,
            })
        })
    }

    pub fn move_time(&mut self, horizon: f64) -> CamResult<()> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, horizon, false, "EQ vol horizon t must be >= 0")?;
            self.horizon = horizon;
            Ok(())
        })
    }

    #[inline]
    pub fn horizon(&self) -> f64 {
        self.horizon
    }
    #[inline]
    pub fn eq_idx(&self) -> usize {
        self.eq_idx
    }
    #[inline]
    pub fn spot_vol(&self) -> T {
        self.model.eq[self.eq_idx].sigma(self.horizon)
    }

    /// Time-averaged coupled equity forward variance $V_{S,k}(t, T)/(T - t)$, smooth at $T = t$.
    pub fn average_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "EQ variance requires 0 <= t <= T",
            )?;
            let eq = &self.model.eq[self.eq_idx];
            let (ccy, ir) = (eq.currency_idx(), &self.model.ir[eq.currency_idx()]);
            if maturity == self.horizon {
                let s = eq.sigma(self.horizon);
                return checked_variance(s * s);
            }
            let rho = self.model.corr[self.model.ir_factor_idx(ccy)]
                [self.model.eq_factor_idx(self.eq_idx)];
            let knots = merge_sorted_knots(ir.knot_times(), eq.knot_times());
            let hi_t = ir.h(maturity);
            let avg_eq = avg_piecewise_vol_sq(eq.knot_times(), eq.vols(), self.horizon, maturity);
            let avg_ir = integrate_avg_1d(self.horizon, maturity, &knots, ir_rate_scale(ir), |u| {
                let gi = (hi_t - ir.h(u)) * ir.alpha(u);
                gi * gi + rho * gi * eq.sigma(u) * 2.0
            });
            let tot = avg_eq + avg_ir;
            checked_variance(tot)
        })
    }

    pub fn forward_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                self.horizon,
                maturity,
                false,
                "EQ variance requires 0 <= t <= T",
            )?;
            let dt = maturity - self.horizon;
            if dt <= 0.0 {
                Ok(T::zero())
            } else {
                checked_variance(self.average_variance(maturity)? * dt)
            }
        })
    }

    /// Conditional Black equity implied volatility with smooth $T \to t^+$ limit $\sigma_{S,k}(t)$.
    pub fn implied_vol(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| Ok(self.vol_and_average(maturity)?.0))
    }

    fn vol_and_average(&self, maturity: f64) -> CamResult<(T, T)> {
        let eq = &self.model.eq[self.eq_idx];
        let avg = self.average_variance(maturity)?;
        if maturity == self.horizon {
            return Ok((eq.sigma(self.horizon), avg));
        }
        if avg.val() > 0.0 {
            return Ok((avg.sqrt(), avg));
        }
        let kt = eq.knot_times();
        let same =
            kt.partition_point(|&k| k <= self.horizon) == kt.partition_point(|&k| k < maturity);
        let vol = if same
            && ir_zero_in_window(&self.model.ir[eq.currency_idx()], self.horizon, maturity)
        {
            eq.sigma(self.horizon)
        } else {
            T::zero()
        };
        Ok((vol, avg))
    }

    pub fn conditional_forward(
        &self,
        eq_ccy_curve: &impl YieldTermStructure<T>,
        maturity: f64,
        z_eq_ccy: T,
        log_eq_spot: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cfin(log_eq_spot, "equity log-spot state")?;
            let eq = &self.model.eq[self.eq_idx];
            let p_i = CamImpliedYieldCurve::try_new(
                &self.model.ir[eq.currency_idx()],
                eq_ccy_curve,
                self.horizon,
                z_eq_ccy,
            )?
            .discount_bond(maturity)?;
            let qt = cpos(eq.dividend_discount(self.horizon), "Q(0, t) > 0")?;
            let qm = cpos(eq.dividend_discount(maturity), "Q(0, T) > 0")?;
            cpos(
                log_eq_spot.exp() * (qm / qt) / p_i,
                "conditional equity forward > 0",
            )
        })
    }
}

// =============================================================================
// 2. Unified State-Conditional Container (`CrossAssetImpliedTermStructures`)
// =============================================================================

/// Unified state-conditional implied term-structure container wrapping [`CrossAssetModel`],
/// optional [`InfJyComponent`] inflation models, and optional [`CrCirppComponent`] credit models.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetImpliedTermStructures<T: Real = f64> {
    model: CrossAssetModel<T>,
    jy_components: Vec<InfJyComponent<T>>,
    cirpp_components: Vec<CrCirppComponent<T>>,
}

impl<T: Real> CrossAssetImpliedTermStructures<T> {
    pub fn try_new(
        model: CrossAssetModel<T>,
        jy_components: Vec<InfJyComponent<T>>,
        cirpp_components: Vec<CrCirppComponent<T>>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            Ok(Self {
                model,
                jy_components,
                cirpp_components,
            })
        })
    }

    pub fn from_model(model: CrossAssetModel<T>) -> CamResult<Self> {
        Self::try_new(model, Vec::new(), Vec::new())
    }

    pub fn with_jy(mut self, jy: InfJyComponent<T>) -> Self {
        self.jy_components.push(jy);
        self
    }

    pub fn with_cirpp(mut self, cirpp: CrCirppComponent<T>) -> Self {
        self.cirpp_components.push(cirpp);
        self
    }

    #[inline]
    pub fn model(&self) -> &CrossAssetModel<T> {
        &self.model
    }
    #[inline]
    pub fn jy_components(&self) -> &[InfJyComponent<T>] {
        &self.jy_components
    }
    #[inline]
    pub fn cirpp_components(&self) -> &[CrCirppComponent<T>] {
        &self.cirpp_components
    }

    pub fn yield_curve<'a, C: YieldTermStructure<T>>(
        &'a self,
        ccy_idx: usize,
        initial_curve: &'a C,
        t: f64,
        z_i: T,
    ) -> CamResult<CamImpliedYieldCurve<'a, T, C>> {
        TapeScope::rollback_on_err(|| {
            check_ccy(&self.model, ccy_idx)?;
            CamImpliedYieldCurve::try_new(&self.model.ir[ccy_idx], initial_curve, t, z_i)
        })
    }

    pub fn discount_factor(
        &self,
        ccy_idx: usize,
        initial_curve: &impl YieldTermStructure<T>,
        t: f64,
        t_mat: f64,
        z_i: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            self.yield_curve(ccy_idx, initial_curve, t, z_i)?
                .discount_bond(t_mat)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_ibor_rate(
        &self,
        ccy_idx: usize,
        initial_curve: &impl YieldTermStructure<T>,
        t: f64,
        t1: f64,
        t2: f64,
        accrual: Option<f64>,
        z_i: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            self.yield_curve(ccy_idx, initial_curve, t, z_i)?
                .forward_ibor_rate(t1, t2, accrual)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swap_par_rate_and_annuity(
        &self,
        ccy_idx: usize,
        initial_curve: &impl YieldTermStructure<T>,
        t: f64,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
        z_i: T,
    ) -> CamResult<CamImpliedSwapQuote<T>> {
        TapeScope::rollback_on_err(|| {
            self.yield_curve(ccy_idx, initial_curve, t, z_i)?
                .swap_par_rate_and_annuity(swap_start, payment_times, accruals)
        })
    }

    fn jy_at(&self, idx: usize) -> CamResult<&InfJyComponent<T>> {
        self.jy_components
            .get(idx)
            .ok_or(CrossAssetError::InvalidComponentIndex {
                index: idx,
                count: self.jy_components.len(),
            })
    }

    fn cirpp_at(&self, idx: usize) -> CamResult<&CrCirppComponent<T>> {
        self.cirpp_components
            .get(idx)
            .ok_or(CrossAssetError::InvalidComponentIndex {
                index: idx,
                count: self.cirpp_components.len(),
            })
    }

    pub fn jy_real_discount_factor(
        &self,
        jy_idx: usize,
        real_curve: &impl YieldTermStructure<T>,
        t: f64,
        t_mat: f64,
        z_r: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            CamImpliedYieldCurve::try_new(self.jy_at(jy_idx)?.real_ir(), real_curve, t, z_r)?
                .discount_bond(t_mat)
        })
    }

    pub fn jy_spot_cpi(&self, jy_idx: usize, y_cpi: T) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let jy = self.jy_at(jy_idx)?;
            Ok(jy.cpi_spot(cfin(y_cpi, "JY log-CPI state")?))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn jy_forward_cpi(
        &self,
        jy_idx: usize,
        nom_curve: &impl YieldTermStructure<T>,
        real_curve: &impl YieldTermStructure<T>,
        t: f64,
        t_mat: f64,
        z_n: T,
        z_r: T,
        spot_cpi: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let jy = self.jy_at(jy_idx)?;
            cpos(spot_cpi, "JY spot CPI > 0")?;
            let pn = CamImpliedYieldCurve::try_new(jy.nominal_ir(), nom_curve, t, z_n)?
                .discount_bond(t_mat)?;
            let pr = CamImpliedYieldCurve::try_new(jy.real_ir(), real_curve, t, z_r)?
                .discount_bond(t_mat)?;
            Ok(spot_cpi * pr / pn)
        })
    }

    pub fn jy_forward_cpi_from_state(
        &self,
        jy_idx: usize,
        nom_curve: &impl YieldTermStructure<T>,
        real_curve: &impl YieldTermStructure<T>,
        t: f64,
        t_mat: f64,
        state: [T; 3],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let spot = self.jy_spot_cpi(jy_idx, state[2])?;
            self.jy_forward_cpi(
                jy_idx, nom_curve, real_curve, t, t_mat, state[0], state[1], spot,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn jy_yoy_ratio(
        &self,
        jy_idx: usize,
        nom_curve: &impl YieldTermStructure<T>,
        real_curve: &impl YieldTermStructure<T>,
        t: f64,
        s: f64,
        t_mat: f64,
        z_n: T,
        z_r: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            self.jy_at(jy_idx)?
                .yoy_forward_ratio(nom_curve, real_curve, t, s, t_mat, [z_n, z_r])
        })
    }

    pub fn cirpp_survival_probability(
        &self,
        cirpp_idx: usize,
        t: f64,
        t_mat: f64,
        y_t: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            self.cirpp_at(cirpp_idx)?
                .survival_probability(t, t_mat, y_t)
        })
    }

    pub fn cirpp_average_hazard_rate(
        &self,
        cirpp_idx: usize,
        t: f64,
        t_mat: f64,
        y_t: T,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let c = self.cirpp_at(cirpp_idx)?;
            cwin(t, t_mat, false, "CIR++ hazard requires 0 <= t <= T")?;
            cfin(y_t, "CIR++ state y(t)")?;
            let dt = t_mat - t;
            if dt <= 1e-12 {
                Ok(y_t + c.instantaneous_shift(t)?)
            } else {
                Ok(-c.survival_probability(t, t_mat, y_t)?.ln() / dt)
            }
        })
    }

    pub fn swaption_vol<'a, C: YieldTermStructure<T>>(
        &'a self,
        ccy_idx: usize,
        initial_curve: &'a C,
        t: f64,
        z_i: T,
    ) -> CamResult<CamImpliedSwaptionVol<'a, T, C>> {
        CamImpliedSwaptionVol::try_new(&self.model, ccy_idx, initial_curve, t, z_i)
    }

    pub fn fx_vol(&self, fx_idx: usize, t: f64) -> CamResult<CamImpliedFxVol<'_, T>> {
        CamImpliedFxVol::try_new(&self.model, fx_idx, t)
    }

    pub fn eq_vol(&self, eq_idx: usize, t: f64) -> CamResult<CamImpliedEqVol<'_, T>> {
        CamImpliedEqVol::try_new(&self.model, eq_idx, t)
    }
}

// =============================================================================
// 3. Closed-Form Cross-Asset LGM Equity Option Engine (`AnalyticCrossAssetLgmEqEngine`)
// =============================================================================

/// Cross-currency payoff convention for [`AnalyticCrossAssetLgmEqEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossAssetLgmEqPayoffMode<T: Real = f64> {
    /// Payoff in equity ccy $i$, converted at spot FX $X_{i \to d}(t_0)$ into settlement ccy $d$.
    Native,
    /// Composite settlement-ccy payoff on $X_{i \to d}(T) S_k(T)$ with strike in ccy $d$.
    Composite,
    /// Quanto settlement-ccy payoff $\bar{X} \max(\omega(S_k(T) - K_i), 0)$ in ccy $d$.
    Quanto { fx_conversion_rate: T },
}

/// Complete closed-form valuation breakdown returned by [`AnalyticCrossAssetLgmEqEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossAssetLgmEqValuation<T: Real = f64> {
    pub price: T,
    pub effective_forward: T,
    pub discount_factor: T,
    pub total_variance: T,
    pub implied_vol: T,
    pub quanto_adjustment: T,
}

/// Closed-form European equity option pricing engine under [`CrossAssetModel`]
/// (matching `QuantExt::AnalyticXAssetLgmEquityOptionEngine` / Lichters–Stamm–Gallagher Eq. 12.18,
/// extended with native, composite, and quanto cross-currency settlement modes).
#[derive(Clone, Debug, PartialEq)]
pub struct AnalyticCrossAssetLgmEqEngine<T: Real = f64> {
    model: CrossAssetModel<T>,
    eq_idx: usize,
    settlement_ccy_idx: usize,
}

impl<T: Real> AnalyticCrossAssetLgmEqEngine<T> {
    pub fn try_new(
        model: CrossAssetModel<T>,
        eq_idx: usize,
        settlement_ccy_idx: usize,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_eq(&model, eq_idx)?;
            check_ccy(&model, settlement_ccy_idx)?;
            Ok(Self {
                model,
                eq_idx,
                settlement_ccy_idx,
            })
        })
    }

    pub fn try_native(model: CrossAssetModel<T>, eq_idx: usize) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            model.validate()?;
            check_eq(&model, eq_idx)?;
            let eq_ccy = model.eq[eq_idx].currency_idx();
            Ok(Self {
                model,
                eq_idx,
                settlement_ccy_idx: eq_ccy,
            })
        })
    }

    #[inline]
    pub fn model(&self) -> &CrossAssetModel<T> {
        &self.model
    }
    #[inline]
    pub fn eq_idx(&self) -> usize {
        self.eq_idx
    }
    #[inline]
    pub fn equity_ccy_idx(&self) -> usize {
        self.model.eq[self.eq_idx].currency_idx()
    }
    #[inline]
    pub fn settlement_ccy_idx(&self) -> usize {
        self.settlement_ccy_idx
    }

    #[inline]
    fn sparse_inner(&self, a: &[(usize, T)], b: &[(usize, T)]) -> T {
        let mut acc = T::zero();
        for &(fa, va) in a {
            for &(fb, vb) in b {
                acc += va * self.model.corr[fa][fb] * vb;
            }
        }
        acc
    }

    fn push_fx_spot_loadings(&self, u: f64, out: &mut [(usize, T); 4], len: &mut usize) {
        let (i, d) = (self.equity_ccy_idx(), self.settlement_ccy_idx);
        if i != d {
            if i > 0 {
                out[*len] = (
                    self.model.fx_factor_idx(i - 1),
                    self.model.fx[i - 1].sigma(u),
                );
                *len += 1;
            }
            if d > 0 {
                out[*len] = (
                    self.model.fx_factor_idx(d - 1),
                    -self.model.fx[d - 1].sigma(u),
                );
                *len += 1;
            }
        }
    }

    fn fx_forward_loadings(&self, u: f64, h_i_t: T, h_d_t: T) -> (usize, [(usize, T); 4]) {
        let (i, d) = (self.equity_ccy_idx(), self.settlement_ccy_idx);
        let mut out = [(0usize, T::zero()); 4];
        if i == d {
            return (0, out);
        }
        let mut len = 0;
        self.push_fx_spot_loadings(u, &mut out, &mut len);
        let g_d = (h_d_t - self.model.ir[d].h(u)) * self.model.ir[d].alpha(u);
        let g_i = (h_i_t - self.model.ir[i].h(u)) * self.model.ir[i].alpha(u);
        out[len] = (self.model.ir_factor_idx(d), g_d);
        out[len + 1] = (self.model.ir_factor_idx(i), -g_i);
        (len + 2, out)
    }

    fn composite_forward_loadings(&self, u: f64, h_d_t: T) -> (usize, [(usize, T); 4]) {
        let d = self.settlement_ccy_idx;
        let mut out = [(0usize, T::zero()); 4];
        out[0] = (
            self.model.eq_factor_idx(self.eq_idx),
            self.model.eq[self.eq_idx].sigma(u),
        );
        let mut len = 1;
        self.push_fx_spot_loadings(u, &mut out, &mut len);
        let g_d = (h_d_t - self.model.ir[d].h(u)) * self.model.ir[d].alpha(u);
        out[len] = (self.model.ir_factor_idx(d), g_d);
        (len + 1, out)
    }

    // The engine owns an immutable, validated model and equity index.
    fn equity_vol(&self, horizon: f64) -> CamImpliedEqVol<'_, T> {
        CamImpliedEqVol {
            model: &self.model,
            eq_idx: self.eq_idx,
            horizon,
        }
    }

    pub fn average_equity_variance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        self.equity_vol(t0).average_variance(expiry)
    }

    pub fn forward_equity_variance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        self.equity_vol(t0).forward_variance(expiry)
    }

    pub fn average_composite_variance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "composite variance requires 0 <= t0 <= T",
            )?;
            if self.equity_ccy_idx() == self.settlement_ccy_idx {
                return self.average_equity_variance(t0, expiry);
            }
            let h_d_t = self.model.ir[self.settlement_ccy_idx].h(expiry);
            let v = if expiry == t0 {
                let (len, load) = self.composite_forward_loadings(t0, h_d_t);
                self.sparse_inner(&load[..len], &load[..len])
            } else {
                let knots = self.model.collect_all_knots();
                let rate = self.model.max_rate_scale();
                integrate_avg_1d(t0, expiry, &knots, rate, |u| {
                    let (len, load) = self.composite_forward_loadings(u, h_d_t);
                    self.sparse_inner(&load[..len], &load[..len])
                })
            };
            checked_variance(v)
        })
    }

    pub fn composite_variance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "composite variance requires 0 <= t0 <= T",
            )?;
            let dt = expiry - t0;
            if dt <= 0.0 {
                Ok(T::zero())
            } else {
                checked_variance(self.average_composite_variance(t0, expiry)? * dt)
            }
        })
    }

    /// Exact quanto covariance $\mathrm{Cov}_{t_0, T}(\ln S_T^{\mathrm{fwd}}, \ln X_{i \to d, T}^{\mathrm{fwd}})$.
    pub fn quanto_covariance(&self, t0: f64, expiry: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, expiry, false, "quanto covariance requires 0 <= t0 <= T")?;
            let (i, d, dt) = (self.equity_ccy_idx(), self.settlement_ccy_idx, expiry - t0);
            if i == d || dt == 0.0 {
                return Ok(T::zero());
            }
            let (eq, ir_i) = (&self.model.eq[self.eq_idx], &self.model.ir[i]);
            let (h_i_t, h_d_t) = (ir_i.h(expiry), self.model.ir[d].h(expiry));
            let knots = self.model.collect_all_knots();
            let rate = self.model.max_rate_scale();
            let avg = integrate_avg_1d(t0, expiry, &knots, rate, |u| {
                let s_load = [
                    (self.model.eq_factor_idx(self.eq_idx), eq.sigma(u)),
                    (
                        self.model.ir_factor_idx(i),
                        (h_i_t - ir_i.h(u)) * ir_i.alpha(u),
                    ),
                ];
                let (x_len, x_load) = self.fx_forward_loadings(u, h_i_t, h_d_t);
                self.sparse_inner(&s_load, &x_load[..x_len])
            });
            Ok(avg * dt)
        })
    }

    pub fn implied_volatility(
        &self,
        t0: f64,
        expiry: f64,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| Ok(self.vol_and_average(t0, expiry, mode)?.0))
    }

    fn vol_and_average(
        &self,
        t0: f64,
        expiry: f64,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<(T, T)> {
        if let CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } = mode {
            cpos(fx_conversion_rate, "quanto fx_conversion_rate > 0")?;
        }
        if matches!(mode, CrossAssetLgmEqPayoffMode::Composite)
            && self.equity_ccy_idx() != self.settlement_ccy_idx
        {
            let avg = self.average_composite_variance(t0, expiry)?;
            let vol = if avg.val() > 0.0 {
                avg.sqrt()
            } else {
                T::zero()
            };
            Ok((vol, avg))
        } else {
            self.equity_vol(t0).vol_and_average(expiry)
        }
    }

    /// Closed-form option value on `[t0, expiry]` from explicit forward and discount factor
    /// (matching `QuantExt::AnalyticXAssetLgmEquityOptionEngine::value`).
    pub fn price_from_forward(
        &self,
        t0: f64,
        expiry: f64,
        eq_forward: T,
        discount: T,
        strike: T,
        is_call: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "price_from_forward requires 0 <= t0 <= expiry",
            )?;
            cpos(eq_forward, "equity forward > 0")?;
            cpos(discount, "discount factor > 0")?;
            cpos(strike, "option strike > 0")?;
            let dt = expiry - t0;
            let vol = self.equity_vol(t0).implied_vol(expiry)?;
            cfin(
                discount * black76_undiscounted(eq_forward, strike, vol, T::from_f64(dt), is_call),
                "equity option price",
            )
        })
    }

    fn fx_spot_i_to_d(&self, state: &[T]) -> CamResult<T> {
        let (i, d) = (self.equity_ccy_idx(), self.settlement_ccy_idx);
        if i == d {
            return Ok(T::one());
        }
        let mut log_fx = T::zero();
        if i > 0 {
            log_fx += cfin(state[self.model.fx_state_idx(i - 1)], "equity-ccy log FX")?;
        }
        if d > 0 {
            log_fx -= cfin(
                state[self.model.fx_state_idx(d - 1)],
                "settlement-ccy log FX",
            )?;
        }
        cpos(log_fx.exp(), "FX spot > 0")
    }

    /// Full conditional European option valuation on `[t0, expiry]` given CAM `state` at `t0`.
    #[allow(clippy::too_many_arguments)]
    pub fn valuation_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmEqValuation<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                t0,
                expiry,
                false,
                "equity option requires 0 <= t0 <= expiry",
            )?;
            req(
                curves.num_ir_curves() == self.model.num_currencies(),
                CrossAssetError::ComponentCountMismatch("curves count must equal num_currencies"),
            )?;
            req(
                state.len() == self.model.state_dim(),
                CrossAssetError::ParameterLengthMismatch("state length must equal state_dim"),
            )?;
            cpos(strike, "option strike > 0")?;

            let eq = &self.model.eq[self.eq_idx];
            let (i, d, dt) = (eq.currency_idx(), self.settlement_ccy_idx, expiry - t0);
            let spot_eq = cpos(
                state[self.model.eq_state_idx(self.eq_idx)].exp(),
                "equity spot > 0",
            )?;
            let z_i = cfin(state[self.model.ir_state_idx(i)], "eq-ccy IR state")?;
            let z_d = cfin(state[self.model.ir_state_idx(d)], "settle-ccy IR state")?;
            let fx_spot = self.fx_spot_i_to_d(state)?;

            let cond_df = |ccy: usize, zc: T| -> CamResult<T> {
                let pt = cpos(curves.ir_discount_factor(ccy, t0), "P(0, t0) > 0")?;
                let pm = cpos(curves.ir_discount_factor(ccy, expiry), "P(0, T) > 0")?;
                if dt == 0.0 {
                    return Ok(T::one());
                }
                let ir = &self.model.ir[ccy];
                let (ht, hm) = (ir.h(t0), ir.h(expiry));
                let dh = hm - ht;
                cpos(
                    (pm / pt) * (-dh * zc - dh * (hm + ht) * ir.zeta(t0) * 0.5).exp(),
                    "conditional discount factor > 0",
                )
            };

            let p_i = cond_df(i, z_i)?;
            let p_d = if d == i { p_i } else { cond_df(d, z_d)? };
            let q_fwd = cpos(eq.dividend_discount(expiry), "Q(0, T) > 0")?
                / cpos(eq.dividend_discount(t0), "Q(0, t0) > 0")?;

            let (vol, avg) = self.vol_and_average(t0, expiry, mode)?;
            let (eff_fwd, df, q_adj, scale) = match mode {
                CrossAssetLgmEqPayoffMode::Native => {
                    (spot_eq * q_fwd / p_i, p_i, T::one(), fx_spot)
                }
                CrossAssetLgmEqPayoffMode::Composite => {
                    (fx_spot * spot_eq * q_fwd / p_d, p_d, T::one(), T::one())
                }
                CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } => {
                    let q_adj = (-self.quanto_covariance(t0, expiry)?).exp();
                    (
                        (spot_eq * q_fwd / p_i) * q_adj,
                        p_d,
                        q_adj,
                        fx_conversion_rate,
                    )
                }
            };

            cpos(eff_fwd, "effective equity forward > 0")?;
            let undisc = black76_undiscounted(eff_fwd, strike, vol, T::from_f64(dt), is_call);
            Ok(CrossAssetLgmEqValuation {
                price: cfin(scale * df * undisc, "equity option price")?,
                effective_forward: eff_fwd,
                discount_factor: df,
                total_variance: cfin(avg * dt, "equity total variance")?,
                implied_vol: cfin(vol, "equity implied volatility")?,
                quanto_adjustment: q_adj,
            })
        })
    }

    pub fn valuation(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<CrossAssetLgmEqValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let x0 = self.model.initial_state();
            self.valuation_conditional(curves, 0.0, expiry, &x0, strike, is_call, mode)
        })
    }

    pub fn price(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        expiry: f64,
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            Ok(self.valuation(curves, expiry, strike, is_call, mode)?.price)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_conditional(
        &self,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        t0: f64,
        expiry: f64,
        state: &[T],
        strike: T,
        is_call: bool,
        mode: CrossAssetLgmEqPayoffMode<T>,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            Ok(self
                .valuation_conditional(curves, t0, expiry, state, strike, is_call, mode)?
                .price)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EqBsComponent;
    use ql_curves::FlatForwardCurve;

    fn native_engine() -> AnalyticCrossAssetLgmEqEngine {
        let ir = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.0).unwrap();
        let eq = EqBsComponent::constant(0, 1.0, 0.0, 0.2).unwrap();
        let model = CrossAssetModel::try_new(
            vec![ir],
            vec![],
            vec![],
            vec![],
            vec![eq],
            vec![],
            CrossAssetModel::identity_correlation(2),
        )
        .unwrap();
        AnalyticCrossAssetLgmEqEngine::try_native(model, 0).unwrap()
    }

    #[test]
    fn short_quadrature_panels_do_not_sample_the_next_volatility() {
        let knot = 1.0_f64;
        let avg = integrate_avg_1d(knot.next_down(), knot, &[knot], 1.0, |u| {
            if u < knot { 0.2 } else { 0.4 }
        });
        assert!((avg - 0.2_f64).abs() < 1e-14);
    }

    #[test]
    fn short_positive_equity_expiry_retains_time_value() {
        let engine = native_engine();
        let curve = FlatForwardCurve::new(Date(0), 0.0);
        let mode = CrossAssetLgmEqPayoffMode::Native;
        for dt in [0.0_f64, 1e-16, 1e-12] {
            let expected = 0.2 * dt.sqrt() / std::f64::consts::TAU.sqrt();
            let price = engine
                .price_from_forward(0.0, dt, 1.0, 1.0, 1.0, true)
                .unwrap();
            let value = engine.valuation(&[&curve], dt, 1.0, true, mode).unwrap();
            assert!((price - expected).abs() <= 1e-20);
            assert_eq!(price, value.price);
            assert!((value.total_variance - 0.04 * dt).abs() <= 1e-28);
        }
    }

    #[test]
    fn conditional_equity_rejects_nonrepresentable_states() {
        let engine = native_engine();
        let curve = FlatForwardCurve::new(Date(0), 0.0);
        let mut state = engine.model().initial_state();
        for log_spot in [-1000.0, 1000.0] {
            state[engine.model().eq_state_idx(0)] = log_spot;
            assert!(
                engine
                    .valuation_conditional(
                        &[&curve],
                        0.0,
                        1.0,
                        &state,
                        1.0,
                        true,
                        CrossAssetLgmEqPayoffMode::Native
                    )
                    .is_err()
            );
        }
    }
}
