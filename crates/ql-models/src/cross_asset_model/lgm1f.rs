//! Hagan 1-factor Linear Gaussian Markov (`LGM1F`) interest-rate parameterization
//! and closed-form bond option / Jamshidian swaption pricing.

use super::CrossAssetError;
use crate::HwBondCashflow;
use crate::hull_white::forward_bond_option::price_gaussian_coupon_bond_option_core;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::decay_ratio;

pub(crate) fn validate_knot_times(times: &[f64]) -> Result<(), CrossAssetError> {
    if times.iter().any(|t| !t.is_finite() || *t <= 0.0) {
        return Err(CrossAssetError::InvalidKnotTimes(
            "knot times must be finite and strictly positive",
        ));
    }
    if times.windows(2).any(|w| w[1] <= w[0]) {
        return Err(CrossAssetError::InvalidKnotTimes(
            "knot times must be strictly increasing",
        ));
    }
    Ok(())
}

pub(crate) fn normalize_piecewise_values<T: Real>(
    times: &[f64],
    mut values: Vec<T>,
    label: &'static str,
) -> Result<Vec<T>, CrossAssetError> {
    if values.is_empty() {
        return Err(CrossAssetError::ParameterLengthMismatch(label));
    }
    if values.iter().any(|v| !v.all_lanes_finite()) {
        return Err(CrossAssetError::NonFiniteInput(label));
    }
    if values.len() == times.len() + 1 {
        return Ok(values);
    }
    if !times.is_empty() && values.len() == times.len() {
        let tail = *values.last().unwrap();
        values.push(tail);
        return Ok(values);
    }
    Err(CrossAssetError::ParameterLengthMismatch(label))
}

pub(crate) fn merge_sorted_knots(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut merged = Vec::with_capacity(a.len() + b.len());
    let (mut ia, mut ib) = (0, 0);
    while ia < a.len() || ib < b.len() {
        let next = match (a.get(ia), b.get(ib)) {
            (Some(&ta), Some(&tb)) => {
                if (ta - tb).abs() <= 1e-13 * (1.0 + ta.abs().max(tb.abs())) {
                    ia += 1;
                    ib += 1;
                    ta
                } else if ta < tb {
                    ia += 1;
                    ta
                } else {
                    ib += 1;
                    tb
                }
            }
            (Some(&ta), None) => {
                ia += 1;
                ta
            }
            (None, Some(&tb)) => {
                ib += 1;
                tb
            }
            (None, None) => unreachable!(),
        };
        if merged
            .last()
            .is_none_or(|&prev: &f64| next - prev > 1e-13 * (1.0 + prev.abs().max(next.abs())))
        {
            merged.push(next);
        }
    }
    merged
}

#[inline]
pub(crate) fn eval_piecewise_at<T: Copy>(times: &[f64], values: &[T], t: f64) -> T {
    let idx = times.partition_point(|&knot| knot <= t);
    values[idx.min(values.len() - 1)]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LgmSegment<T: Real = f64> {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) h_start: T,
    pub(crate) hprime_start: T,
    pub(crate) kappa: T,
    pub(crate) alpha_start: T,
    pub(crate) alpha_rate: T,
    pub(crate) zeta_start: T,
}

/// Piecewise 1-factor Linear Gaussian Markov (`LGM1F`) interest-rate parameterization.
///
/// Under the domestic LGM numeraire measure $\mathbb{Q}^N$, the state process satisfies
/// $dz(t) = \alpha(t)\,dW^N(t)$ with $z(0) = 0$, $H(0) = 0$, $H'(t) > 0$, and
/// $\zeta(t) = \int_0^t \alpha(u)^2\,du$.
#[derive(Clone, Debug, PartialEq)]
pub struct IrLgm1fParametrization<T: Real = f64> {
    times: Vec<f64>,
    pub(crate) segments: Vec<LgmSegment<T>>,
}

impl<T: Real> IrLgm1fParametrization<T> {
    /// Constant-parameter Hull-White 1F adaptor $(\kappa, \sigma_{\mathrm{HW}})$.
    pub fn from_hull_white_constant(reversion: T, hw_sigma: T) -> Result<Self, CrossAssetError> {
        Self::from_hull_white_piecewise(Vec::new(), vec![reversion], vec![hw_sigma])
    }

    /// Piecewise-constant Hull-White 1F adaptor $(\kappa(t), \sigma_{\mathrm{HW}}(t))$ on `times`.
    ///
    /// `reversions` and `hw_sigmas` may have length `times.len() + 1` (covering
    /// $[0, t_1), \dots, [t_K, \infty)$) or, when `times` is non-empty, length `times.len()`
    /// with flat right-extrapolation beyond the last knot.
    pub fn from_hull_white_piecewise(
        times: Vec<f64>,
        reversions: Vec<T>,
        hw_sigmas: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        Self::from_hull_white_grids(&times, reversions, &times, hw_sigmas)
    }

    /// Piecewise-constant Hull-White 1F adaptor with independent reversion and volatility knot grids.
    pub fn from_hull_white_grids(
        reversion_times: &[f64],
        reversions: Vec<T>,
        sigma_times: &[f64],
        hw_sigmas: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_knot_times(reversion_times)?;
            validate_knot_times(sigma_times)?;
            let reversions =
                normalize_piecewise_values(reversion_times, reversions, "LGM1F reversions")?;
            let hw_sigmas =
                normalize_piecewise_values(sigma_times, hw_sigmas, "LGM1F Hull-White sigmas")?;
            if hw_sigmas.iter().any(|s| s.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(
                    "Hull-White sigma must be non-negative",
                ));
            }
            let times = merge_sorted_knots(reversion_times, sigma_times);
            let n_seg = times.len() + 1;
            let mut segments = Vec::with_capacity(n_seg);
            let mut h_curr = T::zero();
            let mut hprime_curr = T::one();
            let mut zeta_curr = T::zero();

            for m in 0..n_seg {
                let start = if m == 0 { 0.0 } else { times[m - 1] };
                let end = if m < times.len() {
                    times[m]
                } else {
                    f64::INFINITY
                };
                let probe = if end.is_finite() {
                    0.5 * (start + end)
                } else {
                    start + 1.0
                };
                let kappa = eval_piecewise_at(reversion_times, &reversions, probe);
                let sigma = eval_piecewise_at(sigma_times, &hw_sigmas, probe);
                let alpha_start = sigma / hprime_curr;
                if !alpha_start.all_lanes_finite()
                    || !h_curr.all_lanes_finite()
                    || !zeta_curr.all_lanes_finite()
                {
                    return Err(CrossAssetError::NonFiniteInput(
                        "non-finite LGM1F Hull-White conversion",
                    ));
                }
                segments.push(LgmSegment {
                    start,
                    end,
                    h_start: h_curr,
                    hprime_start: hprime_curr,
                    kappa,
                    alpha_start,
                    alpha_rate: kappa,
                    zeta_start: zeta_curr,
                });
                if end.is_finite() {
                    let dt = end - start;
                    h_curr += hprime_curr * decay_ratio(kappa * dt) * dt;
                    zeta_curr += alpha_start * alpha_start * decay_ratio(-kappa * (2.0 * dt)) * dt;
                    hprime_curr *= (-kappa * dt).exp();
                    if !hprime_curr.all_lanes_finite() || hprime_curr.val() <= 0.0 {
                        return Err(CrossAssetError::NonIncreasingH(
                            "H'(t) underflowed or overflowed in Hull-White conversion",
                        ));
                    }
                }
            }

            Ok(Self { times, segments })
        })
    }

    /// Constant-parameter LGM1F model with constant reversion $\kappa$ and constant $\alpha$.
    pub fn from_lgm_constant(reversion: T, alpha: T) -> Result<Self, CrossAssetError> {
        Self::from_lgm_piecewise(Vec::new(), vec![reversion], vec![alpha])
    }

    /// Piecewise-constant $(\kappa(t), \alpha(t))$ LGM1F parameterization on `times`.
    pub fn from_lgm_piecewise(
        times: Vec<f64>,
        reversions: Vec<T>,
        alphas: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        Self::from_lgm_grids(&times, reversions, &times, alphas)
    }

    /// Piecewise-constant $(\kappa(t), \alpha(t))$ LGM1F parameterization on separate knot grids.
    pub fn from_lgm_grids(
        reversion_times: &[f64],
        reversions: Vec<T>,
        alpha_times: &[f64],
        alphas: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_knot_times(reversion_times)?;
            validate_knot_times(alpha_times)?;
            let reversions =
                normalize_piecewise_values(reversion_times, reversions, "LGM1F reversions")?;
            let alphas = normalize_piecewise_values(alpha_times, alphas, "LGM1F alphas")?;
            if alphas.iter().any(|a| a.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(
                    "LGM1F alpha must be non-negative",
                ));
            }
            let times = merge_sorted_knots(reversion_times, alpha_times);
            let n_seg = times.len() + 1;
            let mut segments = Vec::with_capacity(n_seg);
            let mut h_curr = T::zero();
            let mut hprime_curr = T::one();
            let mut zeta_curr = T::zero();

            for m in 0..n_seg {
                let start = if m == 0 { 0.0 } else { times[m - 1] };
                let end = if m < times.len() {
                    times[m]
                } else {
                    f64::INFINITY
                };
                let probe = if end.is_finite() {
                    0.5 * (start + end)
                } else {
                    start + 1.0
                };
                let kappa = eval_piecewise_at(reversion_times, &reversions, probe);
                let alpha = eval_piecewise_at(alpha_times, &alphas, probe);
                segments.push(LgmSegment {
                    start,
                    end,
                    h_start: h_curr,
                    hprime_start: hprime_curr,
                    kappa,
                    alpha_start: alpha,
                    alpha_rate: T::zero(),
                    zeta_start: zeta_curr,
                });
                if end.is_finite() {
                    let dt = end - start;
                    h_curr += hprime_curr * decay_ratio(kappa * dt) * dt;
                    zeta_curr += alpha * alpha * dt;
                    hprime_curr *= (-kappa * dt).exp();
                    if !hprime_curr.all_lanes_finite() || hprime_curr.val() <= 0.0 {
                        return Err(CrossAssetError::NonIncreasingH(
                            "H'(t) underflowed or overflowed in LGM1F grid construction",
                        ));
                    }
                }
            }

            Ok(Self { times, segments })
        })
    }

    /// Direct piecewise-linear $H(t)$ and piecewise-constant $\alpha(t)$ parameterization.
    ///
    /// `times` ($0 < t_1 < \dots < t_K$) and `h_knots` ($0 < H(t_1) < \dots < H(t_K)$) must have
    /// equal non-empty length with $H(0) = 0$ implicit and linear extrapolation at the final
    /// positive slope beyond $t_K$. `alpha_values` may have length $K$ or $K + 1$.
    pub fn from_h_knots(
        times: Vec<f64>,
        h_knots: Vec<T>,
        alpha_values: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if times.is_empty() {
                return Err(CrossAssetError::InvalidKnotTimes(
                    "direct H-knot parameterization requires at least one positive knot",
                ));
            }
            validate_knot_times(&times)?;
            if h_knots.len() != times.len() {
                return Err(CrossAssetError::ParameterLengthMismatch(
                    "h_knots must have the same length as times",
                ));
            }
            if h_knots.iter().any(|h| !h.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput("LGM1F h_knots"));
            }
            if h_knots[0].val() <= 0.0 || h_knots.windows(2).any(|w| w[1].val() <= w[0].val()) {
                return Err(CrossAssetError::NonIncreasingH(
                    "h_knots must be strictly positive and strictly increasing",
                ));
            }
            let alphas = normalize_piecewise_values(&times, alpha_values, "LGM1F alpha_values")?;
            if alphas.iter().any(|a| a.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(
                    "LGM1F alpha_values must be non-negative",
                ));
            }

            let k_len = times.len();
            let mut segments = Vec::with_capacity(k_len + 1);
            let mut zeta_curr = T::zero();
            let mut last_slope = T::one();

            for m in 0..k_len {
                let start = if m == 0 { 0.0 } else { times[m - 1] };
                let end = times[m];
                let dt = end - start;
                let h_start = if m == 0 { T::zero() } else { h_knots[m - 1] };
                let slope = (h_knots[m] - h_start) / dt;
                let alpha = alphas[m];
                segments.push(LgmSegment {
                    start,
                    end,
                    h_start,
                    hprime_start: slope,
                    kappa: T::zero(),
                    alpha_start: alpha,
                    alpha_rate: T::zero(),
                    zeta_start: zeta_curr,
                });
                zeta_curr += alpha * alpha * dt;
                last_slope = slope;
            }

            segments.push(LgmSegment {
                start: times[k_len - 1],
                end: f64::INFINITY,
                h_start: h_knots[k_len - 1],
                hprime_start: last_slope,
                kappa: T::zero(),
                alpha_start: alphas[k_len],
                alpha_rate: T::zero(),
                zeta_start: zeta_curr,
            });

            Ok(Self { times, segments })
        })
    }

    /// Interior positive knot times $0 < t_1 < \dots < t_K$.
    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        &self.times
    }

    #[inline]
    fn segment_at(&self, t: f64) -> &LgmSegment<T> {
        let idx = self.times.partition_point(|&knot| knot <= t);
        &self.segments[idx]
    }

    /// Evaluates $H(t)$ for $t \ge 0$ ($H(0) = 0$).
    #[inline]
    pub fn h(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let seg = self.segment_at(t);
        let tau = t - seg.start;
        if tau == 0.0 {
            seg.h_start
        } else {
            seg.h_start + seg.hprime_start * decay_ratio(seg.kappa * tau) * tau
        }
    }

    /// Evaluates $H'(t) > 0$ for $t \ge 0$.
    #[inline]
    pub fn h_prime(&self, t: f64) -> T {
        let t_clamped = t.max(0.0);
        let seg = self.segment_at(t_clamped);
        let tau = t_clamped - seg.start;
        if tau == 0.0 {
            seg.hprime_start
        } else {
            seg.hprime_start * (-seg.kappa * tau).exp()
        }
    }

    /// Evaluates $\alpha(t) \ge 0$ (right-continuous at knots).
    #[inline]
    pub fn alpha(&self, t: f64) -> T {
        let t_clamped = t.max(0.0);
        let seg = self.segment_at(t_clamped);
        let tau = t_clamped - seg.start;
        if tau == 0.0
            || (seg.alpha_rate.val() == 0.0 && !seg.alpha_rate.has_nonzero_derivative_lanes())
        {
            seg.alpha_start
        } else {
            seg.alpha_start * (seg.alpha_rate * tau).exp()
        }
    }

    /// Equivalent Hull-White short-rate volatility $\sigma_{\mathrm{HW}}(t) = H'(t)\alpha(t)$.
    #[inline]
    pub fn hull_white_sigma(&self, t: f64) -> T {
        self.h_prime(t) * self.alpha(t)
    }

    /// Piecewise mean reversion $\kappa(t) = -H''(t)/H'(t)$.
    #[inline]
    pub fn kappa(&self, t: f64) -> T {
        self.segment_at(t.max(0.0)).kappa
    }

    /// Evaluates $\zeta(t) = \int_0^t \alpha(u)^2\,du$ for $t \ge 0$.
    #[inline]
    pub fn zeta(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let seg = self.segment_at(t);
        let tau = t - seg.start;
        if tau == 0.0 {
            seg.zeta_start
        } else {
            seg.zeta_start
                + seg.alpha_start
                    * seg.alpha_start
                    * decay_ratio(-seg.alpha_rate * (2.0 * tau))
                    * tau
        }
    }

    /// Evaluates $\sqrt{\zeta(t)}$ while preserving right-hand volatility tangent lanes at $\alpha = 0$.
    #[inline]
    pub fn sqrt_zeta(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let z = self.zeta(t);
        if z.val() > 0.0 {
            return z.sqrt();
        }
        let end_idx = self.times.partition_point(|&knot| knot < t);
        let mut active_term: Option<T> = None;
        for seg in self
            .segments
            .iter()
            .take(end_idx.min(self.segments.len() - 1) + 1)
        {
            let dt = t.min(seg.end) - seg.start;
            if dt > 0.0 && seg.alpha_start.has_nonzero_derivative_lanes() {
                if active_term.is_some() {
                    return z.sqrt();
                }
                let unit_var = decay_ratio(-seg.alpha_rate * (2.0 * dt)) * dt;
                active_term = Some(seg.alpha_start * unit_var.sqrt());
            }
        }
        active_term.unwrap_or_else(|| z.sqrt())
    }

    /// Domestic LGM numeraire $N(t, z_t) = \frac{1}{P(0, t)}\exp\bigl(H(t)z_t + \tfrac{1}{2}H(t)^2\zeta(t)\bigr)$.
    #[inline]
    pub fn numeraire(&self, curve: &impl YieldTermStructure<T>, t: f64, z_t: T) -> T {
        if t <= 0.0 {
            return T::one();
        }
        let ht = self.h(t);
        let zt = self.zeta(t);
        (ht * z_t + T::from_f64(0.5) * ht * ht * zt).exp() / curve.discount_factor(t)
    }

    /// Checked domestic LGM numeraire rejecting negative or non-finite times.
    pub fn try_numeraire(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        z_t: T,
    ) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "numeraire time t must be finite and >= 0",
                ));
            }
            if !z_t.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput("LGM1F state z_t"));
            }
            Ok(self.numeraire(curve, t, z_t))
        })
    }

    /// Conditional zero-coupon bond price
    /// $P(t, T; z_t) = \frac{P(0, T)}{P(0, t)}\exp\bigl(-(H(T)-H(t))z_t - \tfrac{1}{2}(H(T)^2-H(t)^2)\zeta(t)\bigr)$.
    #[inline]
    pub fn discount_bond(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_t: T,
    ) -> T {
        if (big_t - t).abs() <= 1e-15 {
            return T::one();
        }
        let ht = self.h(t);
        let h_big_t = self.h(big_t);
        let dh = h_big_t - ht;
        let h2_diff = dh * (h_big_t + ht);
        let zt = self.zeta(t);
        (curve.discount_factor(big_t) / curve.discount_factor(t))
            * (-dh * z_t - T::from_f64(0.5) * h2_diff * zt).exp()
    }

    /// Checked conditional zero-coupon bond price requiring $0 \le t \le T$.
    pub fn try_discount_bond(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_t: T,
    ) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || !big_t.is_finite() || t < 0.0 || big_t < t {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "discount_bond requires 0 <= t <= T",
                ));
            }
            if !z_t.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput("LGM1F state z_t"));
            }
            Ok(self.discount_bond(curve, t, big_t, z_t))
        })
    }

    /// Numeraire-deflated bond $P(t, T; z_t) / N(t, z_t) = P(0, T)\exp\bigl(-H(T)z_t - \tfrac{1}{2}H(T)^2\zeta(t)\bigr)$.
    #[inline]
    pub fn reduced_discount_bond(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_t: T,
    ) -> T {
        let h_big_t = self.h(big_t);
        curve.discount_factor(big_t)
            * (-h_big_t * z_t - T::from_f64(0.5) * h_big_t * h_big_t * self.zeta(t)).exp()
    }

    /// Instantaneous short rate $r(t, z_t) = f(0, t) + H'(t) z_t + H(t) H'(t) \zeta(t)$.
    #[inline]
    pub fn short_rate(&self, curve: &impl YieldTermStructure<T>, t: f64, z_t: T) -> T {
        let hp = self.h_prime(t);
        curve.instantaneous_forward(t) + hp * z_t + self.h(t) * hp * self.zeta(t)
    }

    /// European option on a zero-coupon bond $P(\text{expiry}, \text{bond\_maturity})$.
    pub fn zcb_option(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        bond_maturity: f64,
        strike: T,
        is_call: bool,
    ) -> Result<T, CrossAssetError> {
        price_lgm1f_zcb_option(self, curve, expiry, bond_maturity, strike, is_call)
    }

    /// Jamshidian European option on a coupon-bearing bond.
    #[allow(clippy::too_many_arguments)]
    pub fn coupon_bond_option(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        settlement: f64,
        cashflow_times: &[f64],
        cashflow_amounts: &[T],
        strike: T,
        is_call: bool,
    ) -> Result<T, CrossAssetError> {
        price_lgm1f_coupon_bond_option(
            self,
            curve,
            expiry,
            settlement,
            cashflow_times,
            cashflow_amounts,
            strike,
            is_call,
        )
    }

    /// Jamshidian European payer/receiver swaption.
    #[allow(clippy::too_many_arguments)]
    pub fn european_swaption(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        swap_start: f64,
        payment_times: &[f64],
        accruals: &[f64],
        fixed_rate: T,
        is_payer: bool,
    ) -> Result<T, CrossAssetError> {
        price_lgm1f_european_swaption(
            self,
            curve,
            expiry,
            swap_start,
            payment_times,
            accruals,
            fixed_rate,
            is_payer,
        )
    }
}

pub(crate) fn zcb_option_from_factors<T: Real>(
    pe: T,
    pm: T,
    strike: T,
    sigma_p: T,
    is_call: bool,
) -> T {
    if sigma_p.val() <= 0.0 {
        let intrinsic = if is_call {
            pm - strike * pe
        } else {
            strike * pe - pm
        };
        if intrinsic.val() != 0.0 {
            return intrinsic.max_val(T::zero());
        }
        let kink = (T::one() + intrinsic).powf(f64::NAN) - T::one();
        if sigma_p.val() == 0.0 {
            return pm * (sigma_p - sigma_p * sigma_p * sigma_p / 24.0)
                / std::f64::consts::TAU.sqrt()
                + kink;
        }
        return kink;
    }
    let h = ((pm / (pe * strike)).ln() + T::from_f64(0.5) * sigma_p * sigma_p) / sigma_p;
    if is_call {
        pm * h.norm_cdf() - strike * pe * (h - sigma_p).norm_cdf()
    } else {
        strike * pe * (-h + sigma_p).norm_cdf() - pm * (-h).norm_cdf()
    }
}

/// Closed-form European option price on $P(\text{expiry}, \text{bond\_maturity})$ under `LGM1F`.
pub fn price_lgm1f_zcb_option<T: Real>(
    model: &IrLgm1fParametrization<T>,
    curve: &impl YieldTermStructure<T>,
    expiry: f64,
    bond_maturity: f64,
    strike: T,
    is_call: bool,
) -> Result<T, CrossAssetError> {
    price_lgm1f_forward_zcb_option(model, curve, expiry, expiry, bond_maturity, strike, is_call)
}

/// Closed-form European option at `expiry` to exchange $P(\text{bond\_start}, \text{bond\_maturity})$
/// for `strike` units of $P(\text{expiry}, \text{bond\_start})$ ($0 \le \text{expiry} \le \text{bond\_start} < \text{bond\_maturity}$).
pub fn price_lgm1f_forward_zcb_option<T: Real>(
    model: &IrLgm1fParametrization<T>,
    curve: &impl YieldTermStructure<T>,
    expiry: f64,
    bond_start: f64,
    bond_maturity: f64,
    strike: T,
    is_call: bool,
) -> Result<T, CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !expiry.is_finite()
            || !bond_start.is_finite()
            || !bond_maturity.is_finite()
            || expiry < 0.0
            || bond_start < expiry
            || bond_maturity <= bond_start
        {
            return Err(CrossAssetError::InvalidTimeWindow(
                "ZCB option requires 0 <= expiry <= bond_start < bond_maturity",
            ));
        }
        if !strike.all_lanes_finite() || strike.val() <= 0.0 {
            return Err(CrossAssetError::NonFiniteInput(
                "ZCB option strike must be finite and strictly positive",
            ));
        }
        let ps = curve.discount_factor(bond_start);
        let pm = curve.discount_factor(bond_maturity);
        if !ps.all_lanes_finite() || ps.val() <= 0.0 || !pm.all_lanes_finite() || pm.val() <= 0.0 {
            return Err(CrossAssetError::NonFiniteInput(
                "ZCB option discount factors",
            ));
        }
        let sigma_p = (model.h(bond_maturity) - model.h(bond_start)) * model.sqrt_zeta(expiry);
        Ok(zcb_option_from_factors(ps, pm, strike, sigma_p, is_call))
    })
}

/// Closed-form Jamshidian price of a European call/put on a coupon-bearing bond under `LGM1F`,
/// with exact implicit-function-theorem (`IFT`) root lifting for `Dual`, `Dual2`, and `TapeVar`.
#[allow(clippy::too_many_arguments)]
pub fn price_lgm1f_coupon_bond_option<T: Real>(
    model: &IrLgm1fParametrization<T>,
    curve: &impl YieldTermStructure<T>,
    expiry: f64,
    settlement: f64,
    cashflow_times: &[f64],
    cashflow_amounts: &[T],
    strike: T,
    is_call: bool,
) -> Result<T, CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !expiry.is_finite()
            || !settlement.is_finite()
            || expiry < 0.0
            || settlement < expiry
            || cashflow_times.is_empty()
        {
            return Err(CrossAssetError::InvalidTimeWindow(
                "coupon-bond option requires 0 <= expiry <= settlement and non-empty cashflows",
            ));
        }
        if cashflow_times.len() != cashflow_amounts.len() {
            return Err(CrossAssetError::ParameterLengthMismatch(
                "cashflow_times and cashflow_amounts must have equal length",
            ));
        }
        if !strike.all_lanes_finite() {
            return Err(CrossAssetError::NonFiniteInput("coupon-bond option strike"));
        }
        let start_discount = curve.discount_factor(settlement);
        let mut flows = Vec::with_capacity(cashflow_times.len());
        for (&t_cf, &amt) in cashflow_times.iter().zip(cashflow_amounts.iter()) {
            flows.push(HwBondCashflow {
                payment_time: t_cf,
                discount: curve.discount_factor(t_cf),
                amount: amt,
            });
        }
        let sqrt_zeta = model.sqrt_zeta(expiry);
        let h_settle = model.h(settlement);
        Ok(price_gaussian_coupon_bond_option_core(
            settlement,
            start_discount,
            &flows,
            strike,
            is_call,
            |payment_time| (model.h(payment_time) - h_settle) * sqrt_zeta,
        )?)
    })
}

/// Closed-form Jamshidian European payer/receiver swaption price under `LGM1F`,
/// with exact `IFT` root lifting for `Dual`, `Dual2`, and `TapeVar`.
#[allow(clippy::too_many_arguments)]
pub fn price_lgm1f_european_swaption<T: Real>(
    model: &IrLgm1fParametrization<T>,
    curve: &impl YieldTermStructure<T>,
    expiry: f64,
    swap_start: f64,
    payment_times: &[f64],
    accruals: &[f64],
    fixed_rate: T,
    is_payer: bool,
) -> Result<T, CrossAssetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if payment_times.is_empty() {
            return Ok(T::zero());
        }
        if !expiry.is_finite() || !swap_start.is_finite() || expiry < 0.0 || swap_start < expiry {
            return Err(CrossAssetError::InvalidTimeWindow(
                "swaption requires 0 <= expiry <= swap_start",
            ));
        }
        if payment_times.len() != accruals.len() {
            return Err(CrossAssetError::ParameterLengthMismatch(
                "swaption payment_times and accruals must have equal length",
            ));
        }
        if payment_times
            .iter()
            .any(|&t| !t.is_finite() || t <= swap_start)
            || payment_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(CrossAssetError::InvalidTimeWindow(
                "swaption payment_times must be strictly increasing and > swap_start",
            ));
        }
        if accruals.iter().any(|&tau| !tau.is_finite() || tau <= 0.0) {
            return Err(CrossAssetError::NonFiniteInput(
                "swaption accruals must be finite and positive",
            ));
        }
        if !fixed_rate.all_lanes_finite() {
            return Err(CrossAssetError::NonFiniteInput("swaption fixed_rate"));
        }

        let sqrt_zeta = model.sqrt_zeta(expiry);
        price_swaption_with_sqrt_zeta(
            model,
            curve,
            swap_start,
            payment_times,
            accruals,
            fixed_rate,
            is_payer,
            sqrt_zeta,
        )
    })
}

/// Internal Jamshidian swaption evaluator parameterized directly by $\nu = \sqrt{\zeta(\text{expiry})}$,
/// reused by both [`price_lgm1f_european_swaption`] and `calibrate_cam_ir_lgm1f_swaptions`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn price_swaption_with_sqrt_zeta<T: Real>(
    model: &IrLgm1fParametrization<T>,
    curve: &impl YieldTermStructure<T>,
    swap_start: f64,
    payment_times: &[f64],
    accruals: &[f64],
    fixed_rate: T,
    is_payer: bool,
    sqrt_zeta: T,
) -> Result<T, CrossAssetError> {
    let start_discount = curve.discount_factor(swap_start);
    let h_start = model.h(swap_start);
    let n = payment_times.len();

    if fixed_rate.val() >= 0.0 {
        let mut flows = Vec::with_capacity(n);
        for i in 0..n {
            let tau = accruals[i];
            let amount = if i + 1 == n {
                fixed_rate * tau + T::one()
            } else {
                fixed_rate * tau
            };
            flows.push(HwBondCashflow {
                payment_time: payment_times[i],
                discount: curve.discount_factor(payment_times[i]),
                amount,
            });
        }
        return Ok(price_gaussian_coupon_bond_option_core(
            swap_start,
            start_discount,
            &flows,
            T::one(),
            !is_payer,
            |payment_time| (model.h(payment_time) - h_start) * sqrt_zeta,
        )?);
    }

    // Negative fixed-rate Jamshidian fallback (valid whenever the coupon bond remains monotone).
    let mut diff = -start_discount;
    let mut terms: Vec<(T, T)> = Vec::with_capacity(n);
    for i in 0..n {
        let tm = payment_times[i];
        let tau = accruals[i];
        let ci = if i + 1 == n {
            fixed_rate * tau + T::one()
        } else {
            fixed_rate * tau
        };
        let pm = curve.discount_factor(tm);
        let pv = ci * pm;
        let vol = (model.h(tm) - h_start) * sqrt_zeta;
        diff += pv;
        terms.push((pv, vol));
    }

    let intrinsic = || {
        if is_payer {
            (-diff).max_val(T::zero())
        } else {
            diff.max_val(T::zero())
        }
    };
    if sqrt_zeta.val() <= 0.0
        || terms
            .iter()
            .all(|&(pv, vol)| vol.val() == 0.0 || pv.val() == 0.0)
    {
        return Ok(intrinsic());
    }

    let scale = |z: f64| -> f64 {
        terms
            .iter()
            .filter(|&&(pv, _)| pv.val() != 0.0)
            .map(|&(_, vol)| {
                let v = vol.val();
                -v * (z + 0.5 * v)
            })
            .fold(0.0_f64, f64::max)
    };
    let f_primal = |z: f64| -> f64 {
        let sc = scale(z);
        if sc < 0.25 {
            terms.iter().fold(diff.val(), |acc, &(pv, vol)| {
                let v = vol.val();
                pv.val().mul_add((-v * (z + 0.5 * v)).exp_m1(), acc)
            }) * (-sc).exp()
        } else {
            let mut sum = -start_discount.val() * (-sc).exp();
            for &(pv, vol) in &terms {
                let p = pv.val();
                if p != 0.0 {
                    let v = vol.val();
                    sum += p * (-v * (z + 0.5 * v) - sc).exp();
                }
            }
            sum
        }
    };

    let v_max = terms
        .iter()
        .map(|&(_, vol)| vol.val().abs())
        .fold(0.0_f64, f64::max);
    let bound = (56.0 + 2.0 * v_max).max(128.0);
    let f0 = f_primal(0.0);
    let root = if f0 == 0.0 {
        0.0
    } else {
        let sign = f0.signum();
        let mut prev = 0.0_f64;
        let mut edge = 1.0_f64.min(bound);
        while f_primal(edge * sign) * sign > 0.0 && edge < bound {
            prev = edge;
            edge = (edge * 2.0).min(bound);
        }
        if f_primal(edge * sign) * sign > 0.0 {
            return Ok(intrinsic());
        }
        let a = (prev * sign).min(edge * sign);
        let b = (prev * sign).max(edge * sign);
        ql_math::brent_solve(f_primal, a, b, 1e-14, 200)?
    };

    let sc = scale(root);
    let z0_t = T::from_f64(root);
    let mut slope = T::zero();
    let mut curvature = 0.0_f64;
    for &(pv, vol) in &terms {
        let w = pv * (-vol * (z0_t + vol * 0.5) - sc).exp();
        slope -= w * vol;
        curvature += w.val() * vol.val() * vol.val();
    }
    let residual = |z: T| {
        if sc < 0.25 {
            terms.iter().fold(diff, |acc, &(pv, vol)| {
                pv.mul_add((-vol * (z + vol * 0.5)).exp_m1(), acc)
            }) * (-sc).exp()
        } else {
            terms
                .iter()
                .fold(-start_discount * (-sc).exp(), |acc, &(pv, vol)| {
                    acc + pv * (-vol * (z + vol * 0.5) - sc).exp()
                })
        }
    };
    let z_star = ql_ad::try_ift_lift_1d(root, residual, slope, curvature)
        .map_err(|_| CrossAssetError::Math(ql_math::MathError::Singular))?;

    let time_value = terms.iter().fold(T::zero(), |acc, &(pv, vol)| {
        pv.mul_add(gaussian_interval(z_star, vol), acc)
    });
    let total = if is_payer {
        (-diff).mul_add((-z_star).norm_cdf(), time_value)
    } else {
        diff.mul_add(z_star.norm_cdf(), time_value)
    };
    Ok(total)
}

#[inline]
fn gaussian_interval<T: Real>(z: T, v: T) -> T {
    let mid = z + v * 0.5;
    if mid.val().abs() < 37.0 && v.val().abs() * (1.0 + mid.val().abs()) < 0.01 {
        let h = v * v;
        let x = mid * mid;
        mid.norm_pdf()
            * v
            * (T::one() + h * ((x - 1.0) / 24.0 + h * (x * x - x * 6.0 + 3.0) / 1920.0))
    } else if z.val() > 0.0 {
        (-z).norm_cdf() - (-(z + v)).norm_cdf()
    } else {
        (z + v).norm_cdf() - z.norm_cdf()
    }
}
