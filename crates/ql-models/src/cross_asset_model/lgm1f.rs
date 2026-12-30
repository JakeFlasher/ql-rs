//! Hagan 1-factor Linear Gaussian Markov (`LGM1F`) interest-rate parameterization
//! and closed-form bond option / Jamshidian swaption pricing.

use super::{CrossAssetError, IntegrationNode};
use crate::HwBondCashflow;
use crate::hull_white::{
    forward_bond_option::price_gaussian_coupon_bond_option_core, zcb_option_from_factors,
};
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
                if ta == tb {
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
        merged.push(next);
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

impl<T: Real> LgmSegment<T> {
    fn interval_moment(&self, start: f64, end: f64, standard_deviation: bool) -> T {
        let (alpha, k, dt) = (self.alpha_start, self.alpha_rate, end - start);
        if dt <= 0. || (alpha.val() == 0. && !alpha.has_nonzero_derivative_lanes()) {
            return T::zero();
        }
        let offset = start - self.start;
        if !standard_deviation
            && (1e-100..=1e100).contains(&alpha.val().abs())
            && (end - self.start) * k.val().abs() < 100.
        {
            let at_start = if offset == 0. || (k.val() == 0. && !k.has_nonzero_derivative_lanes()) {
                alpha
            } else {
                alpha * (k * offset).exp()
            };
            return at_start * at_start * decay_ratio(-k * dt * 2.) * dt;
        }

        // Scale at the larger endpoint, keeping exp(k t) in its own
        // exponent until it multiplies the volatility and the clock.
        let (growth, decay) = if k.val() > 0. {
            (k * (end - self.start), k)
        } else {
            (k * offset, -k)
        };
        let ratio = decay_ratio(decay * dt * 2.);
        let weight = ql_ad::ScaledJetCoeff::from_log_product(1., growth.val());
        let local = (growth - growth.val()).exp();
        if standard_deviation {
            T::sum_products(&[(weight * dt.sqrt(), [alpha, local, ratio.sqrt()])])
        } else {
            T::sum_products(&[(weight * weight * dt, [alpha, alpha, local, local, ratio])])
        }
    }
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
        Self::from_grids(reversion_times, reversions, sigma_times, hw_sigmas, true)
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
        Self::from_grids(reversion_times, reversions, alpha_times, alphas, false)
    }

    fn from_grids(
        reversion_times: &[f64],
        reversions: Vec<T>,
        vol_times: &[f64],
        vols: Vec<T>,
        hull_white: bool,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_knot_times(reversion_times)?;
            validate_knot_times(vol_times)?;
            let reversions =
                normalize_piecewise_values(reversion_times, reversions, "LGM1F reversions")?;
            let label = if hull_white {
                "LGM1F Hull-White sigmas"
            } else {
                "LGM1F alphas"
            };
            let vols = normalize_piecewise_values(vol_times, vols, label)?;
            if vols.iter().any(|a| a.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(if hull_white {
                    "Hull-White sigma must be non-negative"
                } else {
                    "LGM1F alpha must be non-negative"
                }));
            }
            let times = merge_sorted_knots(reversion_times, vol_times);
            let mut segments = Vec::with_capacity(times.len() + 1);
            let (mut h_start, mut hprime_start, mut zeta_start) = (T::zero(), T::one(), T::zero());
            let mut start = 0.0;
            for end in times.iter().copied().chain([f64::INFINITY]) {
                // Both inputs are right-continuous. Adjacent floating-point times
                // have no representable midpoint.
                let kappa = eval_piecewise_at(reversion_times, &reversions, start);
                let vol = eval_piecewise_at(vol_times, &vols, start);
                let (alpha_start, alpha_rate) = if hull_white {
                    (vol / hprime_start, kappa)
                } else {
                    (vol, T::zero())
                };
                if !alpha_start.all_lanes_finite()
                    || !h_start.all_lanes_finite()
                    || !zeta_start.all_lanes_finite()
                {
                    return Err(CrossAssetError::NonFiniteInput("non-finite LGM1F segment"));
                }
                let seg = LgmSegment {
                    start,
                    end,
                    h_start,
                    hprime_start,
                    kappa,
                    alpha_start,
                    alpha_rate,
                    zeta_start,
                };
                segments.push(seg);
                if end.is_finite() {
                    let dt = end - start;
                    h_start += hprime_start * decay_ratio(kappa * dt) * dt;
                    zeta_start += seg.interval_moment(start, end, false);
                    hprime_start *= (-kappa * dt).exp();
                    if !hprime_start.all_lanes_finite() || hprime_start.val() <= 0.0 {
                        return Err(CrossAssetError::NonIncreasingH(
                            "H'(t) underflowed or overflowed in LGM1F grid construction",
                        ));
                    }
                    start = end;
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
                if !slope.all_lanes_finite() || slope.val() <= 0.0 {
                    return Err(CrossAssetError::NonIncreasingH(
                        "invalid LGM1F segment slope",
                    ));
                }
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
                zeta_curr += segments[m].interval_moment(start, end, false);
                if !zeta_curr.all_lanes_finite() {
                    return Err(CrossAssetError::NonFiniteInput("non-finite LGM1F variance"));
                }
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

    /// H(end) − H(start). Integrate H′ directly if subtracting the
    /// accumulated loadings would lose short tenors or late reversion.
    #[inline]
    pub fn h_increment(&self, start: f64, end: f64) -> T {
        if start > end {
            return -self.h_increment(end, start);
        }
        self.h_difference(start, end, self.h(start), self.h(end))
    }

    #[inline]
    pub(crate) fn h_difference(&self, start: f64, end: f64, h0: T, h1: T) -> T {
        self.node_difference(IntegrationNode::exact(start), end, h0, h1)
    }

    #[inline]
    pub(super) fn node_difference(&self, node: IntegrationNode, end: f64, h0: T, h1: T) -> T {
        if node.time <= 0. && node.offset == 0.
            || end <= node.time
            || (h1.val() - h0.val()).abs() >= 0.01 * h1.val().abs() && node.offset == 0.
        {
            return h1 - h0;
        }
        let mut sum = T::zero();
        let first = self.times.partition_point(|&knot| knot <= node.time);
        let mut from = node;
        for seg in &self.segments[first..] {
            let dt = from.until(end.min(seg.end));
            let slope = seg.hprime_start * (-seg.kappa * from.since(seg.start)).exp();
            sum += slope * (decay_ratio(seg.kappa * dt) * dt);
            if end <= seg.end {
                break;
            }
            from = IntegrationNode::exact(seg.end);
        }
        sum
    }

    /// Cache H(T) for repeated evaluations of (H(T) - H(u)) alpha(u).
    pub(super) fn bond_loading(&self, maturity: f64) -> impl Fn(IntegrationNode) -> T + '_ {
        let ht = self.h(maturity);
        move |node| {
            let seg = self.segment_at(node.time);
            if maturity <= seg.end {
                // Cancel the opposite exponential factors for Hull–White
                // before either can grow large at a late valuation horizon.
                let rate = seg.alpha_rate - seg.kappa;
                let scale = if rate.val() == 0. && !rate.has_nonzero_derivative_lanes() {
                    T::one()
                } else {
                    (rate * node.since(seg.start)).exp()
                };
                let dt = node.until(maturity);
                return seg.hprime_start
                    * seg.alpha_start
                    * scale
                    * (decay_ratio(seg.kappa * dt) * dt);
            }
            self.node_difference(node, maturity, self.h(node.time), ht) * self.alpha(node.time)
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

    /// Exponential growth rate of the volatility level [`Self::alpha`] within
    /// the segment containing model time `t` in years. Until the next knot,
    /// `alpha(t + dt) = alpha(t) * exp(alpha_rate(t) * dt)`, even at zero
    /// level. Right-continuous at knots, with negative times clamped to zero.
    /// This rate equals kappa for Hull–White inputs and zero for LGM inputs.
    #[inline]
    pub fn alpha_rate(&self, t: f64) -> T {
        self.segment_at(t.max(0.0)).alpha_rate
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
        seg.zeta_start + seg.interval_moment(seg.start, t, false)
    }

    /// Integrate only the requested interval, even when the variance accrued
    /// before the reset dominates the variance of the remaining option.
    #[doc(hidden)]
    pub fn zeta_increment(&self, start: f64, end: f64) -> T {
        if end <= start {
            return T::zero();
        }
        if start == 0. {
            return self.zeta(end);
        }
        let first = self.times.partition_point(|&t| t <= start);
        let mut total = T::zero();
        for seg in &self.segments[first..] {
            total += seg.interval_moment(start.max(seg.start), end.min(seg.end), false);
            if end <= seg.end {
                break;
            }
        }
        total
    }

    /// Evaluates $\sqrt{\zeta(t)}$ while preserving right-hand volatility tangent lanes at $\alpha = 0$.
    #[inline]
    pub fn sqrt_zeta(&self, t: f64) -> T {
        self.sqrt_zeta_increment(0., t)
    }

    /// Integrated LGM standard deviation on [start, end], including
    /// intervals where the squared volatility itself rounds to zero.
    #[doc(hidden)]
    pub fn sqrt_zeta_increment(&self, start: f64, end: f64) -> T {
        if end <= start {
            return T::zero();
        }
        let z = self.zeta_increment(start, end);
        if (1e-140..=1e140).contains(&z.val()) && z.all_lanes_finite() {
            return z.sqrt();
        }
        let first = self.times.partition_point(|&t| t <= start);
        let mut norm = T::zero();
        let mut active = None;
        let mut multiple = false;
        for seg in &self.segments[first..] {
            let sd = seg.interval_moment(start.max(seg.start), end.min(seg.end), true);
            norm = ql_math::correlated_difference_std_dev(norm, sd, T::zero());
            if seg.alpha_start.has_nonzero_derivative_lanes() {
                multiple |= active.replace(sd).is_some();
            }
            if end <= seg.end {
                break;
            }
        }
        if norm.val() != 0. {
            norm
        } else if multiple {
            z.sqrt()
        } else {
            active.unwrap_or(T::zero())
        }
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
            super::cpos(self.numeraire(curve, t, z_t), "LGM1F numeraire")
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
        if big_t == t {
            return T::one();
        }
        self.bond_from_discounts(
            t,
            big_t,
            z_t,
            curve.discount_factor(t),
            curve.discount_factor(big_t),
        )
    }

    pub(super) fn bond_from_discounts(&self, t: f64, big_t: f64, z_t: T, pt: T, pm: T) -> T {
        if t == big_t {
            return T::one();
        }
        let ht = self.h(t);
        let h_big_t = self.h(big_t);
        let dh = self.h_difference(t, big_t, ht, h_big_t);
        let h2_diff = dh * (h_big_t + ht);
        let zt = self.zeta(t);
        (pm / pt) * (-dh * z_t - T::from_f64(0.5) * h2_diff * zt).exp()
    }

    /// ln(P(t,T1)/P(t,T2)) without first rounding the conditional bonds.
    pub(super) fn conditional_log_growth(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        state: T,
        t1: f64,
        t2: f64,
    ) -> super::CamResult<T> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let p1 = super::cpos(curve.discount_factor(t1), "P(0, T1) > 0")?;
            let p2 = super::cpos(curve.discount_factor(t2), "P(0, T2) > 0")?;
            let (h1, h2) = (self.h(t1), self.h(t2));
            let dh = if t1 <= t2 {
                self.h_difference(t1, t2, h1, h2)
            } else {
                -self.h_difference(t2, t1, h2, h1)
            };
            super::cfin(
                ql_curves::log_discount_ratio(curve, t1, p1, t2, p2)
                    + dh * state
                    + dh * (h2 + h1) * self.zeta(t) * 0.5,
                "conditional log growth",
            )
        })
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
            super::cpos(
                self.discount_bond(curve, t, big_t, z_t),
                "LGM1F discount bond",
            )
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
        let sigma_p = model.h_increment(bond_start, bond_maturity) * model.sqrt_zeta(expiry);
        super::cnneg(
            zcb_option_from_factors(ps, pm, strike, sigma_p, is_call),
            "LGM1F bond option",
        )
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
        Ok(price_gaussian_coupon_bond_option_core(
            settlement,
            start_discount,
            &flows,
            strike,
            is_call,
            |payment_time| model.h_increment(settlement, payment_time) * sqrt_zeta,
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
    Ok(crate::hull_white::price_fixed_swaption(
        curve,
        swap_start,
        payment_times,
        accruals,
        fixed_rate,
        is_payer,
        |start, end| model.h_increment(start, end) * sqrt_zeta,
    )?)
}
