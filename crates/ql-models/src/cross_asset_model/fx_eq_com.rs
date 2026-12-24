//! Multi-currency Black-Scholes FX (`FxBsComponent`), Equity (`EqBsComponent`),
//! and 1-factor Schwartz Commodity (`ComSchwartzComponent`) parameterizations.

use super::CrossAssetError;
use super::lgm1f::{eval_piecewise_at, normalize_piecewise_values, validate_knot_times};
use ql_ad::Real;
use ql_curves::{DiscountCurve, YieldTermStructure, ZeroCurve};
use ql_math::ou_moments::decay_ratio;

pub(super) fn build_cumulative_variance<T: Real>(times: &[f64], vols: &[T]) -> Vec<T> {
    let mut cum = Vec::with_capacity(times.len() + 1);
    let mut acc = T::zero();
    cum.push(acc);
    for (m, &t_end) in times.iter().enumerate() {
        let t_start = if m == 0 { 0.0 } else { times[m - 1] };
        let v = vols[m];
        acc += v * v * (t_end - t_start);
        cum.push(acc);
    }
    cum
}

#[inline]
pub(super) fn eval_cumulative_variance<T: Real>(
    times: &[f64],
    vols: &[T],
    cum_at_knots: &[T],
    t: f64,
) -> T {
    if t <= 0.0 {
        return T::zero();
    }
    let idx = times.partition_point(|&knot| knot <= t);
    let start = if idx == 0 { 0.0 } else { times[idx - 1] };
    let v = vols[idx.min(vols.len() - 1)];
    cum_at_knots[idx] + v * v * (t - start)
}

/// Piecewise-constant Black-Scholes FX log-spot volatility component for foreign currency $i \ge 1$.
///
/// `spot0` is quoted in domestic currency units per 1 unit of foreign currency $i$.
#[derive(Clone, Debug, PartialEq)]
pub struct FxBsComponent<T: Real = f64> {
    spot0: T,
    times: Vec<f64>,
    vols: Vec<T>,
    cum_var_at_knots: Vec<T>,
}

impl<T: Real> FxBsComponent<T> {
    /// Constant FX log-spot volatility component.
    pub fn constant(spot0: T, vol: T) -> Result<Self, CrossAssetError> {
        Self::piecewise(spot0, Vec::new(), vec![vol])
    }

    /// Piecewise-constant FX log-spot volatility on interior knot times `times`.
    pub fn piecewise(spot0: T, times: Vec<f64>, vols: Vec<T>) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !spot0.all_lanes_finite() || spot0.val() <= 0.0 {
                return Err(CrossAssetError::NonFiniteInput(
                    "FX initial spot must be finite and strictly positive",
                ));
            }
            validate_knot_times(&times)?;
            let vols = normalize_piecewise_values(&times, vols, "FX volatilities")?;
            if vols.iter().any(|v| v.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(
                    "FX volatility must be non-negative",
                ));
            }
            let cum_var_at_knots = build_cumulative_variance(&times, &vols);
            Ok(Self {
                spot0,
                times,
                vols,
                cum_var_at_knots,
            })
        })
    }

    /// Initial FX spot $S_{\mathrm{FX}}(0)$ (domestic units per 1 foreign unit).
    #[inline]
    pub fn spot0(&self) -> T {
        self.spot0
    }

    /// Interior positive knot times $0 < t_1 < \dots < t_K$.
    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        &self.times
    }

    /// Piecewise-constant volatility values on $[0, t_1), \dots, [t_K, \infty)$.
    #[inline]
    pub fn vols(&self) -> &[T] {
        &self.vols
    }

    /// Instantaneous FX log-spot volatility $\sigma_x(t)$ (right-continuous at knots).
    #[inline]
    pub fn sigma(&self, t: f64) -> T {
        eval_piecewise_at(&self.times, &self.vols, t.max(0.0))
    }

    /// Integrated standalone FX variance $\int_0^t \sigma_x(u)^2\,du$.
    #[inline]
    pub fn variance(&self, t: f64) -> T {
        eval_cumulative_variance(&self.times, &self.vols, &self.cum_var_at_knots, t)
    }

    /// Reconstructs FX spot $S_{\mathrm{FX}}(t) = \exp(x_t)$ from log-spot state $x_t$.
    #[inline]
    pub fn spot_from_log(&self, log_spot: T) -> T {
        log_spot.exp()
    }

    /// Initial FX forward $F_{\mathrm{FX}}(0, t) = S_{\mathrm{FX}}(0) P_{\mathrm{for}}(0, t) / P_{\mathrm{dom}}(0, t)$.
    #[inline]
    pub fn fx_forward(
        &self,
        dom_curve: &impl YieldTermStructure<T>,
        for_curve: &impl YieldTermStructure<T>,
        t: f64,
    ) -> T {
        self.spot0 * for_curve.discount_factor(t) / dom_curve.discount_factor(t)
    }
}

/// Continuous dividend yield curve specification for [`EqBsComponent`].
#[derive(Clone, Debug, PartialEq)]
pub enum DividendYieldSpec<T: Real = f64> {
    /// Constant continuous dividend yield $q$ with $Q(0, t) = e^{-q t}$.
    Flat(T),
    /// Piecewise log-linear dividend discount curve $Q(0, t)$.
    Discount(DiscountCurve<T>),
    /// Piecewise linear dividend zero-rate curve.
    Zero(ZeroCurve<T>),
}

impl<T: Real> DividendYieldSpec<T> {
    /// Evaluates the cumulative dividend discount factor $Q(0, t) = \exp(-\int_0^t q(u)\,du)$.
    #[inline]
    pub fn discount_factor(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::one();
        }
        match self {
            Self::Flat(q) => (-*q * t).exp(),
            Self::Discount(c) => c.discount_factor(t),
            Self::Zero(c) => c.discount_factor(t),
        }
    }

    pub(crate) fn is_valid(&self) -> bool {
        match self {
            Self::Flat(q) => q.all_lanes_finite(),
            Self::Discount(c) => c
                .discounts
                .iter()
                .all(|d| d.all_lanes_finite() && d.val() > 0.0),
            Self::Zero(c) => c.zero_rates.iter().all(|z| z.all_lanes_finite()),
        }
    }
}

/// Piecewise-constant Black-Scholes equity log-spot component denominated in currency `currency_idx`.
///
/// Supports both domestic equities (`currency_idx == 0`) and foreign-currency equities
/// (`currency_idx >= 1`), with automatic quanto drift adjustment under the domestic LGM measure.
#[derive(Clone, Debug, PartialEq)]
pub struct EqBsComponent<T: Real = f64> {
    currency_idx: usize,
    spot0: T,
    dividend_curve: DividendYieldSpec<T>,
    times: Vec<f64>,
    vols: Vec<T>,
    cum_var_at_knots: Vec<T>,
}

impl<T: Real> EqBsComponent<T> {
    /// Equity component with constant continuous dividend yield $q$ and constant volatility $\sigma_{\mathrm{eq}}$.
    pub fn constant(
        currency_idx: usize,
        spot0: T,
        dividend_yield: T,
        vol: T,
    ) -> Result<Self, CrossAssetError> {
        Self::piecewise(
            currency_idx,
            spot0,
            DividendYieldSpec::Flat(dividend_yield),
            Vec::new(),
            vec![vol],
        )
    }

    /// Equity component with general [`DividendYieldSpec`] and piecewise-constant volatility on `times`.
    pub fn piecewise(
        currency_idx: usize,
        spot0: T,
        dividend_curve: DividendYieldSpec<T>,
        times: Vec<f64>,
        vols: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !spot0.all_lanes_finite() || spot0.val() <= 0.0 {
                return Err(CrossAssetError::NonFiniteInput(
                    "equity initial spot must be finite and strictly positive",
                ));
            }
            if !dividend_curve.is_valid() {
                return Err(CrossAssetError::NonFiniteInput("equity dividend curve"));
            }
            validate_knot_times(&times)?;
            let vols = normalize_piecewise_values(&times, vols, "equity volatilities")?;
            if vols.iter().any(|v| v.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(
                    "equity volatility must be non-negative",
                ));
            }
            let cum_var_at_knots = build_cumulative_variance(&times, &vols);
            Ok(Self {
                currency_idx,
                spot0,
                dividend_curve,
                times,
                vols,
                cum_var_at_knots,
            })
        })
    }

    /// Underlying equity currency index (`0` = domestic, `1..C` = foreign).
    #[inline]
    pub fn currency_idx(&self) -> usize {
        self.currency_idx
    }

    /// Initial equity spot $S_{\mathrm{eq}}(0)$.
    #[inline]
    pub fn spot0(&self) -> T {
        self.spot0
    }

    /// Dividend yield specification.
    #[inline]
    pub fn dividend_curve(&self) -> &DividendYieldSpec<T> {
        &self.dividend_curve
    }

    /// Cumulative dividend discount factor $Q(0, t) = \exp(-\int_0^t q(u)\,du)$.
    #[inline]
    pub fn dividend_discount(&self, t: f64) -> T {
        self.dividend_curve.discount_factor(t)
    }

    /// Interior positive volatility knot times.
    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        &self.times
    }

    /// Piecewise-constant equity volatility values.
    #[inline]
    pub fn vols(&self) -> &[T] {
        &self.vols
    }

    /// Instantaneous equity volatility $\sigma_{\mathrm{eq}}(t)$.
    #[inline]
    pub fn sigma(&self, t: f64) -> T {
        eval_piecewise_at(&self.times, &self.vols, t.max(0.0))
    }

    /// Integrated standalone equity variance $\int_0^t \sigma_{\mathrm{eq}}(u)^2\,du$.
    #[inline]
    pub fn variance(&self, t: f64) -> T {
        eval_cumulative_variance(&self.times, &self.vols, &self.cum_var_at_knots, t)
    }

    /// Reconstructs equity spot $S_{\mathrm{eq}}(t) = \exp(s_t)$ from log-spot state $s_t$.
    #[inline]
    pub fn spot_from_log(&self, log_spot: T) -> T {
        log_spot.exp()
    }

    /// Equity forward price $F_{\mathrm{eq}}(0, t) = S_{\mathrm{eq}}(0) Q(0, t) / P_c(0, t)$ in currency `currency_idx`.
    #[inline]
    pub fn equity_forward(&self, ccy_curve: &impl YieldTermStructure<T>, t: f64) -> T {
        self.spot0 * self.dividend_discount(t) / ccy_curve.discount_factor(t)
    }
}

/// 1-factor Schwartz mean-reverting commodity component $(\kappa_c, \sigma_c(t))$.
///
/// Under currency `currency_idx`'s bank-account measure, the Ornstein-Uhlenbeck factor satisfies
/// $dz_{\mathrm{com}}(t) = -\kappa_c z_{\mathrm{com}}(t)\,dt + \sigma_c(t)\,dW_{\mathrm{com}}(t)$
/// with $z_{\mathrm{com}}(0) = 0$.
#[derive(Clone, Debug, PartialEq)]
pub struct ComSchwartzComponent<T: Real = f64> {
    currency_idx: usize,
    kappa: T,
    times: Vec<f64>,
    vols: Vec<T>,
}

impl<T: Real> ComSchwartzComponent<T> {
    /// Constant-parameter Schwartz 1F commodity component $(\kappa_c, \sigma_c)$.
    pub fn constant(currency_idx: usize, kappa: T, sigma: T) -> Result<Self, CrossAssetError> {
        Self::piecewise(currency_idx, kappa, Vec::new(), vec![sigma])
    }

    /// Piecewise-constant volatility Schwartz 1F commodity component $(\kappa_c, \sigma_c(t))$.
    pub fn piecewise(
        currency_idx: usize,
        kappa: T,
        times: Vec<f64>,
        vols: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !kappa.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput(
                    "commodity mean reversion kappa",
                ));
            }
            validate_knot_times(&times)?;
            let vols = normalize_piecewise_values(&times, vols, "commodity volatilities")?;
            if vols.iter().any(|v| v.val() < 0.0) {
                return Err(CrossAssetError::NegativeVolatility(
                    "commodity volatility must be non-negative",
                ));
            }
            Ok(Self {
                currency_idx,
                kappa,
                times,
                vols,
            })
        })
    }

    /// Underlying commodity currency index (`0` = domestic, `1..C` = foreign).
    #[inline]
    pub fn currency_idx(&self) -> usize {
        self.currency_idx
    }

    /// Mean-reversion speed $\kappa_c$.
    #[inline]
    pub fn kappa(&self) -> T {
        self.kappa
    }

    /// Interior positive volatility knot times.
    #[inline]
    pub fn knot_times(&self) -> &[f64] {
        &self.times
    }

    /// Piecewise-constant commodity volatility values.
    #[inline]
    pub fn vols(&self) -> &[T] {
        &self.vols
    }

    /// Instantaneous commodity factor volatility $\sigma_c(t)$.
    #[inline]
    pub fn sigma(&self, t: f64) -> T {
        eval_piecewise_at(&self.times, &self.vols, t.max(0.0))
    }

    /// Closed-form integral $\int_{t_0}^{t_1} \sigma_c(u)^2 e^{-2\kappa_c(T - u)}\,du$
    /// for $0 \le t_0 \le t_1 \le T$, smooth across $\kappa_c = 0$.
    pub fn integrated_forward_variance(&self, t0: f64, t1: f64, big_t: f64) -> T {
        if t1 <= t0 {
            return T::zero();
        }
        let n_seg = self.times.len() + 1;
        let mut total = T::zero();
        for m in 0..n_seg {
            let seg_start = if m == 0 { 0.0 } else { self.times[m - 1] };
            let seg_end = if m < self.times.len() {
                self.times[m]
            } else {
                f64::INFINITY
            };
            let a = t0.max(seg_start);
            let b = t1.min(seg_end);
            if b > a {
                let dt = b - a;
                let sig = self.vols[m];
                let decay_to_big_t = (-self.kappa * (2.0 * (big_t - b))).exp();
                let seg_int = decay_to_big_t * decay_ratio(self.kappa * (2.0 * dt)) * dt;
                total += sig * sig * seg_int;
            }
        }
        total
    }

    /// Conditional Schwartz commodity futures/forward price
    /// $F_{\mathrm{com}}(t, T; z_{\mathrm{com}}) = F_{\mathrm{com}}(0, T)\exp\bigl(e^{-\kappa_c(T-t)} z_{\mathrm{com}} - \tfrac{1}{2}(V(0,T) - V(t,T))\bigr)$.
    #[inline]
    pub fn conditional_forward_price(
        &self,
        initial_forward_big_t: T,
        t: f64,
        big_t: f64,
        z_com: T,
    ) -> T {
        let var_0_t = self.integrated_forward_variance(0.0, t, big_t);
        let loading = (-self.kappa * (big_t - t)).exp();
        initial_forward_big_t * (loading * z_com - T::from_f64(0.5) * var_0_t).exp()
    }

    /// Checked conditional commodity forward price requiring $0 \le t \le T$ and $F_{\mathrm{com}}(0, T) > 0$.
    pub fn try_conditional_forward_price(
        &self,
        initial_forward_big_t: T,
        t: f64,
        big_t: f64,
        z_com: T,
    ) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || !big_t.is_finite() || t < 0.0 || big_t < t {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "commodity forward price requires 0 <= t <= T",
                ));
            }
            if !initial_forward_big_t.all_lanes_finite()
                || initial_forward_big_t.val() <= 0.0
                || !z_com.all_lanes_finite()
            {
                return Err(CrossAssetError::NonFiniteInput("commodity forward inputs"));
            }
            Ok(self.conditional_forward_price(initial_forward_big_t, t, big_t, z_com))
        })
    }
}
