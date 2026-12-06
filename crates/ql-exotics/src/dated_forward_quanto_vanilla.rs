//! Dated forward-start vanilla and quanto forward-start vanilla options
//! (`QuantLib::ForwardVanillaOption`, `QuantLib::QuantoForwardVanillaOption`,
//! `QuantLib::ForwardVanillaEngine`, `QuantLib::ForwardPerformanceVanillaEngine`,
//! `QuantLib::QuantoEngine`), supporting `Standard` and `Performance` payouts across pre-reset
//! and seasoned post-reset lifecycles over [`YieldTermStructure`] curves and constant,
//! piecewise-constant, variance-curve, or surface volatilities.

use ql_ad::{Real, TapeScope};
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, DatedEquityMarketError, EquityVarianceCurve,
};
use ql_models::ql_curves::YieldTermStructure;
use ql_time::{Date, DayCounter};
use ql_vol::{PiecewiseBlackVarianceSurface, PiecewiseSurfaceError, black76_undiscounted};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Error)]
pub enum ForwardQuantoVanillaError {
    #[error("invalid forward/quanto option terms, dates, or market inputs: {0}")]
    InvalidInput(&'static str),
    #[error("missing historical reset spot fixing for seasoned valuation after {0}")]
    MissingResetFixing(Date),
    #[error("moving parameters at a deterministic zero-variance ATM kink")]
    DeterministicKink,
    #[error("non-finite forward/quanto option valuation")]
    Numerical,
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    VarianceCurve(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Surface(#[from] PiecewiseSurfaceError),
}

/// Payout normalization convention matching `QuantLib::ForwardVanillaEngine` vs
/// `QuantLib::ForwardPerformanceVanillaEngine`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ForwardVanillaPayout {
    /// Payoff $N \cdot \bigl(\phi(S_T - \alpha S_{t_{\text{reset}}})\bigr)^+$.
    #[default]
    Standard,
    /// Normalized performance payoff $N \cdot \bigl(\phi(S_T / S_{t_{\text{reset}}} - \alpha)\bigr)^+$.
    Performance,
}

/// Volatility term-structure input for [`DatedForwardVanillaOption`] and
/// [`DatedQuantoForwardVanillaOption`].
#[derive(Clone, Copy, Debug)]
pub enum ForwardVolSource<'a, T: Real = f64> {
    /// Constant annualized Black volatility $\sigma \ge 0$.
    Constant(T),
    /// Piecewise-constant instantaneous volatility $\sigma(t)$ on strictly increasing `step_dates`
    /// (`vols.len() == step_dates.len() + 1`, right-continuous).
    PiecewiseConstant {
        step_dates: &'a [Date],
        vols: &'a [T],
    },
    /// Cumulative Black variance curve $W(d)$.
    VarianceCurve(&'a EquityVarianceCurve<T>),
    /// Arbitrage-free `PiecewiseBlackVarianceSurface` queried along forward log-moneyness.
    VolSurface(&'a PiecewiseBlackVarianceSurface<T>),
}

impl<'a, T: Real> ForwardVolSource<'a, T> {
    fn validate(&self, as_of: Date, clock: &DayCounter) -> Result<(), ForwardQuantoVanillaError> {
        match *self {
            Self::Constant(v) => {
                if !v.all_lanes_finite() || v.val() < 0.0 {
                    return Err(ForwardQuantoVanillaError::InvalidInput(
                        "constant volatility must be finite and non-negative",
                    ));
                }
                Ok(())
            }
            Self::PiecewiseConstant { step_dates, vols } => {
                if vols.len() != step_dates.len() + 1
                    || vols.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.0)
                {
                    return Err(ForwardQuantoVanillaError::InvalidInput(
                        "piecewise volatility lengths or values invalid",
                    ));
                }
                let mut prev_d = as_of;
                let mut prev_t = 0.0;
                for &d in step_dates {
                    let t = clock.year_fraction(as_of, d, None, None);
                    if d <= prev_d || !t.is_finite() || t <= prev_t {
                        return Err(ForwardQuantoVanillaError::InvalidInput(
                            "piecewise volatility step_dates must be strictly increasing after as_of",
                        ));
                    }
                    prev_d = d;
                    prev_t = t;
                }
                Ok(())
            }
            Self::VarianceCurve(_) | Self::VolSurface(_) => Ok(()),
        }
    }

    /// Forward integrated variance $\int_{d_1}^{d_2} \sigma(u)^2\,du$ for `as_of <= d1 <= d2`.
    fn forward_variance(
        &self,
        as_of: Date,
        d1: Date,
        d2: Date,
        log_moneyness: T,
        clock: &DayCounter,
    ) -> Result<T, ForwardQuantoVanillaError> {
        if d2 < d1 || d1 < as_of {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "invalid forward variance interval",
            ));
        }
        if d1 == d2 {
            return Ok(T::zero());
        }
        let t1 = clock.year_fraction(as_of, d1, None, None);
        let t2 = clock.year_fraction(as_of, d2, None, None);
        if !t1.is_finite() || !t2.is_finite() || t2 < t1 {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "non-monotone forward variance clock",
            ));
        }
        match *self {
            Self::Constant(v) => Ok(v * v * (t2 - t1)),
            Self::PiecewiseConstant { step_dates, vols } => {
                let step_times: Vec<f64> = step_dates
                    .iter()
                    .map(|&d| clock.year_fraction(as_of, d, None, None))
                    .collect();
                let mut acc = T::zero();
                for (i, &vi) in vols.iter().enumerate() {
                    let lo = if i == 0 { 0.0 } else { step_times[i - 1] };
                    let hi = step_times.get(i).copied().unwrap_or(f64::INFINITY);
                    let a = t1.max(lo);
                    let b = t2.min(hi);
                    if b > a {
                        acc += vi * vi * (b - a);
                    }
                }
                Ok(acc)
            }
            Self::VarianceCurve(vc) => Ok(vc.variance_increment(d1, d2)?),
            Self::VolSurface(surf) => {
                let w2 = surf.total_variance_at_log_moneyness(T::from_f64(t2), log_moneyness)?;
                let w1 = if t1 == 0.0 {
                    T::zero()
                } else {
                    surf.total_variance_at_log_moneyness(T::from_f64(t1), log_moneyness)?
                };
                let diff = w2 - w1;
                if diff.val() < -1e-12 {
                    return Err(ForwardQuantoVanillaError::InvalidInput(
                        "negative forward variance on volatility surface",
                    ));
                }
                Ok(
                    if diff.val() < 0.0 && !diff.has_nonzero_derivative_lanes() {
                        T::zero()
                    } else {
                        diff
                    },
                )
            }
        }
    }

    /// True when the volatility source evaluates to zero variance on `[d1, d2]` while carrying
    /// active derivative lanes that squaring `v * v` erases in first-order forward AD (`Dual`).
    fn has_active_zero_vol_on(&self, as_of: Date, d1: Date, d2: Date, clock: &DayCounter) -> bool {
        if d2 <= d1 || d1 < as_of {
            return false;
        }
        let t1 = clock.year_fraction(as_of, d1, None, None);
        let t2 = clock.year_fraction(as_of, d2, None, None);
        if !t1.is_finite() || !t2.is_finite() || t2 <= t1 {
            return false;
        }
        match *self {
            Self::Constant(v) => v.val() == 0.0 && v.has_nonzero_derivative_lanes(),
            Self::PiecewiseConstant { step_dates, vols } => {
                let step_times: Vec<f64> = step_dates
                    .iter()
                    .map(|&d| clock.year_fraction(as_of, d, None, None))
                    .collect();
                let mut any_pos = false;
                let mut any_active_zero = false;
                for (i, &vi) in vols.iter().enumerate() {
                    let lo = if i == 0 { 0.0 } else { step_times[i - 1] };
                    let hi = step_times.get(i).copied().unwrap_or(f64::INFINITY);
                    let a = t1.max(lo);
                    let b = t2.min(hi);
                    if b > a {
                        if vi.val() > 0.0 {
                            any_pos = true;
                        } else if vi.has_nonzero_derivative_lanes() {
                            any_active_zero = true;
                        }
                    }
                }
                !any_pos && any_active_zero
            }
            Self::VarianceCurve(_) | Self::VolSurface(_) => false,
        }
    }
}

/// Exact integrated covariance $\int_{d_1}^{d_2} \rho_{S,\text{FX}} \sigma_S(u) \sigma_{\text{FX}}(u)\,du$,
/// avoiding `sqrt(sigma^2)` on constant/piecewise volatility inputs so AD lanes remain smooth across
/// $\sigma_S = 0$ and $\sigma_{\text{FX}} = 0$.
#[allow(clippy::too_many_arguments)]
fn forward_integrated_covariance<T: Real>(
    as_of: Date,
    d1: Date,
    d2: Date,
    log_moneyness: T,
    eq_vol: ForwardVolSource<'_, T>,
    fx_vol: ForwardVolSource<'_, T>,
    correlation: T,
    clock: &DayCounter,
) -> Result<T, ForwardQuantoVanillaError> {
    if d2 < d1 || d1 < as_of {
        return Err(ForwardQuantoVanillaError::InvalidInput(
            "invalid covariance interval",
        ));
    }
    if d1 == d2 {
        return Ok(T::zero());
    }
    let t1 = clock.year_fraction(as_of, d1, None, None);
    let t2 = clock.year_fraction(as_of, d2, None, None);
    if !t1.is_finite() || !t2.is_finite() || t2 < t1 {
        return Err(ForwardQuantoVanillaError::InvalidInput(
            "non-monotone covariance clock",
        ));
    }

    match (eq_vol, fx_vol) {
        (ForwardVolSource::Constant(vs), ForwardVolSource::Constant(vx)) => {
            Ok(correlation * vs * vx * (t2 - t1))
        }
        (
            ForwardVolSource::PiecewiseConstant {
                step_dates: ds,
                vols: vs,
            },
            ForwardVolSource::Constant(vx),
        ) => {
            let ts: Vec<f64> = ds
                .iter()
                .map(|&d| clock.year_fraction(as_of, d, None, None))
                .collect();
            let mut sum = T::zero();
            for (i, &v_i) in vs.iter().enumerate() {
                let lo = if i == 0 { 0.0 } else { ts[i - 1] };
                let hi = ts.get(i).copied().unwrap_or(f64::INFINITY);
                let a = t1.max(lo);
                let b = t2.min(hi);
                if b > a {
                    sum += v_i * vx * (b - a);
                }
            }
            Ok(correlation * sum)
        }
        (
            ForwardVolSource::Constant(vs),
            ForwardVolSource::PiecewiseConstant {
                step_dates: dx,
                vols: vx,
            },
        ) => {
            let tx: Vec<f64> = dx
                .iter()
                .map(|&d| clock.year_fraction(as_of, d, None, None))
                .collect();
            let mut sum = T::zero();
            for (i, &v_i) in vx.iter().enumerate() {
                let lo = if i == 0 { 0.0 } else { tx[i - 1] };
                let hi = tx.get(i).copied().unwrap_or(f64::INFINITY);
                let a = t1.max(lo);
                let b = t2.min(hi);
                if b > a {
                    sum += vs * v_i * (b - a);
                }
            }
            Ok(correlation * sum)
        }
        (
            ForwardVolSource::PiecewiseConstant {
                step_dates: ds,
                vols: vs,
            },
            ForwardVolSource::PiecewiseConstant {
                step_dates: dx,
                vols: vx,
            },
        ) => {
            let ts: Vec<f64> = ds
                .iter()
                .map(|&d| clock.year_fraction(as_of, d, None, None))
                .collect();
            let tx: Vec<f64> = dx
                .iter()
                .map(|&d| clock.year_fraction(as_of, d, None, None))
                .collect();
            let mut cuts = Vec::with_capacity(ts.len() + tx.len() + 2);
            cuts.push(t1);
            cuts.push(t2);
            for &tau in ts.iter().chain(tx.iter()) {
                if tau > t1 && tau < t2 {
                    cuts.push(tau);
                }
            }
            cuts.sort_by(f64::total_cmp);
            cuts.dedup_by(|a, b| (*a - *b).abs() <= 1e-15);

            let mut sum = T::zero();
            for w in cuts.windows(2) {
                let mid = 0.5 * (w[0] + w[1]);
                let dt = w[1] - w[0];
                let is = ts.partition_point(|&tau| tau <= mid).min(vs.len() - 1);
                let ix = tx.partition_point(|&tau| tau <= mid).min(vx.len() - 1);
                sum += vs[is] * vx[ix] * dt;
            }
            Ok(correlation * sum)
        }
        _ => {
            let var_s = eq_vol.forward_variance(as_of, d1, d2, log_moneyness, clock)?;
            let var_x = fx_vol.forward_variance(as_of, d1, d2, T::zero(), clock)?;
            let sd_s = if var_s.val() == 0.0 {
                if var_s.has_nonzero_derivative_lanes()
                    || eq_vol.has_active_zero_vol_on(as_of, d1, d2, clock)
                {
                    return Err(ForwardQuantoVanillaError::DeterministicKink);
                }
                T::zero()
            } else {
                var_s.sqrt()
            };
            let sd_x = if var_x.val() == 0.0 {
                if var_x.has_nonzero_derivative_lanes()
                    || fx_vol.has_active_zero_vol_on(as_of, d1, d2, clock)
                {
                    return Err(ForwardQuantoVanillaError::DeterministicKink);
                }
                T::zero()
            } else {
                var_x.sqrt()
            };
            Ok(correlation * sd_s * sd_x)
        }
    }
}

#[inline]
fn eval_black_undiscounted_checked<T: Real>(
    fwd: T,
    strike: T,
    variance: T,
    active_zero_vol: bool,
    is_call: bool,
) -> Result<T, ForwardQuantoVanillaError> {
    if variance.val() <= 0.0 {
        let gap = if is_call { fwd - strike } else { strike - fwd };
        if gap.val() == 0.0
            && (gap.has_nonzero_derivative_lanes()
                || variance.has_nonzero_derivative_lanes()
                || active_zero_vol)
        {
            return Err(ForwardQuantoVanillaError::DeterministicKink);
        }
        return Ok(gap.max_val(T::zero()));
    }
    Ok(black76_undiscounted(
        fwd,
        strike,
        variance.sqrt(),
        T::one(),
        is_call,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardVanillaValuation<T: Real = f64> {
    pub npv: T,
    pub forward_variance: T,
    /// Pre-reset expected/forward reset anchor, or locked `S(t_reset)` post-reset.
    pub reset_anchor: T,
    /// Post-reset residual forward ratio $F(t_{\text{reset}}, T) / S(t_{\text{reset}})$ pre-reset,
    /// or residual forward $F(\text{as\_of}, T)$ post-reset.
    pub effective_forward: T,
    pub effective_strike: T,
}

// =============================================================================
// 1. DatedForwardVanillaOption
// =============================================================================

/// Dated domestic forward-starting European vanilla option (`QuantLib::ForwardVanillaOption`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedForwardVanillaOption<T: Real = f64> {
    pub moneyness: T,
    pub reset_date: Date,
    pub expiry_date: Date,
    pub payment_date: Date,
    pub is_call: bool,
    pub payout: ForwardVanillaPayout,
    pub notional: T,
    pub known_reset_spot: Option<T>,
}

impl<T: Real> DatedForwardVanillaOption<T> {
    pub fn new(
        moneyness: T,
        reset_date: Date,
        expiry_date: Date,
        is_call: bool,
        payout: ForwardVanillaPayout,
        notional: T,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        TapeScope::rollback_on_err(|| {
            if !moneyness.all_lanes_finite()
                || moneyness.val() <= 0.0
                || !notional.all_lanes_finite()
                || notional.val() <= 0.0
                || expiry_date <= reset_date
            {
                return Err(ForwardQuantoVanillaError::InvalidInput(
                    "DatedForwardVanillaOption requires moneyness > 0, notional > 0, and expiry_date > reset_date",
                ));
            }
            Ok(Self {
                moneyness,
                reset_date,
                expiry_date,
                payment_date: expiry_date,
                is_call,
                payout,
                notional,
                known_reset_spot: None,
            })
        })
    }

    pub fn with_payment_date(
        mut self,
        payment_date: Date,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        if payment_date < self.expiry_date {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "payment_date cannot precede expiry_date",
            ));
        }
        self.payment_date = payment_date;
        Ok(self)
    }

    pub fn with_known_reset_spot(
        mut self,
        reset_spot: Option<T>,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        if let Some(s) = reset_spot
            && (!s.all_lanes_finite() || s.val() <= 0.0)
        {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "known_reset_spot must be finite and strictly positive",
            ));
        }
        self.known_reset_spot = reset_spot;
        Ok(self)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_details<D: YieldTermStructure<T> + ?Sized, Q: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        spot: T,
        domestic_curve: &D,
        dividend_curve: &Q,
        clock: &DayCounter,
        equity_vol: ForwardVolSource<'_, T>,
    ) -> Result<ForwardVanillaValuation<T>, ForwardQuantoVanillaError> {
        TapeScope::rollback_on_err(|| {
            if as_of > self.expiry_date {
                return Err(ForwardQuantoVanillaError::InvalidInput(
                    "as_of cannot exceed expiry_date",
                ));
            }
            if !spot.all_lanes_finite() || spot.val() <= 0.0 {
                return Err(ForwardQuantoVanillaError::InvalidInput(
                    "spot must be finite and strictly positive",
                ));
            }
            equity_vol.validate(as_of, clock)?;

            let disc_d = CashflowDiscount::new(domestic_curve, clock, as_of)?;
            let disc_q = CashflowDiscount::new(dividend_curve, clock, as_of)?;
            let df_pay = disc_d.at(self.payment_date)?;

            if as_of < self.reset_date {
                // Pre-reset: strike K = alpha * S(t_reset) is set in the future.
                let pd_r = disc_d.at(self.reset_date)?;
                let pq_r = disc_q.at(self.reset_date)?;
                let pd_e = disc_d.at(self.expiry_date)?;
                let pq_e = disc_q.at(self.expiry_date)?;

                let fwd_reset = spot * (pq_r / pd_r);
                let fwd_growth_12 = (pq_e / pq_r) / (pd_e / pd_r);
                let log_m = (self.moneyness / fwd_growth_12).ln();
                let var_12 = equity_vol.forward_variance(
                    as_of,
                    self.reset_date,
                    self.expiry_date,
                    log_m,
                    clock,
                )?;
                let active_zero_vol = equity_vol.has_active_zero_vol_on(
                    as_of,
                    self.reset_date,
                    self.expiry_date,
                    clock,
                );
                let unit_opt = eval_black_undiscounted_checked(
                    fwd_growth_12,
                    self.moneyness,
                    var_12,
                    active_zero_vol,
                    self.is_call,
                )?;
                let scale = match self.payout {
                    ForwardVanillaPayout::Standard => self.notional * fwd_reset,
                    ForwardVanillaPayout::Performance => self.notional,
                };
                let npv = scale * df_pay * unit_opt;
                if !npv.all_lanes_finite() {
                    return Err(ForwardQuantoVanillaError::Numerical);
                }
                Ok(ForwardVanillaValuation {
                    npv,
                    forward_variance: var_12,
                    reset_anchor: fwd_reset,
                    effective_forward: fwd_growth_12,
                    effective_strike: self.moneyness,
                })
            } else {
                // Seasoned / post-reset (`reset_date <= as_of <= expiry_date`).
                let s_reset = match self.known_reset_spot {
                    Some(sr) => sr,
                    None if as_of == self.reset_date => spot,
                    None => {
                        return Err(ForwardQuantoVanillaError::MissingResetFixing(
                            self.reset_date,
                        ));
                    }
                };
                let strike = self.moneyness * s_reset;
                let pd_e = disc_d.at(self.expiry_date)?;
                let pq_e = disc_q.at(self.expiry_date)?;
                let fwd_rem = spot * (pq_e / pd_e);
                let log_m = (strike / fwd_rem).ln();
                let var_rem =
                    equity_vol.forward_variance(as_of, as_of, self.expiry_date, log_m, clock)?;
                let active_zero_vol =
                    equity_vol.has_active_zero_vol_on(as_of, as_of, self.expiry_date, clock);
                let opt = eval_black_undiscounted_checked(
                    fwd_rem,
                    strike,
                    var_rem,
                    active_zero_vol,
                    self.is_call,
                )?;
                let scale = match self.payout {
                    ForwardVanillaPayout::Standard => self.notional,
                    ForwardVanillaPayout::Performance => self.notional / s_reset,
                };
                let npv = scale * df_pay * opt;
                if !npv.all_lanes_finite() {
                    return Err(ForwardQuantoVanillaError::Numerical);
                }
                Ok(ForwardVanillaValuation {
                    npv,
                    forward_variance: var_rem,
                    reset_anchor: s_reset,
                    effective_forward: fwd_rem,
                    effective_strike: strike,
                })
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized, Q: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        spot: T,
        domestic_curve: &D,
        dividend_curve: &Q,
        clock: &DayCounter,
        equity_vol: ForwardVolSource<'_, T>,
    ) -> Result<T, ForwardQuantoVanillaError> {
        Ok(self
            .price_details(
                as_of,
                spot,
                domestic_curve,
                dividend_curve,
                clock,
                equity_vol,
            )?
            .npv)
    }
}

// =============================================================================
// 2. DatedQuantoForwardVanillaOption
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantoForwardVanillaValuation<T: Real = f64> {
    pub npv: T,
    pub pre_reset_quanto_factor: T,
    pub post_reset_quanto_factor: T,
    pub forward_variance: T,
    pub reset_anchor: T,
    pub effective_forward: T,
    pub effective_strike: T,
}

/// Dated quanto forward-starting European vanilla option (`QuantLib::QuantoForwardVanillaOption`
/// priced under `QuantoEngine<ForwardVanillaOption, ForwardVanillaEngine / ForwardPerformanceVanillaEngine>`).
///
/// Under the domestic martingale measure $\mathbb{Q}^d$ (with direct FX quote $X_t$ in domestic
/// units per 1 foreign unit, $\operatorname{Corr}(d\ln S_t, d\ln X_t) = \rho_{S,\text{FX}}$),
/// the foreign asset $S_t$ has drift $r_f(t) - q(t) - \rho_{S,\text{FX}} \sigma_S(t) \sigma_{\text{FX}}(t)$
/// on both $[0, t_{\text{reset}}]$ and $[t_{\text{reset}}, t_{\text{exp}}]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedQuantoForwardVanillaOption<T: Real = f64> {
    pub moneyness: T,
    pub reset_date: Date,
    pub expiry_date: Date,
    pub payment_date: Date,
    pub is_call: bool,
    pub payout: ForwardVanillaPayout,
    /// Domestic notional (or share count multiplied by `fixed_fx_rate`).
    pub notional: T,
    /// Contractual fixed FX conversion rate (DOM per FOR), defaulting to `1.0`.
    pub fixed_fx_rate: T,
    pub known_reset_spot: Option<T>,
}

impl<T: Real> DatedQuantoForwardVanillaOption<T> {
    pub fn new(
        moneyness: T,
        reset_date: Date,
        expiry_date: Date,
        is_call: bool,
        payout: ForwardVanillaPayout,
        notional: T,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        TapeScope::rollback_on_err(|| {
            if !moneyness.all_lanes_finite()
                || moneyness.val() <= 0.0
                || !notional.all_lanes_finite()
                || notional.val() <= 0.0
                || expiry_date <= reset_date
            {
                return Err(ForwardQuantoVanillaError::InvalidInput(
                    "DatedQuantoForwardVanillaOption requires moneyness > 0, notional > 0, and expiry_date > reset_date",
                ));
            }
            Ok(Self {
                moneyness,
                reset_date,
                expiry_date,
                payment_date: expiry_date,
                is_call,
                payout,
                notional,
                fixed_fx_rate: T::one(),
                known_reset_spot: None,
            })
        })
    }

    pub fn with_fixed_fx_rate(
        mut self,
        fixed_fx_rate: T,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        if !fixed_fx_rate.all_lanes_finite() || fixed_fx_rate.val() <= 0.0 {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "fixed_fx_rate must be finite and strictly positive",
            ));
        }
        self.fixed_fx_rate = fixed_fx_rate;
        Ok(self)
    }

    pub fn with_payment_date(
        mut self,
        payment_date: Date,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        if payment_date < self.expiry_date {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "payment_date cannot precede expiry_date",
            ));
        }
        self.payment_date = payment_date;
        Ok(self)
    }

    pub fn with_known_reset_spot(
        mut self,
        reset_spot: Option<T>,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        if let Some(s) = reset_spot
            && (!s.all_lanes_finite() || s.val() <= 0.0)
        {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "known_reset_spot must be finite and strictly positive",
            ));
        }
        self.known_reset_spot = reset_spot;
        Ok(self)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_details<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
        Q: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        spot: T,
        domestic_curve: &D,
        foreign_curve: &F,
        dividend_curve: &Q,
        clock: &DayCounter,
        equity_vol: ForwardVolSource<'_, T>,
        fx_vol: ForwardVolSource<'_, T>,
        correlation: T,
    ) -> Result<QuantoForwardVanillaValuation<T>, ForwardQuantoVanillaError> {
        TapeScope::rollback_on_err(|| {
            if as_of > self.expiry_date {
                return Err(ForwardQuantoVanillaError::InvalidInput(
                    "as_of cannot exceed expiry_date",
                ));
            }
            if !spot.all_lanes_finite()
                || spot.val() <= 0.0
                || !correlation.all_lanes_finite()
                || correlation.val().abs() > 1.0
            {
                return Err(ForwardQuantoVanillaError::InvalidInput(
                    "invalid spot or correlation outside [-1, 1]",
                ));
            }
            equity_vol.validate(as_of, clock)?;
            fx_vol.validate(as_of, clock)?;

            let disc_d = CashflowDiscount::new(domestic_curve, clock, as_of)?;
            let disc_f = CashflowDiscount::new(foreign_curve, clock, as_of)?;
            let disc_q = CashflowDiscount::new(dividend_curve, clock, as_of)?;
            let df_pay_d = disc_d.at(self.payment_date)?;

            if as_of < self.reset_date {
                // Pre-reset under domestic measure Q^d:
                // E^d[S_{t_r}] = S_0 * (P_q(0, t_r) / P_f(0, t_r)) * exp(-C_1)
                // E^d[S_T / S_{t_r} | F_{t_r}] = (P_q(t_r, T) / P_f(t_r, T)) * exp(-C_2).
                let pf_r = disc_f.at(self.reset_date)?;
                let pq_r = disc_q.at(self.reset_date)?;
                let pf_e = disc_f.at(self.expiry_date)?;
                let pq_e = disc_q.at(self.expiry_date)?;

                let carry_0r = pq_r / pf_r;
                let carry_re = (pq_e / pq_r) / (pf_e / pf_r);
                let log_m_pre = T::zero();
                let cov_pre = forward_integrated_covariance(
                    as_of,
                    as_of,
                    self.reset_date,
                    log_m_pre,
                    equity_vol,
                    fx_vol,
                    correlation,
                    clock,
                )?;
                let pre_quanto_factor = (-cov_pre).exp();
                let expected_reset_spot = spot * carry_0r * pre_quanto_factor;

                let log_m_post = (self.moneyness / carry_re).ln();
                let cov_post = forward_integrated_covariance(
                    as_of,
                    self.reset_date,
                    self.expiry_date,
                    log_m_post,
                    equity_vol,
                    fx_vol,
                    correlation,
                    clock,
                )?;
                let post_quanto_factor = (-cov_post).exp();
                let quanto_fwd_ratio = carry_re * post_quanto_factor;

                let var_post = equity_vol.forward_variance(
                    as_of,
                    self.reset_date,
                    self.expiry_date,
                    log_m_post,
                    clock,
                )?;
                let active_zero_vol = equity_vol.has_active_zero_vol_on(
                    as_of,
                    self.reset_date,
                    self.expiry_date,
                    clock,
                );
                let unit_opt = eval_black_undiscounted_checked(
                    quanto_fwd_ratio,
                    self.moneyness,
                    var_post,
                    active_zero_vol,
                    self.is_call,
                )?;
                let dom_scale = match self.payout {
                    ForwardVanillaPayout::Standard => {
                        self.notional * self.fixed_fx_rate * expected_reset_spot
                    }
                    ForwardVanillaPayout::Performance => self.notional * self.fixed_fx_rate,
                };
                let npv = dom_scale * df_pay_d * unit_opt;
                if !npv.all_lanes_finite() {
                    return Err(ForwardQuantoVanillaError::Numerical);
                }
                Ok(QuantoForwardVanillaValuation {
                    npv,
                    pre_reset_quanto_factor: pre_quanto_factor,
                    post_reset_quanto_factor: post_quanto_factor,
                    forward_variance: var_post,
                    reset_anchor: expected_reset_spot,
                    effective_forward: quanto_fwd_ratio,
                    effective_strike: self.moneyness,
                })
            } else {
                // Seasoned post-reset (`reset_date <= as_of <= expiry_date`):
                let s_reset = match self.known_reset_spot {
                    Some(sr) => sr,
                    None if as_of == self.reset_date => spot,
                    None => {
                        return Err(ForwardQuantoVanillaError::MissingResetFixing(
                            self.reset_date,
                        ));
                    }
                };
                let strike = self.moneyness * s_reset;
                let pf_e = disc_f.at(self.expiry_date)?;
                let pq_e = disc_q.at(self.expiry_date)?;
                let base_fwd = spot * (pq_e / pf_e);
                let log_m = (strike / base_fwd).ln();

                let cov_rem = forward_integrated_covariance(
                    as_of,
                    as_of,
                    self.expiry_date,
                    log_m,
                    equity_vol,
                    fx_vol,
                    correlation,
                    clock,
                )?;
                let post_quanto_factor = (-cov_rem).exp();
                let quanto_fwd = base_fwd * post_quanto_factor;

                let var_rem =
                    equity_vol.forward_variance(as_of, as_of, self.expiry_date, log_m, clock)?;
                let active_zero_vol =
                    equity_vol.has_active_zero_vol_on(as_of, as_of, self.expiry_date, clock);
                let opt = eval_black_undiscounted_checked(
                    quanto_fwd,
                    strike,
                    var_rem,
                    active_zero_vol,
                    self.is_call,
                )?;
                let dom_scale = match self.payout {
                    ForwardVanillaPayout::Standard => self.notional * self.fixed_fx_rate,
                    ForwardVanillaPayout::Performance => {
                        (self.notional * self.fixed_fx_rate) / s_reset
                    }
                };
                let npv = dom_scale * df_pay_d * opt;
                if !npv.all_lanes_finite() {
                    return Err(ForwardQuantoVanillaError::Numerical);
                }
                Ok(QuantoForwardVanillaValuation {
                    npv,
                    pre_reset_quanto_factor: T::one(),
                    post_reset_quanto_factor: post_quanto_factor,
                    forward_variance: var_rem,
                    reset_anchor: s_reset,
                    effective_forward: quanto_fwd,
                    effective_strike: strike,
                })
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
        Q: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        spot: T,
        domestic_curve: &D,
        foreign_curve: &F,
        dividend_curve: &Q,
        clock: &DayCounter,
        equity_vol: ForwardVolSource<'_, T>,
        fx_vol: ForwardVolSource<'_, T>,
        correlation: T,
    ) -> Result<T, ForwardQuantoVanillaError> {
        Ok(self
            .price_details(
                as_of,
                spot,
                domestic_curve,
                foreign_curve,
                dividend_curve,
                clock,
                equity_vol,
                fx_vol,
                correlation,
            )?
            .npv)
    }
}
