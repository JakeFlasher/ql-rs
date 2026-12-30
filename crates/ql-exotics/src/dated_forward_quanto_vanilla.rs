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
use ql_models::ql_curves::{YieldTermStructure, curve_time, forecast_log_growth};
use ql_time::{Date, DayCounter};
use ql_vol::{
    PiecewiseBlackVarianceSurface, PiecewiseSurfaceError, SurfaceDate, black76_with_difference,
};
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

    /// Variance, standard deviation, and any active zero erased by squaring.
    fn forward_variance(
        self,
        as_of: Date,
        d1: Date,
        d2: Date,
        log_moneyness: T,
        clock: &DayCounter,
    ) -> Result<(T, T, bool), ForwardQuantoVanillaError> {
        if d1 == d2 {
            return Ok((T::zero(), T::zero(), false));
        }
        let (t1, t2) = times(as_of, d1, d2, clock)?;
        let from_total = |w: T| {
            if w.val() > 0. {
                (w, w.sqrt(), false)
            } else {
                (w, T::zero(), w.has_nonzero_derivative_lanes())
            }
        };
        match self {
            Self::Constant(v) => Ok((
                v * v * (t2 - t1),
                v * (t2 - t1).sqrt(),
                t2 > t1 && v.val() == 0. && v.has_nonzero_derivative_lanes(),
            )),
            Self::PiecewiseConstant { step_dates, vols } => {
                let mut variance = T::zero();
                let mut active_zero = false;
                let intervals = || vol_intervals(as_of, t1, t2, step_dates, vols, clock);
                for (v, a, b) in intervals() {
                    variance += v * v * (b - a);
                    active_zero |= v.val() == 0. && v.has_nonzero_derivative_lanes();
                }
                if variance.val() >= f64::MIN_POSITIVE {
                    return Ok(from_total(variance));
                }
                // The variance can underflow while the premium and its vega are finite.
                let (v, dt): (Vec<_>, Vec<_>) = intervals().map(|(v, a, b)| (v, b - a)).unzip();
                let std_dev = v
                    .iter()
                    .zip(&dt)
                    .fold(0.0_f64, |s, (x, t)| s.hypot(x.val() * t.sqrt()));
                let sigma = if std_dev > 0. {
                    crate::volatility_jet(&v, &dt, 1., std_dev)
                } else {
                    T::zero()
                };
                Ok((variance, sigma, active_zero))
            }
            Self::VarianceCurve(vc) => Ok(from_total(vc.variance_increment(d1, d2)?)),
            Self::VolSurface(surf) => {
                let start = surface_time(surf, d1, t1)?;
                let end = surface_time(surf, d2, t2)?;
                let w2 = surf.total_variance_at_log_moneyness(end, log_moneyness)?;
                let w1 = surf.total_variance_at_log_moneyness(start, log_moneyness)?;
                Ok(from_total(surface_increment(w2 - w1)?))
            }
        }
    }

    // Volatility is constant between variance knots at fixed log-moneyness.
    // Keep direct volatility inputs unsquared to preserve the derivative at zero.
    fn vol_steps(
        self,
        as_of: Date,
        d1: Date,
        d2: Date,
        log_moneyness: T,
        clock: &DayCounter,
    ) -> Result<Vec<(T, T)>, ForwardQuantoVanillaError> {
        let (t1, t2) = times(as_of, d1, d2, clock)?;
        let mut steps = Vec::new();
        let mut last = T::from_f64(t1);
        let mut add_variance = |end: T, variance: T| {
            let dt = end - last;
            if dt.val() < 0. || !dt.all_lanes_finite() || (dt.val() == 0. && variance.val() != 0.) {
                return Err(ForwardQuantoVanillaError::InvalidInput(
                    "incompatible volatility clocks",
                ));
            }
            let vol = if variance.val() == 0. {
                if variance.has_nonzero_derivative_lanes() {
                    return Err(ForwardQuantoVanillaError::DeterministicKink);
                }
                T::zero()
            } else {
                (variance / dt).sqrt()
            };
            steps.push((end, vol));
            last = end;
            Ok(())
        };
        match self {
            Self::Constant(v) => steps.push((T::from_f64(t2), v)),
            Self::PiecewiseConstant { step_dates, vols } => {
                steps.extend(
                    vol_intervals(as_of, t1, t2, step_dates, vols, clock)
                        .map(|(v, _, end)| (T::from_f64(end), v)),
                );
            }
            Self::VarianceCurve(vc) => {
                let mut from = d1;
                for to in vc
                    .knot_dates()
                    .iter()
                    .copied()
                    .filter(|&d| d1 < d && d < d2)
                    .chain(std::iter::once(d2))
                {
                    let end = clock.year_fraction(as_of, to, None, None);
                    add_variance(T::from_f64(end), vc.variance_increment(from, to)?)?;
                    from = to;
                }
            }
            Self::VolSurface(surf) => {
                let start = surface_time(surf, d1, t1)?;
                let end = surface_time(surf, d2, t2)?;
                let mut w = surf.total_variance_at_log_moneyness(start, log_moneyness)?;
                let mut push = |time, pricing_time| {
                    let next = surf.total_variance_at_log_moneyness(time, log_moneyness)?;
                    add_variance(pricing_time, surface_increment(next - w)?)?;
                    w = next;
                    Ok::<_, ForwardQuantoVanillaError>(())
                };
                for (i, &time) in surf.times().iter().enumerate() {
                    if start.val() < time.val() && time.val() < end.val() {
                        let pricing_time = if let Some(d) = surf.dates().get(i) {
                            let date = Date::from_ymd(d.year, d.month, d.day).map_err(|_| {
                                ForwardQuantoVanillaError::InvalidInput("surface knot date")
                            })?;
                            T::from_f64(curve_time(clock, as_of, date))
                        } else {
                            time
                        };
                        push(time, pricing_time)?;
                    }
                }
                push(end, T::from_f64(t2))?;
            }
        }
        Ok(steps)
    }
}

// Dated surfaces use their original ACT/365F axis. Only the covariance
// integration grid uses the pricing clock shared by the two volatilities.
pub(crate) fn surface_time<T: Real>(
    surf: &PiecewiseBlackVarianceSurface<T>,
    date: Date,
    tenor: f64,
) -> Result<T, PiecewiseSurfaceError> {
    let Some(base) = surf.reference_date() else {
        return Ok(T::from_f64(tenor));
    };
    let (year, month, day) = date.ymd();
    Ok(T::from_f64(base.year_fraction_act365f(
        SurfaceDate::from_ymd(year, month, day)?,
    )))
}

fn times(
    as_of: Date,
    d1: Date,
    d2: Date,
    clock: &DayCounter,
) -> Result<(f64, f64), ForwardQuantoVanillaError> {
    let t1 = curve_time(clock, as_of, d1);
    let t2 = curve_time(clock, as_of, d2);
    if d1 < as_of || d2 < d1 || !t1.is_finite() || !t2.is_finite() || t2 < t1 {
        return Err(ForwardQuantoVanillaError::InvalidInput(
            "invalid forward variance interval",
        ));
    }
    Ok((t1, t2))
}

fn surface_increment<T: Real>(diff: T) -> Result<T, ForwardQuantoVanillaError> {
    if diff.val() < -1e-12 {
        return Err(ForwardQuantoVanillaError::InvalidInput(
            "negative forward variance on volatility surface",
        ));
    }
    if diff.val() < 0. {
        if diff.has_nonzero_derivative_lanes() {
            return Err(ForwardQuantoVanillaError::DeterministicKink);
        }
        return Ok(T::zero());
    }
    Ok(diff)
}

fn vol_intervals<'a, T: Real>(
    as_of: Date,
    t1: f64,
    t2: f64,
    dates: &'a [Date],
    vols: &'a [T],
    clock: &'a DayCounter,
) -> impl Iterator<Item = (T, f64, f64)> + 'a {
    let mut lo = t1;
    let ends = dates
        .iter()
        .map(move |&d| clock.year_fraction(as_of, d, None, None))
        .chain(std::iter::once(t2));
    vols.iter().zip(ends).filter_map(move |(&v, end)| {
        let hi = end.min(t2);
        if hi <= lo {
            return None;
        }
        let interval = (v, lo, hi);
        lo = hi;
        Some(interval)
    })
}

/// Integrate instantaneous log-return covariance on common curve cells.
pub(crate) fn curve_covariance<T: Real>(
    start: Date,
    end: Date,
    equity: &EquityVarianceCurve<T>,
    fx: &EquityVarianceCurve<T>,
    rho: T,
) -> Result<T, ForwardQuantoVanillaError> {
    let mut sum = T::zero();
    for (a, b) in crate::curve_cells(
        start,
        end,
        [equity.knot_dates(), fx.knot_dates()],
        equity.clock().is_linear_in_days() && fx.clock().is_linear_in_days(),
    ) {
        let vs = equity.variance_increment(a, b)?;
        let vx = fx.variance_increment(a, b)?;
        if vs.val() == 0. || vx.val() == 0. {
            if [vs, vx]
                .iter()
                .any(|v| v.val() == 0. && v.has_nonzero_derivative_lanes())
            {
                return Err(ForwardQuantoVanillaError::DeterministicKink);
            }
            continue;
        }
        sum += vs.sqrt() * vx.sqrt();
    }
    let covariance = rho * sum;
    covariance
        .all_lanes_finite()
        .then_some(covariance)
        .ok_or(ForwardQuantoVanillaError::Numerical)
}

/// Integrate the product of the two volatility schedules over their common cells.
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
    if d1 == d2 {
        return Ok(T::zero());
    }
    let (t1, t2) = times(as_of, d1, d2, clock)?;
    if let (ForwardVolSource::VarianceCurve(eq), ForwardVolSource::VarianceCurve(fx)) =
        (eq_vol, fx_vol)
    {
        return curve_covariance(d1, d2, eq, fx, correlation);
    }
    if let (ForwardVolSource::Constant(vs), ForwardVolSource::Constant(vx)) = (eq_vol, fx_vol) {
        return Ok(correlation * vs * vx * (t2 - t1));
    }
    let eq = eq_vol.vol_steps(as_of, d1, d2, log_moneyness, clock)?;
    let fx = fx_vol.vol_steps(as_of, d1, d2, T::zero(), clock)?;
    let mut start = T::from_f64(t1);
    let mut sum = T::zero();
    let (mut i, mut j) = (0, 0);
    while let (Some(&(s_end, vs)), Some(&(x_end, vx))) = (eq.get(i), fx.get(j)) {
        let end = if s_end.val() <= x_end.val() {
            s_end
        } else {
            x_end
        };
        sum += vs * vx * (end - start);
        i += usize::from(s_end.val() == end.val());
        j += usize::from(x_end.val() == end.val());
        start = end;
    }
    Ok(correlation * sum)
}

#[inline]
fn eval_black_undiscounted_checked<T: Real>(
    fwd: T,
    strike: T,
    difference: T,
    std_dev: T,
    active_zero_vol: bool,
    is_call: bool,
) -> Result<T, ForwardQuantoVanillaError> {
    if std_dev.val() <= 0.0 {
        let gap = if is_call { difference } else { -difference };
        if gap.val() == 0.0 && (gap.has_nonzero_derivative_lanes() || active_zero_vol) {
            return Err(ForwardQuantoVanillaError::DeterministicKink);
        }
        return Ok(gap.max_val(T::zero()));
    }
    Ok(black76_with_difference(
        fwd,
        strike,
        difference,
        std_dev,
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
        let option = Self {
            moneyness,
            reset_date,
            expiry_date,
            payment_date: expiry_date,
            is_call,
            payout,
            notional,
            known_reset_spot: None,
        };
        option.validate()?;
        Ok(option)
    }

    fn validate(&self) -> Result<(), ForwardQuantoVanillaError> {
        if !self.moneyness.all_lanes_finite()
            || self.moneyness.val() <= 0.
            || !self.notional.all_lanes_finite()
            || self.notional.val() <= 0.
            || self.expiry_date <= self.reset_date
        {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "DatedForwardVanillaOption requires moneyness > 0, notional > 0, and expiry_date > reset_date",
            ));
        }
        if self.payment_date < self.expiry_date {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "payment_date cannot precede expiry_date",
            ));
        }
        if self
            .known_reset_spot
            .is_some_and(|s| !s.all_lanes_finite() || s.val() <= 0.)
        {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "known_reset_spot must be finite and strictly positive",
            ));
        }
        Ok(())
    }

    pub fn with_payment_date(
        mut self,
        payment_date: Date,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        self.payment_date = payment_date;
        self.validate()?;
        Ok(self)
    }

    pub fn with_known_reset_spot(
        mut self,
        reset_spot: Option<T>,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        self.known_reset_spot = reset_spot;
        self.validate()?;
        Ok(self)
    }

    fn validate_market(
        &self,
        as_of: Date,
        spot: T,
        clock: &DayCounter,
        equity_vol: ForwardVolSource<'_, T>,
    ) -> Result<(), ForwardQuantoVanillaError> {
        self.validate()?;
        if as_of > self.expiry_date {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "as_of cannot exceed expiry_date",
            ));
        }
        if !spot.all_lanes_finite() || spot.val() <= 0. {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "spot must be finite and strictly positive",
            ));
        }
        equity_vol.validate(as_of, clock)
    }

    #[allow(clippy::too_many_arguments)]
    fn value<F: YieldTermStructure<T> + ?Sized, Q: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        spot: T,
        funding_curve: &F,
        dividend_curve: &Q,
        payment_discount: T,
        clock: &DayCounter,
        equity_vol: ForwardVolSource<'_, T>,
        quanto: Option<(ForwardVolSource<'_, T>, T)>,
    ) -> Result<QuantoForwardVanillaValuation<T>, ForwardQuantoVanillaError> {
        let funding = CashflowDiscount::new(funding_curve, clock, as_of)?;
        let dividends = CashflowDiscount::new(dividend_curve, clock, as_of)?;
        let adjustment = |start, end, log_m| match quanto {
            Some((fx_vol, rho)) => Ok(-forward_integrated_covariance(
                as_of, start, end, log_m, equity_vol, fx_vol, rho, clock,
            )?),
            None => Ok::<_, ForwardQuantoVanillaError>(T::zero()),
        };
        let pre_reset = as_of < self.reset_date;
        // Before reset use a unit return option. Afterwards the fixed spot
        // defines the cash strike and is no longer projected.
        let (pre_reset_quanto_factor, reset_anchor, base_forward, effective_strike) = if pre_reset {
            let pf_r = funding.at(self.reset_date)?;
            let pq_r = dividends.at(self.reset_date)?;
            let pf_e = funding.at(self.expiry_date)?;
            let pq_e = dividends.at(self.expiry_date)?;
            let factor = adjustment(as_of, self.reset_date, T::zero())?.exp();
            (
                factor,
                spot * (pq_r / pf_r) * factor,
                (pq_e / pq_r) / (pf_e / pf_r),
                self.moneyness,
            )
        } else {
            let reset = self
                .known_reset_spot
                .or_else(|| (as_of == self.reset_date).then_some(spot))
                .ok_or(ForwardQuantoVanillaError::MissingResetFixing(
                    self.reset_date,
                ))?;
            let pf_e = funding.at(self.expiry_date)?;
            let pq_e = dividends.at(self.expiry_date)?;
            (
                T::one(),
                reset,
                spot * (pq_e / pf_e),
                self.moneyness * reset,
            )
        };
        let start = self.reset_date.max(as_of);
        let base = if pre_reset { T::one() } else { spot };
        let growth = if (base_forward.val() - base.val()).abs() <= 0.01 * base.val() {
            // A small interval return can disappear from the quoted levels.
            forecast_log_growth(start, self.expiry_date, funding_curve, clock)
                .map_err(|_| DatedCashflowError::Value)?
                - forecast_log_growth(start, self.expiry_date, dividend_curve, clock)
                    .map_err(|_| DatedCashflowError::Value)?
        } else {
            ql_math::scaled_math::log_ratio(base_forward, base)
        };
        let log_m = ql_math::scaled_math::log_ratio(effective_strike, base) - growth;
        let log_adjustment = adjustment(start, self.expiry_date, log_m)?;
        let post_reset_quanto_factor = log_adjustment.exp();
        let effective_forward = base_forward * post_reset_quanto_factor;
        let (forward_variance, std_dev, active_zero) =
            equity_vol.forward_variance(as_of, start, self.expiry_date, log_m, clock)?;
        if [
            pre_reset_quanto_factor,
            post_reset_quanto_factor,
            reset_anchor,
            effective_forward,
            effective_strike,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() <= 0.)
            || !forward_variance.all_lanes_finite()
            || !std_dev.all_lanes_finite()
        {
            return Err(ForwardQuantoVanillaError::Numerical);
        }
        let adjusted_growth = growth + log_adjustment;
        let difference = if adjusted_growth.val().abs() < 0.01 {
            let initial = if pre_reset {
                T::one() - self.moneyness
            } else {
                (-self.moneyness).mul_add(reset_anchor, spot)
            };
            base.mul_add(adjusted_growth.exp_m1(), initial)
        } else {
            effective_forward - effective_strike
        };
        let option = eval_black_undiscounted_checked(
            effective_forward,
            effective_strike,
            difference,
            std_dev,
            active_zero,
            self.is_call,
        )?;
        let scale = match (self.payout, pre_reset) {
            (ForwardVanillaPayout::Standard, true) => self.notional * reset_anchor,
            (ForwardVanillaPayout::Performance, false) => self.notional / reset_anchor,
            _ => self.notional,
        };
        let npv = scale * payment_discount * option;
        if !npv.all_lanes_finite() {
            return Err(ForwardQuantoVanillaError::Numerical);
        }
        Ok(QuantoForwardVanillaValuation {
            npv,
            pre_reset_quanto_factor,
            post_reset_quanto_factor,
            forward_variance,
            reset_anchor,
            effective_forward,
            effective_strike,
        })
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
            self.validate_market(as_of, spot, clock, equity_vol)?;
            let disc_d = CashflowDiscount::new(domestic_curve, clock, as_of)?;
            let v = self.value(
                as_of,
                spot,
                domestic_curve,
                dividend_curve,
                disc_d.at(self.payment_date)?,
                clock,
                equity_vol,
                None,
            )?;
            Ok(ForwardVanillaValuation {
                npv: v.npv,
                forward_variance: v.forward_variance,
                reset_anchor: v.reset_anchor,
                effective_forward: v.effective_forward,
                effective_strike: v.effective_strike,
            })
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
        let option = Self {
            moneyness,
            reset_date,
            expiry_date,
            payment_date: expiry_date,
            is_call,
            payout,
            notional,
            fixed_fx_rate: T::one(),
            known_reset_spot: None,
        };
        option.vanilla().validate()?;
        Ok(option)
    }

    fn vanilla(&self) -> DatedForwardVanillaOption<T> {
        DatedForwardVanillaOption {
            moneyness: self.moneyness,
            reset_date: self.reset_date,
            expiry_date: self.expiry_date,
            payment_date: self.payment_date,
            is_call: self.is_call,
            payout: self.payout,
            notional: self.notional,
            known_reset_spot: self.known_reset_spot,
        }
    }

    fn validate_fx(&self) -> Result<(), ForwardQuantoVanillaError> {
        if !self.fixed_fx_rate.all_lanes_finite() || self.fixed_fx_rate.val() <= 0. {
            return Err(ForwardQuantoVanillaError::InvalidInput(
                "fixed_fx_rate must be finite and strictly positive",
            ));
        }
        Ok(())
    }

    pub fn with_fixed_fx_rate(
        mut self,
        fixed_fx_rate: T,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        self.fixed_fx_rate = fixed_fx_rate;
        self.validate_fx()?;
        Ok(self)
    }

    pub fn with_payment_date(
        mut self,
        payment_date: Date,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        self.payment_date = payment_date;
        self.vanilla().validate()?;
        Ok(self)
    }

    pub fn with_known_reset_spot(
        mut self,
        reset_spot: Option<T>,
    ) -> Result<Self, ForwardQuantoVanillaError> {
        self.known_reset_spot = reset_spot;
        self.vanilla().validate()?;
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
            let mut option = self.vanilla();
            option.validate_market(as_of, spot, clock, equity_vol)?;
            self.validate_fx()?;
            if !correlation.all_lanes_finite() || correlation.val().abs() > 1. {
                return Err(ForwardQuantoVanillaError::InvalidInput(
                    "invalid spot or correlation outside [-1, 1]",
                ));
            }
            fx_vol.validate(as_of, clock)?;
            let disc_d = CashflowDiscount::new(domestic_curve, clock, as_of)?;
            option.notional *= self.fixed_fx_rate;
            option.value(
                as_of,
                spot,
                foreign_curve,
                dividend_curve,
                disc_d.at(self.payment_date)?,
                clock,
                equity_vol,
                Some((fx_vol, correlation)),
            )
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
