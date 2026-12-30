//! Dated overnight coupons. Daily averaging is exact (no arithmetic convexity adjustment).
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{
    FixingPolicy, IndexFixings, IndexObservation, RateIndex, RateIndexError, YieldTermStructure,
    forecast_log_growth,
};
use ql_math::sample_moments::OrderedSum;
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, TimeError};
use std::sync::Arc;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OvernightAveraging {
    #[default]
    Compounded,
    Arithmetic,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OvernightConvention {
    pub averaging: OvernightAveraging,
    /// Business days from the interest value date to the observed fixing.
    /// None uses the index's intrinsic fixing lag.
    pub lookback_days: Option<u32>,
    pub lockout_days: usize,
    pub observation_shift: bool,
    /// Add the spread to each daily fixing before compounding and applying gearing.
    pub daily_spread: bool,
}

/// Bounds on each daily fixing (including the spread only if compounded daily).
/// Neither gearing nor an external coupon spread is part of these strikes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OvernightLocalBounds<T: Real = f64> {
    Cap(T),
    Floor(T),
    Collar { floor: T, cap: T },
}
impl<T: Real> OvernightLocalBounds<T> {
    fn valid(self) -> bool {
        match self {
            Self::Cap(k) | Self::Floor(k) => k.all_lanes_finite(),
            Self::Collar { floor, cap } => {
                floor.all_lanes_finite() && cap.all_lanes_finite() && floor.val() <= cap.val()
            }
        }
    }
    fn apply(self, rate: T) -> T {
        match self {
            Self::Cap(k) => rate.min_val(k),
            Self::Floor(k) => rate.max_val(k),
            Self::Collar { floor, cap } => rate.max_val(floor).min_val(cap),
        }
    }
    // Test the unrounded inside quote and retain both terms on a tie.
    fn apply_inside(self, rate: T, spread: T) -> (T, T) {
        let quote = Wide::from_f64(rate.val()) + Wide::from_f64(spread.val());
        let below = |k: T| (quote - Wide::from_f64(k.val())).hi < 0.;
        let above = |k: T| (quote - Wide::from_f64(k.val())).hi > 0.;
        match self {
            Self::Floor(k) | Self::Collar { floor: k, .. } if below(k) => (k, T::zero()),
            Self::Cap(k) | Self::Collar { cap: k, .. } if above(k) => (k, T::zero()),
            _ => (rate, spread),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OvernightLocalProjection {
    KnownOnly,
    /// Treat each unresolved deposit forward as deterministic, not as the
    /// expected payoff of an option on correlated stochastic daily rates.
    DeterministicForwards,
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum OvernightCouponError {
    #[error("invalid overnight coupon dates, accrual fraction, or observation count")]
    InvalidPeriod,
    #[error("incompatible overnight index or averaging convention")]
    InvalidConvention,
    #[error("nonpositive daily compound factor")]
    InvalidGrowth,
    #[error("local bound needs an unresolved overnight reset on {0:?}")]
    UnresolvedLocalReset(Date),
    #[error("invalid overnight coupon input or non-finite result")]
    InvalidValue,
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

/// One interest period, its possibly shifted weighting period and the actual
/// deposit observed for it (which can repeat during a lockout).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OvernightReset {
    pub interest_start: Date,
    pub interest_end: Date,
    pub weight_start: Date,
    pub weight_end: Date,
    pub weight: f64,
    pub observation: IndexObservation,
}

// A fixing holiday can leave a gap even when each deposit is held in full.
pub(crate) fn contiguous_deposits(resets: &[OvernightReset]) -> Option<(Date, Date)> {
    let start = resets.first()?.observation.value_date;
    let mut end = start;
    for r in resets {
        if r.weight_start != end
            || r.weight_start != r.observation.value_date
            || r.weight_end != r.observation.maturity_date
        {
            return None;
        }
        end = r.weight_end;
    }
    Some((start, end))
}

#[derive(Debug)]
pub struct OvernightMarket<'a, C: ?Sized> {
    pub as_of: Date,
    pub history: &'a IndexFixings,
    pub policy: FixingPolicy,
    pub forward: &'a C,
    /// Time convention of the forwarding curve, not of the coupon or index.
    pub curve_clock: &'a DayCounter,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OvernightCouponValue<T: Real = f64> {
    pub rate: T,
    pub amount: T,
    pub effective_index_rate: T,
    /// Quoted spread if external, or its annualized contribution before gearing if daily.
    pub effective_spread: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OvernightBoundedValue<T: Real = f64> {
    pub plain: OvernightCouponValue<T>,
    pub bounded_rate: T,
    pub bounded_amount: T,
    /// True only if every applied reset came from fixing history.
    pub all_known: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OvernightCoupon {
    index: Arc<RateIndex>,
    start: Date,
    end: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    coupon_dc: DayCounter,
    reference: (Date, Date),
    convention: OvernightConvention,
    accrual: f64,
    shifted: bool,
    separate_computation: bool,
    resets: Vec<OvernightReset>,
}

fn accrual(
    dc: &DayCounter,
    a: Date,
    b: Date,
    reference: Option<(Date, Date)>,
) -> Result<f64, OvernightCouponError> {
    let (s, e) = reference.unzip();
    let dt = dc.year_fraction(a, b, s, e);
    if dt > 0. && dt.is_finite() {
        Ok(dt)
    } else {
        Err(OvernightCouponError::InvalidPeriod)
    }
}

pub(crate) fn scaled_cash<T: Real>(rate: T, year_fraction: f64, notional: f64) -> T {
    let scale = year_fraction * notional;
    if scale.is_normal() {
        rate * scale
    } else {
        ql_ad::sum_products(&[(Wide::from_f64(year_fraction) * notional, [rate])])
    }
}

fn validate_amount<T: Real>(
    notional: f64,
    gearing: T,
    spread: T,
) -> Result<(), OvernightCouponError> {
    if !notional.is_finite()
        || notional < 0.
        || !gearing.all_lanes_finite()
        || !spread.all_lanes_finite()
    {
        return Err(OvernightCouponError::InvalidValue);
    }
    Ok(())
}

impl OvernightCoupon {
    pub fn resolve(
        index: Arc<RateIndex>,
        start: Date,
        end: Date,
        payment: Date,
        coupon_dc: DayCounter,
        convention: OvernightConvention,
    ) -> Result<Self, OvernightCouponError> {
        Self::resolve_with_periods(
            index, start, end, payment, coupon_dc, convention, None, None,
        )
    }

    /// Optional reference dates govern the contractual day counter. A separate
    /// rate-computation period supports in-advance averaging; it cannot extend
    /// past the contractual period's end or start after the contractual start.
    /// With a distinct computation window, the arithmetic mean is normalized
    /// by the observed index weights, not by the contractual payment accrual.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_with_periods(
        index: Arc<RateIndex>,
        start: Date,
        end: Date,
        payment: Date,
        coupon_dc: DayCounter,
        convention: OvernightConvention,
        reference_period: Option<(Date, Date)>,
        computation_period: Option<(Date, Date)>,
    ) -> Result<Self, OvernightCouponError> {
        let reference = reference_period.unwrap_or((start, end));
        let (cs, ce) = computation_period.unwrap_or((start, end));
        if start >= end
            || payment < end
            || reference.0 >= reference.1
            || cs >= ce
            || cs > start
            || ce > end
        {
            return Err(OvernightCouponError::InvalidPeriod);
        }
        let lag = convention.lookback_days.unwrap_or(index.fixing_days());
        let shifted = convention.observation_shift && lag > 0;
        if !index.is_overnight()
            || (convention.averaging == OvernightAveraging::Arithmetic
                && (lag != index.fixing_days()
                    || convention.observation_shift
                    || convention.lockout_days != 0
                    || convention.daily_spread))
        {
            return Err(OvernightCouponError::InvalidConvention);
        }
        let lag = i32::try_from(lag).map_err(|_| OvernightCouponError::InvalidConvention)?;
        use BusinessDayConvention::{Following, Preceding};
        let cal = index.fixing_calendar();
        let mut cursor = cal.try_adjust(cs, Preceding)?;
        let stop = cal.try_adjust(ce, Following)?;
        let n = cal.business_days_between_with(cursor, stop, true, false);
        if !(1..=100_000).contains(&n) || convention.lockout_days >= n as usize {
            return Err(OvernightCouponError::InvalidPeriod);
        }
        let mut resets = Vec::with_capacity(n as usize);
        while cursor < stop {
            let day = Date::from_days(
                cursor
                    .days()
                    .checked_add(1)
                    .ok_or(OvernightCouponError::InvalidPeriod)?,
            );
            let next = cal.try_adjust(day, Following)?;
            let fixing = if lag == 0 {
                cursor
            } else {
                cal.try_advance(cursor, Period::Days(-lag), Preceding, false)?
            };
            let observation = index.resolve(fixing)?;
            let (interest_start, interest_end) = (cursor.max(cs), next.min(ce));
            let (weight_start, weight_end) = if shifted {
                (observation.value_date, observation.maturity_date)
            } else {
                (interest_start, interest_end)
            };
            let weight = accrual(index.day_counter(), weight_start, weight_end, None)?;
            resets.push(OvernightReset {
                interest_start,
                interest_end,
                weight_start,
                weight_end,
                weight,
                observation,
            });
            cursor = next;
        }
        if convention.lockout_days != 0 {
            let cut = resets.len() - convention.lockout_days;
            let anchor = resets[cut - 1].observation;
            for r in &mut resets[cut..] {
                r.observation = anchor;
            }
        }
        let accrual = accrual(&coupon_dc, start, end, Some(reference))?;
        Ok(Self {
            index,
            start,
            end,
            payment,
            ex_coupon: None,
            coupon_dc,
            reference,
            convention,
            accrual,
            shifted,
            separate_computation: (cs, ce) != (start, end),
            resets,
        })
    }

    pub fn with_ex_coupon_date(mut self, date: Date) -> Result<Self, OvernightCouponError> {
        if date > self.payment {
            return Err(OvernightCouponError::InvalidPeriod);
        }
        self.ex_coupon = Some(date);
        Ok(self)
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        self.ex_coupon
    }
    pub fn accrual_start(&self) -> Date {
        self.start
    }
    pub fn accrual_end(&self) -> Date {
        self.end
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual
    }
    pub fn index(&self) -> &RateIndex {
        &self.index
    }
    pub fn day_counter(&self) -> &DayCounter {
        &self.coupon_dc
    }
    /// Index-basis span used to annualize a compounded return, not the
    /// contractual fraction used to turn that rate into a cash payment.
    pub fn compounding_fraction(&self) -> Result<f64, OvernightCouponError> {
        self.compounding_fraction_to(
            self.resets
                .last()
                .expect("resolved coupon has resets")
                .weight_end,
        )
    }
    fn compounding_fraction_to(&self, weight_end: Date) -> Result<f64, OvernightCouponError> {
        accrual(
            self.index.day_counter(),
            self.resets[0].weight_start,
            weight_end,
            None,
        )
    }
    pub fn convention(&self) -> OvernightConvention {
        self.convention
    }
    pub fn resets(&self) -> &[OvernightReset] {
        &self.resets
    }
    /// Forward discount endpoints when every fixing is future and the
    /// entire compounded index return reduces to one discount ratio.
    pub fn projected_growth_dates(&self, as_of: Date) -> Option<(Date, Date)> {
        if self.resets.first()?.observation.fixing_date <= as_of
            || self.convention.averaging != OvernightAveraging::Compounded
            || self.convention.daily_spread
        {
            return None;
        }
        contiguous_deposits(&self.resets)
    }

    pub fn latest_observation_maturity(&self) -> Date {
        self.resets
            .last()
            .expect("resolved coupon has resets")
            .observation
            .maturity_date
    }

    fn validate_inputs<T: Real>(
        &self,
        history: &IndexFixings,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<(), OvernightCouponError> {
        validate_amount(notional, gearing, spread)?;
        if history.index() != self.index.as_ref() {
            return Err(RateIndexError::WrongHistory.into());
        }
        Ok(())
    }

    pub fn value<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<OvernightCouponValue<T>, OvernightCouponError> {
        Ok(self.value_with_status(market, notional, gearing, spread)?.0)
    }

    // A cash-only query need not resolve an index rate just to multiply it
    // by a passive zero. A spread inside the daily factors is geared too.
    fn ungeared_cash<T: Real>(
        &self,
        spread: T,
        year_fraction: f64,
        notional: f64,
    ) -> Result<T, OvernightCouponError> {
        let cash = if self.convention.daily_spread {
            T::zero()
        } else {
            scaled_cash(spread, year_fraction, notional)
        };
        cash.all_lanes_finite()
            .then_some(cash)
            .ok_or(OvernightCouponError::InvalidValue)
    }

    pub(crate) fn cash_amount<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<T, OvernightCouponError> {
        TapeScope::rollback_on_err(|| {
            if gearing.val() == 0. && !gearing.has_nonzero_derivative_lanes() {
                self.validate_inputs(market.history, notional, gearing, spread)?;
                self.ungeared_cash(spread, self.accrual, notional)
            } else {
                Ok(self.value(market, notional, gearing, spread)?.amount)
            }
        })
    }

    /// Return the plain value and whether every applied reset was historical
    /// under the supplied as-of/publication policy.
    pub fn value_with_status<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<(OvernightCouponValue<T>, bool), OvernightCouponError> {
        TapeScope::rollback_on_err(|| {
            self.validate_inputs(market.history, notional, gearing, spread)?;
            let v = self.value_to(
                (self.end, self.accrual),
                market,
                notional,
                gearing,
                spread,
                None,
            )?;
            Ok((v.plain, v.all_known))
        })
    }

    /// Jointly bound the applied daily fixings before averaging/compounding,
    /// then apply gearing and any external spread. Returns undiscounted cash.
    pub fn local_bounded_value<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
        bounds: OvernightLocalBounds<T>,
        projection: OvernightLocalProjection,
    ) -> Result<OvernightBoundedValue<T>, OvernightCouponError> {
        TapeScope::rollback_on_err(|| {
            self.validate_inputs(market.history, notional, gearing, spread)?;
            if !bounds.valid() {
                return Err(OvernightCouponError::InvalidValue);
            }
            self.value_to(
                (self.end, self.accrual),
                market,
                notional,
                gearing,
                spread,
                Some((bounds, projection)),
            )
        })
    }

    /// Accrued cash measured at `date` with information available as of the
    /// market's explicit as-of date. Payment-day entitlement belongs to the swap.
    pub fn accrued_amount<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        date: Date,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<T, OvernightCouponError> {
        TapeScope::rollback_on_err(|| {
            self.validate_inputs(market.history, notional, gearing, spread)?;
            let Some(fraction) = ql_curves::ex_coupon_accrual_fraction(
                date,
                self.start,
                self.end,
                self.payment,
                self.ex_coupon,
                &self.coupon_dc,
                self.reference,
            )
            .map_err(|_| OvernightCouponError::InvalidPeriod)?
            else {
                return Ok(T::zero());
            };
            if gearing.val() == 0. && !gearing.has_nonzero_derivative_lanes() {
                return self.ungeared_cash(spread, fraction, notional);
            }
            Ok(self
                .value_to(
                    (date.min(self.end), fraction),
                    market,
                    notional,
                    gearing,
                    spread,
                    None,
                )?
                .plain
                .amount)
        })
    }

    fn visit_market<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        date: Date,
        n: usize,
        local: Option<OvernightLocalProjection>,
        apply: impl FnMut(CouponInput<T>) -> Result<(), OvernightCouponError>,
    ) -> Result<(), OvernightCouponError> {
        self.visit(
            market,
            date,
            n,
            local,
            |s, e| {
                Ok(forecast_log_growth(
                    s,
                    e,
                    market.forward,
                    market.curve_clock,
                )?)
            },
            apply,
        )
    }

    fn value_to<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        (date, amount_fraction): (Date, f64),
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
        local: Option<(OvernightLocalBounds<T>, OvernightLocalProjection)>,
    ) -> Result<OvernightBoundedValue<T>, OvernightCouponError> {
        let (n, tau) = self.window(date)?;
        self.aggregate(
            tau,
            amount_fraction,
            (notional, gearing, spread),
            local.map(|v| v.0),
            |v| v,
            |apply| self.visit_market(market, date, n, local.map(|v| v.1), apply),
        )
    }

    /// Resolve history and aligned growth intervals once for a state-dependent
    /// model. The same reset order and weighting rules govern every state.
    #[doc(hidden)]
    pub fn prepare_projection<A: Copy, C: ?Sized, E: From<OvernightCouponError>>(
        &self,
        market: &OvernightMarket<'_, C>,
        project: impl FnMut(Date, Date) -> Result<A, E>,
    ) -> Result<OvernightProjection<'_, A>, E> {
        TapeScope::rollback_on_err(|| {
            let (n, tau) = self.window(self.end)?;
            let mut steps = Vec::new();
            self.visit(market, self.end, n, None, project, |step| {
                steps.push(step);
                Ok(())
            })?;
            Ok(OvernightProjection {
                coupon: self,
                steps,
                tau,
            })
        })
    }

    fn window(&self, date: Date) -> Result<(usize, f64), OvernightCouponError> {
        let n = self.resets.partition_point(|r| r.interest_start < date);
        let last = self
            .resets
            .get(
                n.checked_sub(1)
                    .ok_or(OvernightCouponError::InvalidPeriod)?,
            )
            .ok_or(OvernightCouponError::InvalidPeriod)?;
        let weight_end = if self.shifted {
            last.weight_end
        } else {
            last.weight_end.min(date)
        };
        let tau = match self.convention.averaging {
            // If the computation period is separate, average its actual fixing
            // weights, then apply that rate to the contractual accrued fraction.
            OvernightAveraging::Arithmetic if self.separate_computation => {
                let span = if weight_end == last.weight_end {
                    last.weight
                } else {
                    accrual(
                        self.index.day_counter(),
                        last.weight_start,
                        weight_end,
                        None,
                    )?
                };
                self.resets[..n - 1].iter().map(|r| r.weight).sum::<f64>() + span
            }

            OvernightAveraging::Arithmetic => {
                accrual(&self.coupon_dc, self.start, date, Some(self.reference))?
            }
            OvernightAveraging::Compounded => self.compounding_fraction_to(weight_end)?,
        };
        Ok((n, tau))
    }

    fn visit<A, C: ?Sized, E: From<OvernightCouponError>>(
        &self,
        market: &OvernightMarket<'_, C>,
        date: Date,
        n: usize,
        local: Option<OvernightLocalProjection>,
        mut project: impl FnMut(Date, Date) -> Result<A, E>,
        mut apply: impl FnMut(CouponInput<A>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut projected = None;
        let mut last_fixing = None;
        for r in &self.resets[..n] {
            let obs = r.observation;
            let end = if self.shifted {
                r.weight_end
            } else {
                r.weight_end.min(date)
            };
            let span = if end == r.weight_end {
                r.weight
            } else {
                accrual(self.index.day_counter(), r.weight_start, end, None)?
            };
            let known = self
                .index
                .historical_fixing(obs.fixing_date, market.as_of, market.policy, market.history)
                .map_err(OvernightCouponError::from)?;
            if known.is_none() && local == Some(OvernightLocalProjection::KnownOnly) {
                return Err(OvernightCouponError::UnresolvedLocalReset(obs.fixing_date).into());
            }
            let aligned = known.is_none()
                && local.is_none()
                && self.convention.averaging == OvernightAveraging::Compounded
                && !self.convention.daily_spread
                && r.weight_start == obs.value_date
                && end == obs.maturity_date;
            if let Some((s, e)) = projected
                && (!aligned || e != obs.value_date)
            {
                apply(CouponInput::Growth(project(s, e)?))?;
                projected = None;
            }
            if aligned {
                let start = projected.map_or(obs.value_date, |(s, _)| s);
                projected = Some((start, obs.maturity_date));
                continue;
            }
            // Annual CDI uses an integer number of business days. All
            // other periods have index-basis year fractions.
            let weight = if self.index.is_annual_effective()
                && self.convention.averaging == OvernightAveraging::Compounded
            {
                f64::from(
                    self.index
                        .fixing_calendar()
                        .business_days_between(r.weight_start, end),
                )
            } else {
                span
            };
            let input = if let Some(rate) = known {
                CouponInput::Known(rate, weight)
            } else if last_fixing == Some(obs.fixing_date) {
                CouponInput::Repeat(weight)
            } else {
                CouponInput::Deposit(
                    project(obs.value_date, obs.maturity_date)?,
                    obs.year_fraction,
                    weight,
                )
            };
            apply(input)?;
            last_fixing = Some(obs.fixing_date);
        }
        if let Some((s, e)) = projected {
            apply(CouponInput::Growth(project(s, e)?))?;
        }
        Ok(())
    }

    fn aggregate<T: Real, A>(
        &self,
        tau: f64,
        amount_fraction: f64,
        (notional, gearing, spread): (f64, T, T),
        local: Option<OvernightLocalBounds<T>>,
        growth: impl Fn(A) -> T,
        visit: impl FnOnce(
            &mut dyn FnMut(CouponInput<A>) -> Result<(), OvernightCouponError>,
        ) -> Result<(), OvernightCouponError>,
    ) -> Result<OvernightBoundedValue<T>, OvernightCouponError> {
        let mut annual = (self.index.is_annual_effective()
            && self.convention.averaging == OvernightAveraging::Compounded)
            .then(|| annual::CouponGrowth::new(self.convention.daily_spread));
        let mut simple = daily_spread::CouponGrowth::new(self.convention.daily_spread);
        let mut sum = OrderedSum::default();
        let mut bounded_sum = OrderedSum::default();
        let mut all_known = true;
        let mut last_rate = T::zero();
        visit(&mut |input| {
            all_known &= matches!(input, CouponInput::Known(..));
            if let CouponInput::Growth(g) = input {
                let z = growth(g);
                if !z.all_lanes_finite() {
                    return Err(RateIndexError::InvalidProjection.into());
                }
                if let Some(ac) = &mut annual {
                    ac.project(z)
                } else {
                    simple.project(z)?
                }
                return Ok(());
            }
            let (f, span) = input.fixing(&self.index, &mut last_rate, &growth)?;
            if let Some(ac) = &mut annual {
                ac.observe(f, spread, span as i32, local)?;
            } else if self.convention.averaging == OvernightAveraging::Compounded {
                simple.observe(
                    f,
                    self.convention.daily_spread.then_some(spread),
                    span,
                    local,
                )?;
            } else {
                let weight = span / tau;
                sum.add(f * weight);
                if let Some(bounds) = local {
                    bounded_sum.add(bounds.apply(f) * weight);
                }
            }
            Ok(())
        })?;
        if let Some(ac) = annual {
            return ac.result(
                gearing,
                spread,
                notional,
                amount_fraction,
                tau,
                local.is_some(),
                all_known,
            );
        }
        if self.convention.averaging == OvernightAveraging::Compounded {
            return simple.result(
                gearing,
                spread,
                notional,
                amount_fraction,
                tau,
                self.convention.daily_spread,
                local.is_some(),
                all_known,
            );
        }
        let effective_index_rate = sum.value();
        let effective_spread = spread;
        let rate = gearing.mul_add(effective_index_rate, spread);
        let amount = scaled_cash(rate, amount_fraction, notional);
        if [rate, amount, effective_index_rate, effective_spread]
            .iter()
            .any(|x| !x.all_lanes_finite())
        {
            return Err(OvernightCouponError::InvalidValue);
        }
        let (bounded_rate, bounded_amount) = if local.is_some() {
            let bounded = gearing.mul_add(bounded_sum.value(), spread);
            let cash = scaled_cash(bounded, amount_fraction, notional);
            if !bounded.all_lanes_finite() || !cash.all_lanes_finite() {
                return Err(OvernightCouponError::InvalidValue);
            }
            (bounded, cash)
        } else {
            (rate, amount)
        };
        Ok(OvernightBoundedValue {
            plain: OvernightCouponValue {
                rate,
                amount,
                effective_index_rate,
                effective_spread,
            },
            bounded_rate,
            bounded_amount,
            all_known,
        })
    }
}

// A projected interval, a published rate, an individual forecast or a
// lockout. Only the last three carry a separate interest-period weight.
#[derive(Clone, Copy)]
enum CouponInput<A> {
    Growth(A),
    Known(f64, f64),
    Deposit(A, f64, f64),
    Repeat(f64),
}

impl<A> CouponInput<A> {
    // A lockout reuses a fixing, not its interest-period weight.
    fn fixing<T: Real>(
        self,
        index: &RateIndex,
        last: &mut T,
        growth: impl FnOnce(A) -> T,
    ) -> Result<(T, f64), OvernightCouponError> {
        let (rate, w) = match self {
            Self::Known(r, w) => (T::from_f64(r), w),
            Self::Repeat(w) => (*last, w),
            Self::Deposit(g, a, w) => (index.fixing_from_log_growth(growth(g), a)?, w),
            Self::Growth(_) => return Err(OvernightCouponError::InvalidConvention),
        };
        *last = rate;
        Ok((rate, w))
    }
}

#[doc(hidden)]
pub struct OvernightProjection<'a, A> {
    coupon: &'a OvernightCoupon,
    steps: Vec<CouponInput<A>>,
    tau: f64,
}

impl<A: Copy> OvernightProjection<'_, A> {
    pub fn value<T: Real>(
        &self,
        notional: f64,
        gearing: T,
        spread: T,
        growth: impl Fn(A) -> T,
    ) -> Result<OvernightCouponValue<T>, OvernightCouponError> {
        TapeScope::rollback_on_err(|| {
            validate_amount(notional, gearing, spread)?;
            Ok(self
                .coupon
                .aggregate(
                    self.tau,
                    self.coupon.accrual,
                    (notional, gearing, spread),
                    None,
                    growth,
                    |apply| self.steps.iter().copied().try_for_each(apply),
                )?
                .plain)
        })
    }
}

mod annual;
mod daily_spread;
pub use daily_spread::{DailySpreadAccrual, implied_daily_spread};

mod cdi_swap;
pub use cdi_swap::*;
