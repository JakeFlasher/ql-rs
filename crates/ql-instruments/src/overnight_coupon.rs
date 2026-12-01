//! Dated overnight coupons. Daily averaging is exact (no arithmetic convexity adjustment).
use ql_ad::Real;
use ql_curves::{
    FixingPolicy, IndexFixings, IndexObservation, RateIndex, RateIndexError, YieldTermStructure,
    forecast_log_growth,
};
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
        if !notional.is_finite()
            || notional < 0.
            || !gearing.all_lanes_finite()
            || !spread.all_lanes_finite()
        {
            return Err(OvernightCouponError::InvalidValue);
        }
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

    /// Return the plain value and whether every applied reset was historical
    /// under the supplied as-of/publication policy.
    pub fn value_with_status<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<(OvernightCouponValue<T>, bool), OvernightCouponError> {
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
        self.validate_inputs(market.history, notional, gearing, spread)?;
        if date <= self.start || date > self.payment {
            return Ok(T::zero());
        }
        let stop = date.min(self.end);
        let ex = self.ex_coupon.is_some_and(|d| date >= d);
        let (a, b) = if ex {
            (stop, self.end)
        } else {
            (self.start, stop)
        };
        if a == b {
            return Ok(T::zero());
        }
        let fraction =
            self.coupon_dc
                .year_fraction(a, b, Some(self.reference.0), Some(self.reference.1));
        if !fraction.is_finite() || fraction < 0. {
            return Err(OvernightCouponError::InvalidPeriod);
        }
        // Some day counters assign zero time to distinct dates (e.g. NoLeap).
        // Such accrued cash does not require any fixing or forwarding curve lookup.
        if fraction == 0. {
            return Ok(T::zero());
        }
        let fraction = if ex { -fraction } else { fraction };
        Ok(self
            .value_to((stop, fraction), market, notional, gearing, spread, None)?
            .plain
            .amount)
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
        let mut tau = match self.convention.averaging {
            // If the computation period is separate, average its actual fixing
            // weights, then apply that rate to the contractual accrued fraction.
            OvernightAveraging::Arithmetic if self.separate_computation => 0.,

            OvernightAveraging::Arithmetic => {
                accrual(&self.coupon_dc, self.start, date, Some(self.reference))?
            }
            OvernightAveraging::Compounded => self.compounding_fraction_to(weight_end)?,
        };
        let mut sum = T::zero(); // sum of fixings x weights, or of log daily factors
        let mut bounded_sum = T::zero();
        let mut all_known = true;
        let mut excess = T::zero(); // additional log growth from a daily spread
        let mut projected = None;
        let flush =
            |range: &mut Option<(Date, Date)>, sum: &mut T| -> Result<(), OvernightCouponError> {
                if let Some((s, e)) = range.take() {
                    *sum += forecast_log_growth(s, e, market.forward, market.curve_clock)?;
                }
                Ok(())
            };
        let mut last_rate: Option<(Date, T)> = None;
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
            let known = self.index.historical_fixing(
                obs.fixing_date,
                market.as_of,
                market.policy,
                market.history,
            )?;
            if known.is_none() {
                all_known = false;
                if matches!(local, Some((_, OvernightLocalProjection::KnownOnly))) {
                    return Err(OvernightCouponError::UnresolvedLocalReset(obs.fixing_date));
                }
            }
            if known.is_none()
                && local.is_none()
                && self.convention.averaging == OvernightAveraging::Compounded
                && !self.convention.daily_spread
                && r.weight_start == obs.value_date
                && end == obs.maturity_date
            {
                // Only an aligned forecast interval has growth D(value)/D(maturity).
                if projected.is_some_and(|(_, e)| e != obs.value_date) {
                    flush(&mut projected, &mut sum)?;
                }
                let start = projected.map_or(obs.value_date, |(s, _)| s);
                projected = Some((start, obs.maturity_date));
                continue;
            }
            flush(&mut projected, &mut sum)?;
            let f = if let Some(h) = known {
                T::from_f64(h)
            } else if let Some((_, prev)) = last_rate.filter(|(d, _)| *d == obs.fixing_date) {
                prev
            } else {
                self.index
                    .forecast_fixing(obs.fixing_date, market.forward, market.curve_clock)?
            };
            last_rate = Some((obs.fixing_date, f));
            if let Some((bounds, _)) = local {
                let input = if self.convention.daily_spread {
                    f + spread
                } else {
                    f
                };
                if !input.all_lanes_finite() {
                    return Err(OvernightCouponError::InvalidValue);
                }
                let z = bounds.apply(input) * span;
                bounded_sum += match self.convention.averaging {
                    OvernightAveraging::Arithmetic => z,
                    OvernightAveraging::Compounded => checked_log_factor(z)?,
                };
            }
            let x = f * span;
            if self.convention.averaging == OvernightAveraging::Arithmetic {
                sum += x;
                if self.separate_computation {
                    tau += span;
                }
            } else {
                sum += checked_log_factor(x)?;
                if self.convention.daily_spread {
                    let e = spread * span / (T::one() + x);
                    excess += checked_log_factor(e)?;
                }
            }
        }
        flush(&mut projected, &mut sum)?;
        let base = if self.convention.averaging == OvernightAveraging::Compounded {
            sum.exp_m1()
        } else {
            sum
        };
        let effective_index_rate = base / tau;
        let effective_spread = if self.convention.daily_spread {
            sum.exp() * excess.exp_m1() / tau
        } else {
            spread
        };
        let rate = if self.convention.daily_spread {
            gearing * (sum + excess).exp_m1() / tau
        } else {
            gearing * effective_index_rate + spread
        };
        let amount = (rate * amount_fraction) * notional;
        if [rate, amount, effective_index_rate, effective_spread]
            .iter()
            .any(|x| !x.all_lanes_finite())
        {
            return Err(OvernightCouponError::InvalidValue);
        }
        let (bounded_rate, bounded_amount) = if local.is_some() {
            let base = match self.convention.averaging {
                OvernightAveraging::Arithmetic => bounded_sum,
                OvernightAveraging::Compounded => bounded_sum.exp_m1(),
            };
            let mut bounded = gearing * (base / tau);
            if !self.convention.daily_spread {
                bounded += spread;
            }
            let cash = bounded * amount_fraction * notional;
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

fn checked_log_factor<T: Real>(growth: T) -> Result<T, OvernightCouponError> {
    if !growth.all_lanes_finite() || growth.val() <= -1. {
        return Err(OvernightCouponError::InvalidGrowth);
    }
    Ok(growth.ln_1p())
}
