//! Day-count-aware interest rates. Hybrid conventions are chosen at the cashflow
//! level, not by comparing the elapsed time of a direct conversion to one coupon.

use ql_ad::{Real, TapeScope};
use ql_time::{Date, DayCounter, Frequency};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compounding {
    Simple,
    Compounded(Frequency),
    Continuous,
    SimpleThenCompounded(Frequency),
    CompoundedThenSimple(Frequency),
}

impl Compounding {
    pub fn frequency(self) -> Frequency {
        match self {
            Self::Simple | Self::Continuous => Frequency::NoFrequency,
            Self::Compounded(f) | Self::SimpleThenCompounded(f) | Self::CompoundedThenSimple(f) => {
                f
            }
        }
    }

    fn validate(self) -> Result<(), InterestRateError> {
        if !matches!(self, Self::Simple | Self::Continuous)
            && matches!(self.frequency(), Frequency::NoFrequency | Frequency::Once)
        {
            return Err(InterestRateError::InvalidFrequency);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum InterestRateError {
    #[error("non-finite interest-rate input or output")]
    NonFinite,
    #[error("periodic compounding requires a positive, recurring frequency")]
    InvalidFrequency,
    #[error("mixed compounding requires a cashflow leg")]
    MixedCompounding,
    #[error("invalid accrual time, date order, or coupon reference period")]
    InvalidPeriod,
    #[error("compound and discount factors and the periodic compounding base must be positive")]
    InvalidFactor,
}

fn finite<T: Real>(v: T) -> Result<T, InterestRateError> {
    v.all_lanes_finite()
        .then_some(v)
        .ok_or(InterestRateError::NonFinite)
}

fn positive<T: Real>(v: T) -> Result<T, InterestRateError> {
    (finite(v)?.val() > 0.0)
        .then_some(v)
        .ok_or(InterestRateError::InvalidFactor)
}

fn time<T: Real>(t: T) -> Result<T, InterestRateError> {
    (finite(t)?.val() >= 0.0)
        .then_some(t)
        .ok_or(InterestRateError::InvalidPeriod)
}

/// The optional pair gives the reference coupon period for day counters such as Actual/Actual ICMA.
fn year_fraction<T: Real>(
    dc: &DayCounter,
    start: Date,
    end: Date,
    reference: Option<(Date, Date)>,
) -> Result<T, InterestRateError> {
    if end < start || reference.is_some_and(|(a, b)| a >= b) {
        return Err(InterestRateError::InvalidPeriod);
    }
    let (a, b) = reference.unzip();
    time(T::from_f64(dc.year_fraction(start, end, a, b)))
}

/// Annualized rate with deterministic time measured by its day counter.
/// Periodic rates require a positive compounding base; dates use an optional
/// reference coupon period for conventions that need one.
#[derive(Debug, Clone, PartialEq)]
pub struct InterestRate<T: Real = f64> {
    rate: T,
    day_counter: DayCounter,
    compounding: Compounding,
}

impl<T: Real> InterestRate<T> {
    pub fn try_new(
        rate: T,
        day_counter: DayCounter,
        compounding: Compounding,
    ) -> Result<Self, InterestRateError> {
        finite(rate)?;
        compounding.validate()?;
        if let Compounding::Compounded(f) = compounding
            && rate.val() <= -(f.periods_per_year() as f64)
        {
            return Err(InterestRateError::InvalidFactor);
        }
        Ok(Self {
            rate,
            day_counter,
            compounding,
        })
    }

    pub fn rate(&self) -> T {
        self.rate
    }
    pub fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }
    pub fn compounding(&self) -> Compounding {
        self.compounding
    }

    // Annualized continuous rate, including the simple-interest limit as t -> 0.
    fn force(&self, t: T) -> Result<T, InterestRateError> {
        time(t)?;
        let r = self.rate;
        let (x, scale) = match self.compounding {
            Compounding::Continuous => return Ok(r),
            Compounding::Simple => (r * t, None),
            Compounding::Compounded(freq) => {
                let f = freq.periods_per_year() as f64;
                (r / f, Some(f))
            }
            _ => return Err(InterestRateError::MixedCompounding),
        };
        // r * log1p(x)/x retains the leading rate if x itself underflows.
        if x.val().abs() < 1e-6 {
            return finite(r * (T::one() + x * (x * (T::from_f64(1. / 3.) - x / 4.) - 0.5)));
        }
        let log_base = match scale {
            Some(f) if x.val() < -0.5 => ((r + f) / f).ln(),
            None if x.val() < -0.5 => positive(r.mul_add(t, T::one()))?.ln(),
            _ => x.ln_1p(),
        };
        finite(match scale {
            Some(f) => log_base * f,
            None => log_base / t,
        })
    }

    pub fn compound_factor(&self, t: T) -> Result<T, InterestRateError> {
        TapeScope::rollback_on_err(|| {
            if self.compounding == Compounding::Simple {
                return positive(self.rate.mul_add(time(t)?, T::one()));
            }
            positive((self.force(t)? * t).exp())
        })
    }

    pub fn discount_factor(&self, t: T) -> Result<T, InterestRateError> {
        TapeScope::rollback_on_err(|| {
            if self.compounding == Compounding::Simple {
                return positive(T::one() / self.compound_factor(t)?);
            }
            positive((-self.force(t)? * t).exp())
        })
    }

    pub fn compound_factor_between(
        &self,
        start: Date,
        end: Date,
        reference: Option<(Date, Date)>,
    ) -> Result<T, InterestRateError> {
        self.compound_factor(year_fraction(&self.day_counter, start, end, reference)?)
    }

    pub fn discount_factor_between(
        &self,
        start: Date,
        end: Date,
        reference: Option<(Date, Date)>,
    ) -> Result<T, InterestRateError> {
        self.discount_factor(year_fraction(&self.day_counter, start, end, reference)?)
    }

    /// The unit factor over zero time has quoted implied rate zero.
    pub fn implied_rate(
        compound: T,
        day_counter: DayCounter,
        compounding: Compounding,
        t: T,
    ) -> Result<Self, InterestRateError> {
        TapeScope::rollback_on_err(|| {
            positive(compound)?;
            time(t)?;
            if t.val() == 0.0 && compound.val() != 1.0 {
                return Err(InterestRateError::InvalidPeriod);
            }
            if t.val() > 0.0 && compounding == Compounding::Simple {
                return Self::quote_at((compound - 1.0) / t, day_counter, compounding, t);
            }
            let force = if t.val() == 0.0 {
                T::zero()
            } else {
                compound.ln() / t
            };
            Self::from_force(force, day_counter, compounding, t)
        })
    }

    fn from_force(
        force: T,
        dc: DayCounter,
        comp: Compounding,
        t: T,
    ) -> Result<Self, InterestRateError> {
        comp.validate()?;
        let r = match comp {
            Compounding::Simple | Compounding::Continuous | Compounding::Compounded(_)
                if t.val() == 0.0 =>
            {
                T::zero()
            }
            Compounding::Continuous => force,
            Compounding::Simple | Compounding::Compounded(_) => {
                let f = comp.frequency().periods_per_year() as f64;
                let x = if comp == Compounding::Simple {
                    force * t
                } else {
                    force / f
                };
                if x.val().abs() < 1e-6 {
                    // force * expm1(x)/x avoids a zero numerator at tiny tenors.
                    force * (T::one() + x * (x * (T::from_f64(1. / 6.) + x / 24.) + 0.5))
                } else if comp == Compounding::Simple {
                    x.exp_m1() / t
                } else {
                    x.exp_m1() * f
                }
            }
            _ => return Err(InterestRateError::MixedCompounding),
        };
        Self::quote_at(r, dc, comp, t)
    }

    fn quote_at(r: T, dc: DayCounter, comp: Compounding, t: T) -> Result<Self, InterestRateError> {
        let quote = Self::try_new(r, dc, comp)?;
        // A positive implied factor can round down to the unattainable simple rate -1/t.
        if comp == Compounding::Simple && r.val().mul_add(t.val(), 1.0) <= 0.0 {
            return Err(InterestRateError::InvalidFactor);
        }
        Ok(quote)
    }

    pub fn implied_rate_between(
        compound: T,
        dc: DayCounter,
        comp: Compounding,
        start: Date,
        end: Date,
        reference: Option<(Date, Date)>,
    ) -> Result<Self, InterestRateError> {
        let t = year_fraction(&dc, start, end, reference)?;
        Self::implied_rate(compound, dc, comp, t)
    }

    pub fn equivalent_rate(&self, comp: Compounding, t: T) -> Result<Self, InterestRateError> {
        TapeScope::rollback_on_err(|| {
            Self::from_force(self.force(t)?, self.day_counter.clone(), comp, t)
        })
    }

    pub fn equivalent_rate_between(
        &self,
        dc: DayCounter,
        comp: Compounding,
        start: Date,
        end: Date,
        reference: Option<(Date, Date)>,
    ) -> Result<Self, InterestRateError> {
        TapeScope::rollback_on_err(|| {
            let t_src = year_fraction(&self.day_counter, start, end, reference)?;
            let t_dst: T = year_fraction(&dc, start, end, reference)?;
            let force = self.force(t_src)?;
            let force = if t_dst.val() == 0.0 {
                if t_src.val() != 0.0 && force.val() != 0.0 {
                    return Err(InterestRateError::InvalidPeriod);
                }
                T::zero()
            } else {
                force * (t_src / t_dst)
            };
            Self::from_force(force, dc, comp, t_dst)
        })
    }
}
