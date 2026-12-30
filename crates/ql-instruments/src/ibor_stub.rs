//! Plain in-advance stub coupons selecting one or two actual index deposits.
//! At-par forecasts and timing/optionlet adjustments are not used here.
use crate::{IborCouponValue, IndexMarket, overnight_coupon::scaled_cash};
use ql_ad::{RationalJet2Term, RationalJetCoeff, Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{RateIndex, RateIndexError, YieldTermStructure};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, TimeError};
use std::sync::Arc;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StubIndexSelection {
    Closest,
    Interpolated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StubIborConvention {
    pub selection: StubIndexSelection,
    /// None uses the fixing lag of the first candidate.
    pub fixing_days: Option<u32>,
    pub fixing_convention: BusinessDayConvention,
}

impl Default for StubIborConvention {
    fn default() -> Self {
        Self {
            selection: StubIndexSelection::Interpolated,
            fixing_days: None,
            fixing_convention: BusinessDayConvention::Preceding,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StubIborCandidate {
    pub index: Arc<RateIndex>,
    /// Caller-supplied denomination, e.g. *b"EUR". RateIndex does not
    /// encode currency; two blended observations must have the same label.
    pub currency: [u8; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct StubIborComponent {
    pub index: Arc<RateIndex>,
    pub maturity_date: Date,
    pub weight: f64,
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum StubIborError {
    #[error("invalid coupon or reference period")]
    InvalidPeriod,
    #[error("missing or incompatible stub index candidates")]
    InvalidCandidates,
    #[error("candidate deposit does not start on the accrual start date")]
    ValueDateMismatch,
    #[error("duplicate candidate maturity")]
    DuplicateMaturity,
    #[error("candidate maturities do not bracket the stub end date")]
    Unbracketed,
    #[error("expected one market per selected index, all at the same as-of date and fixing policy")]
    InvalidMarkets,
    #[error("invalid notional, gearing, spread or coupon value")]
    InvalidValue,
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

#[derive(Clone, Debug, PartialEq)]
pub struct StubIborCoupon {
    components: Vec<StubIborComponent>,
    day_weights: [u32; 2],
    fixing: Date,
    payment: Date,
    accrual: f64,
}

impl StubIborCoupon {
    pub fn resolve(
        candidates: &[StubIborCandidate],
        start: Date,
        end: Date,
        payment: Date,
        coupon_dc: DayCounter,
        reference: Option<(Date, Date)>,
        convention: StubIborConvention,
    ) -> Result<Self, StubIborError> {
        let (rs, re) = reference.unwrap_or((start, end));
        if start >= end || payment <= start || rs >= re {
            return Err(StubIborError::InvalidPeriod);
        }
        let accrual = coupon_dc.year_fraction(start, end, Some(rs), Some(re));
        if !(accrual.is_finite() && accrual > 0.) {
            return Err(StubIborError::InvalidPeriod);
        }
        let first = candidates.first().ok_or(StubIborError::InvalidCandidates)?;
        let lag = i32::try_from(convention.fixing_days.unwrap_or(first.index.fixing_days()))
            .map_err(|_| StubIborError::InvalidCandidates)?;
        let fixing_for = |index: &RateIndex| {
            index.fixing_calendar().try_advance(
                start,
                Period::Days(-lag),
                convention.fixing_convention,
                false,
            )
        };
        let fixing = fixing_for(&first.index)?;
        let mut dated = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            if candidate.index.is_overnight()
                || !candidate.currency.iter().all(u8::is_ascii_uppercase)
            {
                return Err(StubIborError::InvalidCandidates);
            }
            let obs = candidate.index.resolve(fixing)?;
            if obs.value_date != start {
                return Err(StubIborError::ValueDateMismatch);
            }
            dated.push((obs.maturity_date, candidate));
        }
        dated.sort_unstable_by_key(|&(mat, _)| mat);
        if dated.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(StubIborError::DuplicateMaturity);
        }
        let cut = dated.partition_point(|&(mat, _)| mat < end);
        let selected = if dated.get(cut).is_some_and(|x| x.0 == end) {
            &dated[cut..=cut]
        } else if convention.selection == StubIndexSelection::Closest {
            let i = if cut == 0 {
                0
            } else if cut == dated.len()
                || end.days().abs_diff(dated[cut - 1].0.days())
                    <= end.days().abs_diff(dated[cut].0.days())
            {
                cut - 1
            } else {
                cut
            };
            &dated[i..=i]
        } else if cut > 0 && cut < dated.len() {
            &dated[cut - 1..=cut]
        } else {
            return Err(StubIborError::Unbracketed);
        };
        let base = selected[0].1;
        let fixing = fixing_for(&base.index)?;
        let day_weights = match selected {
            [(short, _), (long, _)] => [
                long.days().abs_diff(end.days()),
                end.days().abs_diff(short.days()),
            ],
            _ => [1, 0],
        };
        let span = f64::from(day_weights[0] + day_weights[1]);
        let weights = day_weights.map(|n| f64::from(n) / span);
        let mut components = Vec::with_capacity(selected.len());
        for (&(maturity_date, c), weight) in selected.iter().zip(weights) {
            if c.currency != base.currency
                || c.index.fixing_days() != base.index.fixing_days()
                || c.index.day_counter() != base.index.day_counter()
                || c.index.fixing_calendar() != base.index.fixing_calendar()
            {
                return Err(StubIborError::InvalidCandidates);
            }
            if c.index.value_date(fixing)? != start {
                return Err(StubIborError::ValueDateMismatch);
            }
            components.push(StubIborComponent {
                index: c.index.clone(),
                maturity_date,
                weight,
            });
        }
        Ok(Self {
            components,
            day_weights,
            fixing,
            payment,
            accrual,
        })
    }

    /// Selected observations in increasing maturity order.
    pub fn components(&self) -> &[StubIborComponent] {
        &self.components
    }
    pub fn fixing_date(&self) -> Date {
        self.fixing
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }

    /// Market order is immaterial; fixings identify their own index. For
    /// heterogeneous curves use `IndexMarket<'_, dyn YieldTermStructure<T>>`.
    pub fn value<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        markets: &[IndexMarket<'_, C>],
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<IborCouponValue<T>, StubIborError> {
        TapeScope::rollback_on_err(|| {
            if !notional.is_finite()
                || notional < 0.
                || !gearing.all_lanes_finite()
                || gearing.val() == 0.
                || !spread.all_lanes_finite()
            {
                return Err(StubIborError::InvalidValue);
            }
            if markets.len() != self.components.len()
                || markets
                    .iter()
                    .any(|m| m.as_of != markets[0].as_of || m.policy != markets[0].policy)
            {
                return Err(StubIborError::InvalidMarkets);
            }
            let mut observations = [T::zero(); 2];
            for (slot, c) in observations.iter_mut().zip(&self.components) {
                let m = markets
                    .iter()
                    .find(|m| m.history.index() == &*c.index)
                    .ok_or(StubIborError::InvalidMarkets)?;
                *slot = c.index.fixing(
                    self.fixing,
                    m.as_of,
                    m.policy,
                    m.history,
                    m.forward,
                    m.curve_clock,
                )?;
            }
            let fixing = if self.components.len() == 1 {
                observations[0]
            } else {
                // Keep the civil-day ratio until after netting both rates and
                // their sensitivities. Rounded weights can spoil an exact offset.
                let [a, b] = self.day_weights.map(|x| Wide::from_f64(f64::from(x)));
                let span = u64::from(self.day_weights[0] + self.day_weights[1]);
                let ratio = |w| RationalJetCoeff::new(w, span);
                let value = ratio(a * observations[0].val() + b * observations[1].val());
                T::lift_jet2_rational(
                    &observations,
                    value.to_f64(),
                    &RationalJet2Term {
                        grad: [ratio(a), ratio(b)],
                        ..RationalJet2Term::zero()
                    },
                )
            };
            let rate = gearing.mul_add(fixing, spread);
            let amount = scaled_cash(rate, self.accrual, notional);
            if !fixing.all_lanes_finite() || !rate.all_lanes_finite() || !amount.all_lanes_finite()
            {
                return Err(StubIborError::InvalidValue);
            }
            Ok(IborCouponValue {
                fixing,
                adjusted_fixing: fixing,
                rate,
                amount,
            })
        })
    }
}
