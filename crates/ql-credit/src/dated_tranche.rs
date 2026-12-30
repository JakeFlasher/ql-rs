//! Dated tranche amounts use fractions of the original pool, not fractions of
//! the surviving collateral or of the outstanding tranche.
use crate::BespokeCopulaError;
use ql_ad::{Real, TapeScope};
use ql_curves::DatedCashflowError;
use ql_time::Date;
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Error)]
pub enum TrancheError {
    #[error("inconsistent tranche dimensions")]
    Shape,
    #[error("invalid tranche or loss-model inputs")]
    Domain,
    #[error("invalid tranche dates or loss settlement order")]
    Date,
    #[error("inconsistent expected or realized portfolio losses")]
    InconsistentLoss,
    #[error("tranche sensitivity is undefined at this boundary")]
    UndefinedRisk,
    #[error("the quote does not identify a unique tranche parameter")]
    Unidentified,
    #[error("unrepresentable tranche amount")]
    Numerical,
    #[error(transparent)]
    Cash(#[from] DatedCashflowError),
    #[error(transparent)]
    Law(#[from] BespokeCopulaError),
}

/// Conditional law of *new* portfolio losses after reference_date. Both
/// strikes and expected cash are normalized by original pool face.
pub trait TrancheLossLaw<T: Real> {
    fn reference_date(&self) -> Date;
    fn expected_layer_loss(
        &self,
        date: Date,
        attachment: T,
        detachment: T,
    ) -> Result<T, TrancheError>;

    /// Loss and outstanding balance, both in original pool units. A law
    /// with a directly observable survival tail can supply it here even
    /// when the reported loss has rounded to the full layer width.
    fn expected_layer_loss_and_balance(
        &self,
        date: Date,
        attachment: T,
        detachment: T,
    ) -> Result<(T, T), TrancheError> {
        TapeScope::rollback_on_err(|| {
            let loss = self.expected_layer_loss(date, attachment, detachment)?;
            Ok((loss, finite((detachment - attachment) - loss)?))
        })
    }
}

/// Realized write-down in original pool units, with the fixing of the final
/// loss and the actual protection cash date distinct. `order` sorts ties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrancheLossEvent<T: Real = f64> {
    pub event: Date,
    pub order: u32,
    pub settlement: Date,
    pub loss: T,
}
#[derive(Clone, Debug)]
pub struct TrancheHistory<T: Real = f64> {
    as_of: Date,
    pool_notional: T,
    events: Vec<TrancheLossEvent<T>>,
    // Prefix before event i. Retaining the low part matters when querying a
    // residual strike near cumulative losses, not just for reporting the sum.
    prefixes: Vec<LossSum<T>>,
    // Pool-derived events can retain a recovery smaller than an ulp of LGD.
    adjustments: BTreeMap<(Date, u32), f64>,
}
fn checked_strikes<T: Real>(a: T, d: T) -> Result<(), TrancheError> {
    if a.all_lanes_finite()
        && d.all_lanes_finite()
        && a.val() >= 0.
        && d.val() >= a.val()
        && d.val() <= 1.
    {
        Ok(())
    } else {
        Err(TrancheError::Domain)
    }
}
fn finite<T: Real>(x: T) -> Result<T, TrancheError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(TrancheError::Numerical)
}
fn plus<T: Real>(x: T) -> Result<T, TrancheError> {
    if x.val() == 0. && x.has_nonzero_derivative_lanes() {
        return Err(TrancheError::UndefinedRisk);
    }
    if x.val() > 0. {
        finite(x)
    } else {
        Ok(T::zero())
    }
}
// Compensate positive losses before comparing them to a nearby attachment.
#[derive(Debug, Clone, Copy)]
struct LossSum<T> {
    hi: T,
    lo: T,
}
impl<T: Real> LossSum<T> {
    fn zero() -> Self {
        Self {
            hi: T::zero(),
            lo: T::zero(),
        }
    }
    fn add_mark(self, mark: Self) -> Self {
        let s = self.add(mark.hi);
        if mark.lo.val() == 0. && !mark.lo.has_nonzero_derivative_lanes() {
            s
        } else {
            s.add(mark.lo)
        }
    }
    fn add(self, v: T) -> Self {
        let h = self.hi + v;
        let correction = if self.hi.val().abs() >= v.val().abs() {
            (self.hi - h) + v
        } else {
            (v - h) + self.hi
        };
        Self {
            hi: h,
            lo: self.lo + correction,
        }
    }
    fn value(self) -> T {
        self.hi + self.lo
    }
    fn residual(self, a: T, d: T) -> Result<(T, T), TrancheError> {
        checked_strikes(a, d)?;
        Ok((
            plus((a - self.hi) - self.lo)?,
            plus((d - self.hi) - self.lo)?,
        ))
    }
    fn layer(self, a: T, d: T) -> Result<T, TrancheError> {
        self.layer_and_balance(a, d).map(|p| p.0)
    }
    fn layer_and_balance(self, a: T, d: T) -> Result<(T, T), TrancheError> {
        let width = d - a;
        if a.val() == d.val() {
            return Ok((plus(width)?, T::zero()));
        }
        let excess = (self.hi - a) + self.lo;
        let room = (d - self.hi) - self.lo;
        if excess.val() <= 0. {
            Ok((plus(excess)?, width))
        } else if room.val() <= 0. {
            Ok((finite(width)?, plus(room)?))
        } else {
            Ok((finite(excess)?, finite(room)?))
        }
    }
}

impl<T: Real> TrancheHistory<T> {
    pub fn new(
        as_of: Date,
        pool_notional: T,
        events: Vec<TrancheLossEvent<T>>,
    ) -> Result<Self, TrancheError> {
        Self::with_adjustments(as_of, pool_notional, events, BTreeMap::new())
    }
    fn with_adjustments(
        as_of: Date,
        pool_notional: T,
        mut events: Vec<TrancheLossEvent<T>>,
        adjustments: BTreeMap<(Date, u32), f64>,
    ) -> Result<Self, TrancheError> {
        TapeScope::rollback_on_err(|| {
            if !pool_notional.all_lanes_finite() || pool_notional.val() <= 0. {
                return Err(TrancheError::Domain);
            }
            events.sort_by_key(|e| (e.event, e.order));
            if events
                .windows(2)
                .any(|p| (p[0].event, p[0].order) == (p[1].event, p[1].order))
            {
                return Err(TrancheError::Date);
            }
            let mut prefixes = Vec::with_capacity(events.len() + 1);
            let mut sum = LossSum::zero();
            prefixes.push(sum);
            for e in &events {
                if e.event > as_of || e.settlement < e.event {
                    return Err(TrancheError::Date);
                }
                if !e.loss.all_lanes_finite() || !(0. ..=1.).contains(&e.loss.val()) {
                    return Err(TrancheError::Domain);
                }
                sum = sum.add(e.loss);
                if let Some(&v) = adjustments.get(&(e.event, e.order)) {
                    sum = sum.add(T::from_f64(v));
                }
                let s = sum.value();
                if !s.all_lanes_finite() || s.val() > 1. {
                    return Err(TrancheError::InconsistentLoss);
                }
                prefixes.push(sum);
            }
            Ok(Self {
                as_of,
                pool_notional,
                events,
                prefixes,
                adjustments,
            })
        })
    }
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn pool_notional(&self) -> T {
        self.pool_notional
    }
    pub fn events(&self) -> &[TrancheLossEvent<T>] {
        &self.events
    }
    fn through(&self, date: Date) -> Result<usize, TrancheError> {
        if date > self.as_of {
            return Err(TrancheError::Date);
        }
        Ok(self.events.partition_point(|e| e.event <= date))
    }
    pub fn realized_loss(&self, date: Date) -> Result<T, TrancheError> {
        Ok(self.prefixes[self.through(date)?].value())
    }
    fn residual_at(&self, i: usize, a: T, d: T) -> Result<(T, T), TrancheError> {
        self.prefixes[i].residual(a, d)
    }
    /// Residual strikes to apply to subsequent losses, still in original units.
    pub fn residual_strikes(&self, date: Date, a: T, d: T) -> Result<(T, T), TrancheError> {
        TapeScope::rollback_on_err(|| self.residual_at(self.through(date)?, a, d))
    }
    /// Amount of one realized event allocated to the tranche. The increment
    /// is capped against *pre-event* strikes, never obtained by differencing
    /// two already-rounded cumulative tranche losses.
    pub fn event_allocation(&self, i: usize, a: T, d: T) -> Result<T, TrancheError> {
        TapeScope::rollback_on_err(|| {
            let e = self.events.get(i).ok_or(TrancheError::Shape)?;
            let (lo, hi) = self.residual_at(i, a, d)?;
            LossSum {
                hi: e.loss,
                lo: T::from_f64(*self.adjustments.get(&(e.event, e.order)).unwrap_or(&0.)),
            }
            .layer(lo, hi)
        })
    }
}

mod base_correlation;
pub use base_correlation::*;

mod pool;
pub use pool::*;

mod etl;
pub use etl::*;

mod trade;
pub use trade::*;

mod market_quotes;
pub use market_quotes::*;

mod default_loss_lattice;
pub use default_loss_lattice::*;

mod spot_pool;
pub use spot_pool::*;
