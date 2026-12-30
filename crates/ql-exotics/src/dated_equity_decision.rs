//! European equity rights chosen at one date. Conditional forwards and future
//! variance are measured over each actual interval; payment need not be at expiry.
use crate::{DecisionVanilla, EquityDecisionError, EquityDecisionLaw};
use ql_ad::{Real, TapeScope};
use ql_instruments::{DatedEquityMarket, DatedEquityMarketError, OptionType};
use ql_time::Date;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionCash<T: Real = f64> {
    pub amount: T,
    pub payment: Date,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedDecisionVanilla<T: Real = f64> {
    pub side: OptionType,
    pub strike: T,
    pub expiry: Date,
    pub payment: Date,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DatedDecisionRights<T: Real = f64> {
    /// A call receives the daughter and pays the premium; a put does the reverse.
    Compound {
        mother: OptionType,
        daughter: DatedDecisionVanilla<T>,
        premium: DecisionCash<T>,
    },
    Chooser {
        call: DatedDecisionVanilla<T>,
        put: DatedDecisionVanilla<T>,
    },
    HolderExtendible {
        initial: DatedDecisionVanilla<T>,
        extended: DatedDecisionVanilla<T>,
        fee: DecisionCash<T>,
    },
    /// The holder receives the extended option when the initial one is OTM or ATM.
    WriterExtendible {
        initial: DatedDecisionVanilla<T>,
        extended: DatedDecisionVanilla<T>,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EquityElection {
    First,
    Second,
    Lapsed,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedDecisionValue<T> {
    /// In currency, including notional. Probabilities do not include discount factors.
    pub npv: T,
    pub indifference_at_atom: bool,
    pub first_probability: T,
    pub second_probability: T,
    pub lapse_probability: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedEquityDecision<T: Real = f64> {
    date: Date,
    notional: T,
    rights: DatedDecisionRights<T>,
}
#[derive(Debug, Error)]
pub enum DatedEquityDecisionError {
    #[error("invalid equity decision dates, cash terms, market or recorded action")]
    InvalidTerms,
    #[error("a previous option election or terminal fixing is required")]
    MissingObservation,
    #[error(transparent)]
    Market(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Law(#[from] EquityDecisionError),
}
type E = DatedEquityDecisionError;
fn finite<T: Real>(x: T) -> Result<T, E> {
    x.all_lanes_finite().then_some(x).ok_or(E::InvalidTerms)
}
fn forward<T: Real>(spot: T, market: &DatedEquityMarket<T>, from: Date, to: Date) -> Result<T, E> {
    let carry = market.carry.relative_discount(from, to)?;
    let df = market.risk_free.relative_discount(from, to)?;
    if carry.same_value_and_risk(&T::one()) && df.same_value_and_risk(&T::one()) {
        return Ok(spot);
    }
    finite(spot * carry / df)
}
fn deviation<T: Real>(v: T) -> Result<T, E> {
    if v.val() == 0. {
        if v.has_nonzero_derivative_lanes() {
            Err(E::InvalidTerms)
        } else {
            Ok(T::zero())
        }
    } else {
        finite(v.sqrt())
    }
}
impl<T: Real> DatedEquityDecision<T> {
    pub fn new(date: Date, notional: T, rights: DatedDecisionRights<T>) -> Result<Self, E> {
        use DatedDecisionRights::*;
        let valid = |v: DatedDecisionVanilla<T>| {
            v.expiry >= date
                && v.payment >= v.expiry
                && v.strike.val() > 0.
                && v.strike.all_lanes_finite()
        };
        let amount = |v: DecisionCash<T>| {
            v.payment >= date && v.amount.all_lanes_finite() && v.amount.val() >= 0.
        };
        let legs = |a: DatedDecisionVanilla<T>, b: DatedDecisionVanilla<T>| {
            valid(a) && valid(b) && a.expiry == date && a.side == b.side
        };
        let ok = match rights {
            Compound {
                daughter, premium, ..
            } => valid(daughter) && amount(premium),
            Chooser { call, put } => {
                valid(call) && valid(put) && call.side.is_call() && !put.side.is_call()
            }
            HolderExtendible {
                initial,
                extended,
                fee,
            } => legs(initial, extended) && amount(fee),
            WriterExtendible { initial, extended } => legs(initial, extended),
        };
        if !ok || notional.val() <= 0. || !notional.all_lanes_finite() {
            return Err(E::InvalidTerms);
        }
        Ok(Self {
            date,
            notional,
            rights,
        })
    }
    pub fn decision_date(&self) -> Date {
        self.date
    }
    /// Mark before the election, including the fee on exercise (also if due today).
    /// Continuous dividend yield only; discrete cash dividends require an equity model of their own.
    pub fn price(
        &self,
        valuation: Date,
        spot: T,
        m: &DatedEquityMarket<T>,
    ) -> Result<DatedDecisionValue<T>, E> {
        TapeScope::rollback_on_err(|| self.price_before_election(valuation, spot, m))
    }

    fn price_before_election(
        &self,
        valuation: Date,
        spot: T,
        m: &DatedEquityMarket<T>,
    ) -> Result<DatedDecisionValue<T>, E> {
        use DatedDecisionRights::*;
        if valuation > self.date {
            return Err(E::MissingObservation);
        }
        if !spot.all_lanes_finite() || spot.val() <= 0. {
            return Err(E::InvalidTerms);
        }
        let d = self.date;
        let disc = |a, b| m.risk_free.relative_discount(a, b);
        let r1 = disc(valuation, d)?;
        let first = deviation(m.variance.variance_increment(valuation, d)?)?;
        // Same-expiry choices share a forward and its recorded risk.
        let mut previous = None;
        let mut vanilla = |v: DatedDecisionVanilla<T>| {
            let forward = match previous {
                Some((expiry, f)) if v.expiry == expiry => f,
                _ => {
                    let f = forward(spot, m, valuation, v.expiry)?;
                    previous = Some((v.expiry, f));
                    f
                }
            };
            Ok::<_, E>(DecisionVanilla {
                is_call: v.side.is_call(),
                forward,
                strike: v.strike,
                discount: disc(d, v.payment)?,
                stddev: deviation(m.variance.variance_increment(d, v.expiry)?)?,
            })
        };
        let fee = |v: DecisionCash<T>| finite(v.amount * disc(d, v.payment)?);
        let law = match self.rights {
            Compound {
                mother,
                daughter,
                premium,
            } => EquityDecisionLaw::Compound {
                is_call: mother.is_call(),
                underlying: vanilla(daughter)?,
                exercise_price: fee(premium)?,
            },
            Chooser { call, put } => EquityDecisionLaw::Chooser {
                call: vanilla(call)?,
                put: vanilla(put)?,
            },
            HolderExtendible {
                initial,
                extended,
                fee: f,
            } => EquityDecisionLaw::HolderExtendible {
                initial: vanilla(initial)?,
                extended: vanilla(extended)?,
                fee: fee(f)?,
            },
            WriterExtendible { initial, extended } => EquityDecisionLaw::WriterExtendible {
                initial: vanilla(initial)?,
                extended: vanilla(extended)?,
            },
        };
        let v = law.expectation(first)?;
        Ok(DatedDecisionValue {
            npv: finite(self.notional * r1 * v.value)?,
            indifference_at_atom: v.indifference_at_atom,
            first_probability: v.first_probability,
            second_probability: v.second_probability,
            lapse_probability: v.lapse_probability,
        })
    }
    /// Price the delivered vanilla and specified cash after a recorded election.
    /// A past expiry still awaiting payment needs its actual fixing, not today's spot.
    pub fn price_elected(
        &self,
        valuation: Date,
        spot: T,
        m: &DatedEquityMarket<T>,
        election: EquityElection,
        fixing: Option<T>,
        include_today: bool,
    ) -> Result<T, E> {
        TapeScope::rollback_on_err(|| {
            self.price_after_election(valuation, spot, m, election, fixing, include_today)
        })
    }

    fn price_after_election(
        &self,
        valuation: Date,
        spot: T,
        m: &DatedEquityMarket<T>,
        election: EquityElection,
        fixing: Option<T>,
        include_today: bool,
    ) -> Result<T, E> {
        use DatedDecisionRights::*;
        use EquityElection::*;
        if valuation < self.date {
            return Err(E::InvalidTerms);
        }
        let owed = |date| date > valuation || include_today && date == valuation;
        let fee = |v: DecisionCash<T>| -> Result<T, E> {
            if !owed(v.payment) {
                return Ok(T::zero());
            }
            finite(v.amount * m.risk_free.relative_discount(valuation, v.payment)?)
        };
        let option = |v: DatedDecisionVanilla<T>| -> Result<T, E> {
            if !owed(v.payment) {
                return Ok(T::zero());
            }
            let df = m.risk_free.relative_discount(valuation, v.payment)?;
            if v.expiry <= valuation {
                let s = fixing
                    .or((v.expiry == valuation).then_some(spot))
                    .ok_or(E::MissingObservation)?;
                if !s.all_lanes_finite() || s.val() <= 0. {
                    return Err(E::InvalidTerms);
                }
                let gap = if v.side.is_call() {
                    s - v.strike
                } else {
                    v.strike - s
                };
                if gap.val() == 0. && !s.same_value_and_risk(&v.strike) {
                    return Err(E::InvalidTerms);
                }
                return finite(df * gap.max_val(T::zero()));
            }
            if !spot.all_lanes_finite() || spot.val() <= 0. {
                return Err(E::InvalidTerms);
            }
            let f = forward(spot, m, valuation, v.expiry)?;
            let sd = deviation(m.variance.variance_increment(valuation, v.expiry)?)?;
            if sd.val() == 0. && f.val() == v.strike.val() && !f.same_value_and_risk(&v.strike) {
                return Err(E::InvalidTerms);
            }
            finite(df * ql_vol::black76_undiscounted(f, v.strike, sd, T::one(), v.side.is_call()))
        };
        let value = match (self.rights, election) {
            (
                Compound {
                    mother,
                    daughter,
                    premium,
                },
                First,
            ) => (option(daughter)? - fee(premium)?) * if mother.is_call() { 1. } else { -1. },
            (Chooser { call, .. }, First) => option(call)?,
            (Chooser { put, .. }, Second) => option(put)?,
            (HolderExtendible { initial, .. } | WriterExtendible { initial, .. }, First) => {
                option(initial)?
            }
            (
                HolderExtendible {
                    extended, fee: f, ..
                },
                Second,
            ) => option(extended)? - fee(f)?,
            (WriterExtendible { extended, .. }, Second) => option(extended)?,
            (Compound { .. } | HolderExtendible { .. }, Lapsed) => T::zero(),
            _ => return Err(E::InvalidTerms),
        };
        finite(value * self.notional)
    }
}
