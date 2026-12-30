//! Static European-premium bounds for continuous quadratic variation. Rates
//! and carry are deterministic and the positive forward-normalized index is
//! a true martingale with integrable log. Sampled squared returns are not a log contract.
mod exact;
mod market;
mod solve;
use super::{
    DatedEquityIndex, DatedVarianceSwap, EquityDiscountCurve, SwapValuationDates, VarianceHistory,
    VarianceObservations, variance_discount_parts,
};
use exact::{LogBounds, binary, display, pow2, q, rounded, two};
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use ql_time::Date;
use std::collections::BTreeMap;

pub use market::{DatedVariancePremiumStrip, StripLaw, StripMartingaleMove};

#[derive(Clone, Debug, PartialEq)]
pub struct VarianceStripBasis {
    pub index: DatedEquityIndex,
    pub as_of: Date,
    pub fixing: Date,
    pub payment: Date,
    /// Currency premium is expressed in units of this date.
    pub premium_npv_date: Date,
    pub forward: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EuropeanVariancePremium {
    pub strike: f64,
    pub is_call: bool,
    pub notional: f64,
    pub pv: f64,
}
/// Hard support in original index units. Zero denotes a strictly positive
/// price without a known positive floor; no upper bound is assumed by default.
#[derive(Clone, Copy, Debug, Default)]
pub struct VarianceStripSupport {
    pub floor: f64,
    pub ceiling: Option<f64>,
}
#[derive(Clone, Copy, Debug)]
pub struct VarianceStripAccuracy {
    /// Absolute gap in unnormalized squared-log units (in reporting currency
    /// for the issued swap method).
    pub absolute_tolerance: f64,
    pub max_nodes: usize,
    pub max_refinements: usize,
}
impl Default for VarianceStripAccuracy {
    fn default() -> Self {
        Self {
            absolute_tolerance: 1e-8,
            max_nodes: 384,
            max_refinements: 80,
        }
    }
}
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum VarianceStripError {
    #[error("invalid option strip, support, or dated variance contract")]
    Input,
    #[error("premiums do not admit a strictly positive terminal law with the supplied forward")]
    InconsistentPremiums,
    #[error("the two marginal books do not admit the required normalized martingale")]
    CalendarArbitrage,
    #[error("the inputs do not describe the same accrued or forward variance window")]
    Window,
    #[error("no certified price to the requested tolerance and work limit")]
    Resolution,
    #[error("strip geometry, cash or numerical solver did not produce a usable result")]
    Numerical,
}
use VarianceStripError as Error;
type Res<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripAttainment {
    Attained,
    OnlyLimit,
    Unbounded,
    NotEstablished,
}
#[derive(Clone, Debug)]
pub struct StripWitness {
    pub start: Option<StripLaw>,
    pub end: StripLaw,
}
#[derive(Clone, Debug)]
pub struct LogVarianceExtreme {
    /// Guaranteed outside the attainable prices (down for the infimum, up
    /// for the supremum), or equal to an attainable endpoint.
    pub outer: f64,
    /// Value of a feasible pair, rounded towards the interior bound.
    pub inner: f64,
    /// Attainment of the true limiting endpoint; a finite binary bracket
    /// need not itself sit exactly on that endpoint.
    pub attainment: StripAttainment,
    pub witness: StripWitness,
    pub hedge: Option<StripHedge>,
    bound: Option<Q>,
    witness_bound: Q,
}
#[derive(Clone, Debug)]
pub struct LogVarianceRange {
    pub minimum: LogVarianceExtreme,
    pub maximum: LogVarianceExtreme,
}
// The static quantities use intrinsic parity at the original hard endpoints.
// A replacement support can otherwise erase an interior option position.
#[derive(Clone, Debug)]
struct HedgeBasis {
    terms: VarianceStripBasis,
    floor: Q,
    cap: Option<Q>,
}
impl HedgeBasis {
    fn new(m: &DatedVariancePremiumStrip) -> Self {
        Self {
            terms: m.basis.clone(),
            floor: m.floor.clone(),
            cap: m.cap.clone(),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Portfolio {
    basis: Option<HedgeBasis>,
    cash: Q,
    stock: Q,
    puts: BTreeMap<Q, Q>,
}
impl Portfolio {
    fn check_book(&self, market: &DatedVariancePremiumStrip) -> Res<()> {
        if self.basis.as_ref().is_some_and(|b| {
            b.terms != market.basis || b.floor != market.floor || b.cap != market.cap
        }) {
            return Err(Error::Window);
        }
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.cash.is_zero() && self.stock.is_zero() && self.puts.values().all(Q::is_zero)
    }
    fn at(&self, x: &Q) -> Q {
        self.puts
            .range(x.clone()..)
            .fold(&self.cash + &self.stock * x, |sum, (k, v)| {
                sum + v * (k - x)
            })
    }
    fn slope(&self, x: &Q) -> Q {
        self.puts
            .range((
                std::ops::Bound::Excluded(x.clone()),
                std::ops::Bound::Unbounded,
            ))
            .fold(self.stock.clone(), |s, (_, w)| s - w)
    }
    fn cost(&self, m: &DatedVariancePremiumStrip) -> Q {
        self.puts
            .iter()
            .fold(&self.cash + &self.stock, |s, (k, v)| {
                s + v * m.put_at_knot(k)
            })
    }
    fn put(&mut self, k: &Q, v: Q) {
        if !v.is_zero() {
            *self.puts.entry(k.clone()).or_default() += v;
        }
    }
    fn short_call(&mut self, k: &Q, weight: &Q) {
        self.cash += weight * k;
        self.stock -= weight;
        self.put(k, -weight);
    }
}
/// A certified semi-static hedge in normalized expectation units. Calendar
/// puts form a convex potential whose stock slope can be traded at reset.
#[derive(Clone, Debug)]
pub struct StripHedge {
    start: Portfolio,
    end: Portfolio,
    calendar: BTreeMap<Q, Q>,
    sign: i32,
    clipped: Option<(Q, Q)>,
    barrier: BTreeMap<Q, Q>,
    jensen: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct StripHoldings {
    /// Cash paid at the option payment date; stock units multiply S_T/F.
    pub cash: f64,
    pub normalized_stock: f64,
    /// Positions in each actual original option, in input order.
    pub option_positions: Vec<f64>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripResetStrategy {
    pub initial_stock: f64,
    /// (Normalized first-exit level, replacement stock until terminal observation).
    pub lower_exit: Option<(f64, f64)>,
    pub upper_exit: Option<(f64, f64)>,
}

impl StripHedge {
    /// Original-option holdings for the selected date, normalized to one unit of
    /// log payoff. Convert their payment dates before comparing currency PVs.
    pub fn holdings(&self, m: &DatedVariancePremiumStrip, at_start: bool) -> Res<StripHoldings> {
        let leg = if at_start { &self.start } else { &self.end };
        leg.check_book(m)?;
        m.holdings(leg, self.sign)
    }
    pub fn calendar_puts(&self) -> Res<Vec<(f64, f64)>> {
        self.calendar
            .iter()
            .map(|(k, y)| Ok((display(k)?, display(y)?)))
            .collect()
    }
    pub fn log_tail_breaks(&self) -> Res<Option<(f64, f64)>> {
        self.clipped
            .as_ref()
            .map(|(a, b)| Ok((display(a)?, display(b)?)))
            .transpose()
    }
}

impl StripHedge {
    /// Trade in the observable *normalized* stock S(t)/F(t); a constant
    /// normalized barrier is not a constant raw stock price. If a barrier
    /// is returned, change the holding once at the first hit before expiry.
    pub fn reset_strategy(&self, normalized_fixing: f64) -> Res<StripResetStrategy> {
        self.strategy(stock_ratio(normalized_fixing, 1.)?, &Q::one())
    }
    /// Preserve an original strike exactly when a binary64 displayed ratio
    /// would round away from a barrier.
    pub fn reset_strategy_at_price(
        &self,
        strip: &DatedVariancePremiumStrip,
        fixing: f64,
    ) -> Res<StripResetStrategy> {
        if self.start.basis.is_some() {
            self.start.check_book(strip)?;
        } else {
            self.end.check_book(strip)?;
        }
        self.strategy(stock_ratio(fixing, strip.basis.forward)?, &Q::one())
    }
    pub fn reset_stock_holding(&self, normalized_fixing: f64) -> Res<f64> {
        Ok(self.reset_strategy(normalized_fixing)?.initial_stock)
    }
    fn strategy(&self, x: Q, exposure: &Q) -> Res<StripResetStrategy> {
        let scale = exposure * Q::from_integer(self.sign.into());
        let hold = |s: Q| -> Res<_> {
            Ok(StripResetStrategy {
                initial_stock: display(&(s * &scale))?,
                lower_exit: None,
                upper_exit: None,
            })
        };
        let raw = -two() / &x;
        if self.jensen {
            return hold(raw);
        }
        let mut extra = Q::zero();
        if self.sign > 0
            && let Some((l, u)) = &self.clipped
        {
            let at = x.clone().clamp(l.clone(), u.clone());
            if at != x {
                extra = two() / at + &raw;
            }
        }
        if !self.barrier.is_empty() {
            if let Some(h) = self.barrier.get(&x) {
                return hold(h + extra);
            }
            let mut rule = hold(self.start.slope(&x) + raw)?;
            let exit = |(k, h): (&Q, &Q)| -> Res<_> {
                Ok((display(k)?, display(&((h + &extra) * &scale))?))
            };
            rule.lower_exit = self
                .barrier
                .range(..x.clone())
                .next_back()
                .map(exit)
                .transpose()?;
            rule.upper_exit = self.barrier.range(x..).next().map(exit).transpose()?;
            return Ok(rule);
        }
        hold(
            extra
                - self
                    .calendar
                    .range((std::ops::Bound::Excluded(x), std::ops::Bound::Unbounded))
                    .map(|(_, v)| v.clone())
                    .sum::<Q>(),
        )
    }
    /// Cost of the static holdings using the original input cash premiums,
    /// converted back to expectation units; a rounded fitted book can differ.
    /// A nonempty reset portfolio requires its matching first-date book.
    pub fn original_cost(
        &self,
        start: Option<&DatedVariancePremiumStrip>,
        end: &DatedVariancePremiumStrip,
    ) -> Res<f64> {
        let val = |p: &Portfolio, m: &DatedVariancePremiumStrip| -> Res<Q> {
            p.check_book(m)?;
            let mut v = p.cost(m);
            for (k, y) in &p.puts {
                if !y.is_zero() && k > &m.floor && m.cap.as_ref().is_none_or(|u| k < u) {
                    let item = m.quotes.iter().find(|r| &r.k == k).ok_or(Error::Window)?;
                    v += y * (&item.put - m.put_at_knot(k));
                }
            }
            Ok(v)
        };
        let first = match start {
            Some(m) => val(&self.start, m)?,
            None if self.start.is_empty() => Q::zero(),
            None => return Err(Error::Window),
        };
        let v = val(&self.end, end)? + first;
        display(&(v * Q::from_integer(self.sign.into())))
    }
}
fn stock_ratio(price: f64, forward: f64) -> Res<Q> {
    if price > 0. && price.is_finite() && forward > 0. && forward.is_finite() {
        Ok(q(price) / q(forward))
    } else {
        Err(Error::Input)
    }
}
impl DatedVariancePremiumStrip {
    /// Bound E[−2 log(X)] for one fixing or the joint calendar increment for a
    /// two-fixing normalized martingale. This is not a realized-vol option.
    pub fn log_variation_bounds(
        &self,
        start: Option<&Self>,
        accuracy: VarianceStripAccuracy,
    ) -> Res<LogVarianceRange> {
        if !accuracy.absolute_tolerance.is_finite() || accuracy.absolute_tolerance <= 0. {
            return Err(Error::Input);
        }
        let bounds = solve::bounds(
            start,
            self,
            q(accuracy.absolute_tolerance) * q(0.9),
            accuracy,
        )?;
        if bounds.minimum.inner - bounds.minimum.outer > accuracy.absolute_tolerance
            || bounds.maximum.outer.is_finite()
                && bounds.maximum.outer - bounds.maximum.inner > accuracy.absolute_tolerance
        {
            return Err(Error::Resolution);
        }
        Ok(bounds)
    }
}
mod trade;
pub use trade::*;
