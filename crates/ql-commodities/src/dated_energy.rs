//! Dated fixed-volume energy settlements. Delivery weights allocate the total
//! physical quantity independently on each leg; prices are per physical unit.
mod future;
mod market;
mod options;
mod secondary_cost;
mod standard_unit;
pub use future::*;
pub use market::*;
pub use options::*;
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_time::{BitsetCalendar, Date, DayCounter};
pub use secondary_cost::*;
pub use standard_unit::*;
use thiserror::Error;

#[derive(Clone, Debug, Error, PartialEq)]
pub enum EnergyError {
    #[error("invalid energy dates, weights or contractual terms")]
    InvalidTerms,
    #[error("incompatible physical units (density/heat content not specified)")]
    IncompatibleUnits,
    #[error("price is nonfinite or outside its index domain")]
    InvalidPrice,
    #[error("energy fixings or projection belongs to another index")]
    WrongIndex,
    #[error("missing {0} fixing on {1}")]
    MissingFixing(String, Date),
    #[error("no energy price or discount market for an entitled flow")]
    MissingMarket,
    #[error("commodity fixing date {0} outside forward curve range")]
    CurveRange(Date),
    #[error("invalid currency or FX quote")]
    InvalidFx,
    #[error("unrepresentable energy cash or present value")]
    InvalidValue,
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergySide {
    Pay,
    Receive,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergyFxTiming {
    Valuation,
    Fixing,
    Payment,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergyFxUse {
    Valuation,
    Fixing,
    Payment,
    Reporting,
}
impl EnergyFxTiming {
    fn resolve(self, as_of: Date, fixing: Date, payment: Date) -> (Date, EnergyFxUse) {
        match self {
            Self::Valuation => (as_of, EnergyFxUse::Valuation),
            Self::Fixing => (fixing, EnergyFxUse::Fixing),
            Self::Payment => (payment, EnergyFxUse::Payment),
        }
    }
}

/// Number of target currency units per source unit, for the specified observation/value date.
#[derive(Clone, Copy, Debug)]
pub struct EnergyFxQuery<'a> {
    pub source: &'a str,
    pub target: &'a str,
    pub date: Date,
    pub purpose: EnergyFxUse,
}
#[derive(Debug, Clone)]
pub struct EnergyUnitPrice<T: Real = f64> {
    pub amount: T,
    pub currency: String,
    pub unit: EnergyUnit,
}
#[derive(Debug, Clone)]
pub enum EnergyPrice<T: Real = f64> {
    Fixed(EnergyUnitPrice<T>),
    Indexed {
        index: EnergyIndex,
        basis: Option<EnergyUnitPrice<T>>,
    },
}
#[derive(Debug, Clone)]
pub struct EnergyLeg<T: Real = f64> {
    pub price: EnergyPrice<T>,
    pub payment_currency: String,
    pub price_fx: EnergyFxTiming,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyObservation {
    pub delivery_date: Date,
    pub fixing_date: Date,
    pub weight: f64,
}
#[derive(Clone, Debug)]
pub struct EnergyLegPeriod {
    pub payment_date: Date,
    pub observations: Vec<EnergyObservation>,
}
impl EnergyLegPeriod {
    /// Equal weights for each business fixing date within the inclusive delivery period.
    pub fn business_days(
        start: Date,
        end: Date,
        payment_date: Date,
        cal: &BitsetCalendar,
    ) -> Result<Self, EnergyError> {
        if start > end
            || start < BitsetCalendar::START
            || end > BitsetCalendar::END
            || payment_date < end
        {
            return Err(EnergyError::InvalidTerms);
        }
        let observations: Vec<_> = (start.days()..=end.days())
            .map(Date::from_days)
            .filter(|d| cal.is_business_day(*d))
            .map(|d| EnergyObservation {
                delivery_date: d,
                fixing_date: d,
                weight: 1.,
            })
            .collect();
        if observations.is_empty() {
            return Err(EnergyError::InvalidTerms);
        }
        Ok(Self {
            payment_date,
            observations,
        })
    }
}

fn normalize_observations(
    start: Date,
    end: Date,
    payment_date: Date,
    xs: &mut [EnergyObservation],
) -> Result<(), EnergyError> {
    if payment_date < end
        || xs.is_empty()
        || xs
            .windows(2)
            .any(|w| w[0].delivery_date >= w[1].delivery_date)
        || xs.iter().any(|x| {
            x.delivery_date < start
                || x.delivery_date > end
                || x.fixing_date > payment_date
                || !x.weight.is_finite()
                || x.weight < 0.
        })
    {
        return Err(EnergyError::InvalidTerms);
    }
    let bound = xs.iter().map(|x| x.weight).fold(0., f64::max);
    if bound == 0. {
        return Err(EnergyError::InvalidTerms);
    }
    let norm = xs.iter().map(|x| x.weight / bound).sum::<f64>();
    for x in xs {
        let w = (x.weight / bound) / norm;
        if w == 0. && x.weight > 0. {
            return Err(EnergyError::InvalidValue);
        }
        x.weight = w;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct EnergyDeliveryPeriod {
    pub start: Date,
    pub end: Date,
    pub quantity: f64,
    pub unit: EnergyUnit,
    pub pay: EnergyLegPeriod,
    pub receive: EnergyLegPeriod,
}
pub struct EnergyLegMarket<'a, T: Real = f64> {
    pub index: Option<EnergyIndexMarket<'a, T>>,
    pub discount_currency: &'a str,
    pub discount: &'a dyn YieldTermStructure<T>,
    pub discount_clock: &'a DayCounter,
}
pub struct EnergyMarket<'a, T: Real = f64> {
    pub as_of: Date,
    pub report_currency: &'a str,
    pub pay: Option<EnergyLegMarket<'a, T>>,
    pub receive: Option<EnergyLegMarket<'a, T>>,
}
#[derive(Clone, Debug)]
pub struct EnergyObservationValue<T: Real = f64> {
    pub delivery_date: Date,
    pub fixing_date: Date,
    pub source: EnergyPriceSource,
    /// Raw named index price before any basis, physical unit or FX conversion.
    pub index_level: Option<T>,
    /// In the period's physical quantity unit.
    pub quantity: f64,
    /// In the leg payment currency per unit of the period quantity, including fixed basis.
    pub price: T,
    pub signed_cash: T,
}
#[derive(Clone, Debug)]
pub struct EnergyPayment<T: Real = f64> {
    pub period: usize,
    pub side: EnergySide,
    pub payment_date: Date,
    pub currency: String,
    pub unit: EnergyUnit,
    pub observations: Vec<EnergyObservationValue<T>>,
    pub signed_cash: T,
    pub local_pv: T,
    pub reporting_pv: T,
}
#[derive(Clone, Debug)]
pub struct EnergySwapValue<T: Real = f64> {
    pub npv: T,
    pub pay_leg_pv: T,
    pub receive_leg_pv: T,
    /// Entitled payments, in input-period order, pay then receive. Coincident dates are not overwritten.
    pub payments: Vec<EnergyPayment<T>>,
}
#[derive(Clone, Debug)]
pub struct DatedEnergySwap<T: Real = f64> {
    pay: EnergyLeg<T>,
    receive: EnergyLeg<T>,
    periods: Vec<EnergyDeliveryPeriod>,
}
impl<T: Real> DatedEnergySwap<T> {
    pub fn new(
        pay: EnergyLeg<T>,
        receive: EnergyLeg<T>,
        mut periods: Vec<EnergyDeliveryPeriod>,
    ) -> Result<Self, EnergyError> {
        if periods.is_empty() {
            return Err(EnergyError::InvalidTerms);
        }
        for p in &mut periods {
            if p.start > p.end || !p.quantity.is_finite() || p.quantity <= 0. {
                return Err(EnergyError::InvalidTerms);
            }
            for leg in [&mut p.pay, &mut p.receive] {
                normalize_observations(p.start, p.end, leg.payment_date, &mut leg.observations)?;
            }
            for leg in [&pay, &receive] {
                if !market::label(&leg.payment_currency) {
                    return Err(EnergyError::InvalidTerms);
                }
                let fixed = match &leg.price {
                    EnergyPrice::Fixed(x) => Some(x),
                    EnergyPrice::Indexed { index, basis } => {
                        p.unit.units_in(index.unit())?;
                        basis.as_ref()
                    }
                };
                if let Some(x) = fixed {
                    p.unit.units_in(x.unit)?;
                    if !market::label(&x.currency) || !x.amount.all_lanes_finite() {
                        return Err(EnergyError::InvalidTerms);
                    }
                }
            }
        }
        Ok(Self {
            pay,
            receive,
            periods,
        })
    }
    /// Input-period order; each leg's observation weights are normalized to sum to one.
    pub fn periods(&self) -> &[EnergyDeliveryPeriod] {
        &self.periods
    }
    /// Value each local cash at its payment date using that leg's discount curve.
    /// Translate its PV at the NPV date, not by reusing a fixing-date price conversion.
    pub fn price(
        &self,
        m: &EnergyMarket<'_, T>,
        dates: SwapValuationDates,
        fx: impl FnMut(EnergyFxQuery<'_>) -> Result<T, EnergyError>,
    ) -> Result<EnergySwapValue<T>, EnergyError> {
        self.price_with_pv_terms::<false>(m, dates, fx, |_, _, _, _, _| {})
    }
    // Both reporting cuts use the identical resolved quantities, price data
    // and FX calls. A fee-inclusive net may need their pre-rounding factors.
    fn price_with_pv_terms<const EMIT: bool>(
        &self,
        m: &EnergyMarket<'_, T>,
        dates: SwapValuationDates,
        mut fx: impl FnMut(EnergyFxQuery<'_>) -> Result<T, EnergyError>,
        mut emit: impl FnMut(T, T, T, T, Wide),
    ) -> Result<EnergySwapValue<T>, EnergyError> {
        TapeScope::rollback_on_err(|| {
            if dates.settlement < m.as_of || !market::label(m.report_currency) {
                return Err(EnergyError::InvalidTerms);
            }
            let mut out = EnergySwapValue {
                npv: T::zero(),
                pay_leg_pv: T::zero(),
                receive_leg_pv: T::zero(),
                payments: Vec::new(),
            };
            let mut rate = |from: &str, to: &str, date, purpose| {
                exchange_rate(&mut fx, from, to, date, purpose)
            };
            for (i, p) in self.periods.iter().enumerate() {
                for (side, leg, clause, market) in [
                    (EnergySide::Pay, &self.pay, &p.pay, &m.pay),
                    (EnergySide::Receive, &self.receive, &p.receive, &m.receive),
                ] {
                    let date = clause.payment_date;
                    if !dates.entitled(date) {
                        continue;
                    }
                    let market = market.as_ref().ok_or(EnergyError::MissingMarket)?;
                    if leg.payment_currency != market.discount_currency
                        || !dates.valid(m.as_of, market.discount.reference_date())
                    {
                        return Err(EnergyError::InvalidTerms);
                    }
                    let df = CashflowDiscount::new(
                        market.discount,
                        market.discount_clock,
                        dates.npv_date,
                    )?
                    .at(date)?;
                    let sign = if side == EnergySide::Pay { -1. } else { 1. };
                    let mut cash = T::zero();
                    let mut components = Vec::new();
                    let mut observations = Vec::with_capacity(clause.observations.len());
                    for o in &clause.observations {
                        if o.weight == 0. {
                            continue;
                        }
                        let (fx_date, kind) = leg.price_fx.resolve(m.as_of, o.fixing_date, date);
                        let mut convert = |price: T, ccy: &str, unit| {
                            let physical = p.unit.units_in(unit)?;
                            let exchange = rate(ccy, &leg.payment_currency, fx_date, kind)?;
                            if EMIT {
                                components.push((
                                    price,
                                    exchange,
                                    Wide::from_f64(sign) * p.quantity * o.weight * physical,
                                ));
                            }
                            Ok::<T, EnergyError>(convert_price(price, exchange, physical))
                        };
                        let (price, source, index_level) = match &leg.price {
                            EnergyPrice::Fixed(x) => (
                                convert(x.amount, &x.currency, x.unit)?,
                                EnergyPriceSource::Fixed,
                                None,
                            ),
                            EnergyPrice::Indexed { index, basis } => {
                                let (v, src) = market
                                    .index
                                    .as_ref()
                                    .ok_or(EnergyError::MissingMarket)?
                                    .price(index, o.fixing_date, m.as_of)?;
                                let raw = v;
                                let mut v = convert(raw, index.currency(), index.unit())?;
                                if let Some(z) = basis {
                                    v += convert(z.amount, &z.currency, z.unit)?;
                                }
                                (v, src, Some(raw))
                            }
                        };
                        let quantity = p.quantity * o.weight;
                        let part = price * (sign * quantity);
                        if quantity == 0. || !price.all_lanes_finite() || !part.all_lanes_finite() {
                            return Err(EnergyError::InvalidValue);
                        }
                        cash += part;
                        observations.push(EnergyObservationValue {
                            delivery_date: o.delivery_date,
                            fixing_date: o.fixing_date,
                            source,
                            index_level,
                            quantity,
                            price,
                            signed_cash: part,
                        });
                    }
                    let local_pv = cash * df;
                    let reporting_fx = rate(
                        &leg.payment_currency,
                        m.report_currency,
                        dates.npv_date,
                        EnergyFxUse::Reporting,
                    )?;
                    let reporting_pv = local_pv * reporting_fx;
                    if EMIT {
                        for (price, ex, units) in components {
                            emit(price, ex, df, reporting_fx, units);
                        }
                    }
                    if ![cash, local_pv, reporting_pv]
                        .iter()
                        .all(|x| x.all_lanes_finite())
                    {
                        return Err(EnergyError::InvalidValue);
                    }
                    match side {
                        EnergySide::Pay => out.pay_leg_pv += reporting_pv,
                        EnergySide::Receive => out.receive_leg_pv += reporting_pv,
                    }
                    out.payments.push(EnergyPayment {
                        period: i,
                        side,
                        payment_date: date,
                        currency: leg.payment_currency.clone(),
                        unit: p.unit,
                        observations,
                        signed_cash: cash,
                        local_pv,
                        reporting_pv,
                    });
                }
            }
            out.npv = out.pay_leg_pv + out.receive_leg_pv;
            if !out.npv.all_lanes_finite()
                || !out.pay_leg_pv.all_lanes_finite()
                || !out.receive_leg_pv.all_lanes_finite()
            {
                return Err(EnergyError::InvalidValue);
            }
            Ok(out)
        })
    }
}

pub(super) fn exchange_rate<T: Real>(
    fx: &mut impl FnMut(EnergyFxQuery<'_>) -> Result<T, EnergyError>,
    from: &str,
    to: &str,
    date: Date,
    purpose: EnergyFxUse,
) -> Result<T, EnergyError> {
    if from == to {
        return Ok(T::one());
    }
    let x = fx(EnergyFxQuery {
        source: from,
        target: to,
        date,
        purpose,
    })?;
    if x.all_lanes_finite() && x.val() > 0. {
        Ok(x)
    } else {
        Err(EnergyError::InvalidFx)
    }
}

// Convert a price per physical unit and its FX mark without overflowing the
// intermediate quote before the opposing scale (including AD lanes).
pub(super) fn convert_price<T: Real>(price: T, fx: T, units: f64) -> T {
    let p = Wide::from_f64(price.val());
    let q = Wide::from_f64(fx.val());
    let u = Wide::from_f64(units);
    T::lift_jet2_fn(
        &[price, fx],
        (p * q * u).to_f64(),
        |i| if i == 0 { q * u } else { p * u },
        |i, j| if i == j { Wide::ZERO } else { u },
    )
}
