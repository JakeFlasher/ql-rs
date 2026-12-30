//! Mark a position in one listed energy expiry. This unrounded economic
//! value is distinct from daily booked cash, initial margin and delivery.
use super::{
    EnergyError, EnergyForwardCurve, EnergyFxQuery, EnergyFxUse, EnergyIndex, EnergyUnit,
    EnergyUnitPrice, convert_price, exchange_rate, market::label,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_time::Date;

type Result<T> = std::result::Result<T, EnergyError>;
#[derive(Clone, Debug, PartialEq)]
pub struct ListedEnergyFuture {
    code: String,
    index: EnergyIndex,
    delivery: Date,
    last_trade: Date,
    final_mark: Date,
    lot_unit: EnergyUnit,
    units_per_lot: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListedEnergyPriceKind {
    Trade,
    Market,
    Settlement,
}
#[derive(Clone, Copy, Debug)]
pub struct ListedEnergyPrice<'a, T = f64> {
    contract: &'a ListedEnergyFuture,
    date: Date,
    kind: ListedEnergyPriceKind,
    price: T,
}
impl<T: Copy> ListedEnergyPrice<'_, T> {
    pub fn date(&self) -> Date {
        self.date
    }
    pub fn kind(&self) -> ListedEnergyPriceKind {
        self.kind
    }
    /// Already normalized price; for a clearing quote this is a count of
    /// exchange ticks, not floating currency per unit.
    pub fn price(&self) -> T {
        self.price
    }
}
/// Individually specified costs in the settlement currency; positive is a
/// charge, negative a rebate. These are not inferred from past settlements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EnergyFutureFee<T: Real = f64> {
    Fixed(T),
    PerLot(T),
    PerUnit { rate: T, unit: EnergyUnit },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ListedEnergyValue<T: Real = f64> {
    pub gross: T,
    pub fees: T,
    pub net: T,
    pub reporting_value: T,
}
impl ListedEnergyFuture {
    /// Delivery is the curve pillar for this listed expiry; it need not be
    /// its last trading or final price publication date.
    pub fn new(
        code: impl Into<String>,
        index: EnergyIndex,
        delivery: Date,
        last_trade: Date,
        final_mark: Date,
        lot_unit: EnergyUnit,
        units_per_lot: f64,
    ) -> Result<Self> {
        let code = code.into();
        if !label(&code)
            || final_mark < last_trade
            || !units_per_lot.is_finite()
            || units_per_lot <= 0.
        {
            return Err(EnergyError::InvalidTerms);
        }
        lot_unit.units_in(index.unit())?;
        Ok(Self {
            code,
            index,
            delivery,
            last_trade,
            final_mark,
            lot_unit,
            units_per_lot,
        })
    }
    pub fn code(&self) -> &str {
        &self.code
    }
    pub fn index(&self) -> &EnergyIndex {
        &self.index
    }
    pub fn delivery(&self) -> Date {
        self.delivery
    }
    pub fn last_trade(&self) -> Date {
        self.last_trade
    }
    pub fn final_mark(&self) -> Date {
        self.final_mark
    }
    pub fn lot(&self) -> (f64, EnergyUnit) {
        (self.units_per_lot, self.lot_unit)
    }
    fn validate_date(&self, date: Date, kind: ListedEnergyPriceKind) -> Result<()> {
        if date > self.final_mark
            || (kind == ListedEnergyPriceKind::Trade && date > self.last_trade)
        {
            Err(EnergyError::InvalidTerms)
        } else {
            Ok(())
        }
    }
    /// Quote in the contract's settlement currency per its native index unit.
    pub fn quote<T: Real>(
        &self,
        date: Date,
        kind: ListedEnergyPriceKind,
        price: T,
    ) -> Result<ListedEnergyPrice<'_, T>> {
        self.validate_date(date, kind)?;
        Ok(ListedEnergyPrice {
            contract: self,
            date,
            kind,
            price: self.index.domain().check(price)?,
        })
    }
    /// Normalize a booked price once using its own unit and dated FX, not the
    /// reporting exchange rate on each subsequent date.
    pub fn quote_in<T: Real>(
        &self,
        date: Date,
        kind: ListedEnergyPriceKind,
        price: &EnergyUnitPrice<T>,
        mut fx: impl FnMut(EnergyFxQuery<'_>) -> Result<T>,
    ) -> Result<ListedEnergyPrice<'_, T>> {
        TapeScope::rollback_on_err(|| {
            self.validate_date(date, kind)?;
            if !label(&price.currency) {
                return Err(EnergyError::InvalidFx);
            }
            let amount = self.index.domain().check(price.amount)?;
            let units = self.index.unit().units_in(price.unit)?;
            let conversion = exchange_rate(
                &mut fx,
                &price.currency,
                self.index.currency(),
                date,
                EnergyFxUse::Fixing,
            )?;
            self.quote(date, kind, convert_price(amount, conversion, units))
        })
    }
    /// Indicative mark from a delivery curve observed on the stated snapshot
    /// date. The curve is queried at delivery, never at the snapshot date.
    /// This is not a substitute for an official due clearing settlement.
    pub fn curve_mark<T: Real>(
        &self,
        snapshot: Date,
        curve: &dyn EnergyForwardCurve<T>,
    ) -> Result<ListedEnergyPrice<'_, T>> {
        let kind = ListedEnergyPriceKind::Market;
        self.validate_date(snapshot, kind)?;
        if curve.index() != &self.index {
            return Err(EnergyError::WrongIndex);
        }
        TapeScope::rollback_on_err(|| {
            self.quote(snapshot, kind, curve.forward_price(self.delivery)?)
        })
    }
    /// Smooth money change from the supplied trade or official settlement.
    /// From the original trade this is lifetime marked P&L, **not** today's
    /// bankable variation. From a prior settlement only the unbanked change
    /// is marked. There is no terminal discount on an immediately marked price.
    pub fn value<T: Real>(
        &self,
        lots: i64,
        reference: ListedEnergyPrice<'_, T>,
        mark: ListedEnergyPrice<'_, T>,
        fees: &[EnergyFutureFee<T>],
        report_currency: &str,
        mut fx: impl FnMut(EnergyFxQuery<'_>) -> Result<T>,
    ) -> Result<ListedEnergyValue<T>> {
        TapeScope::rollback_on_err(|| {
            if self != reference.contract || self != mark.contract {
                return Err(EnergyError::WrongIndex);
            }
            if reference.date > mark.date
                || reference.kind == ListedEnergyPriceKind::Market
                || mark.kind == ListedEnergyPriceKind::Trade
            {
                return Err(EnergyError::InvalidTerms);
            }
            if !label(report_currency) {
                return Err(EnergyError::InvalidFx);
            }
            let hi = lots as f64;
            let signed =
                Wide::from_f64(hi) + Wide::from_f64((i128::from(lots) - hi as i128) as f64);
            let count = if lots < 0 { -signed } else { signed };
            let native = signed * self.units_per_lot * self.lot_unit.units_in(self.index.unit())?;
            let of = Wide::from_f64;
            let gross_w = (of(mark.price.val()) - of(reference.price.val())) * native;
            let mut args = vec![mark.price, reference.price];
            let mut weights = vec![native, -native];
            let gross = T::lift_jet2_fn(&args, gross_w.to_f64(), |i| weights[i], |_, _| Wide::ZERO);
            let mut costs = Wide::ZERO;
            let mut residual = Wide::ZERO;
            for fee in fees {
                let (amount, scale) = match *fee {
                    EnergyFutureFee::Fixed(x) => (x, of(1.)),
                    EnergyFutureFee::PerLot(x) => (x, count),
                    EnergyFutureFee::PerUnit { rate, unit } => (
                        rate,
                        count * self.units_per_lot * self.lot_unit.units_in(unit)?,
                    ),
                };
                if !amount.all_lanes_finite() {
                    return Err(EnergyError::InvalidValue);
                }
                let f = of(amount.val()) * scale;
                let h = costs + f;
                residual = residual
                    + if costs.exp2 >= f.exp2 {
                        (costs - h) + f
                    } else {
                        (f - h) + costs
                    };
                costs = h;
                args.push(amount);
                weights.push(-scale);
            }
            let net_w = (gross_w - costs) - residual;
            let fees = if fees.is_empty() {
                T::zero()
            } else {
                T::lift_jet2_fn(
                    &args[2..],
                    (costs + residual).to_f64(),
                    |i| -weights[i + 2],
                    |_, _| Wide::ZERO,
                )
            };
            let net = T::lift_jet2_fn(&args, net_w.to_f64(), |i| weights[i], |_, _| Wide::ZERO);
            // Multiply the *unrounded* settlement change by reporting FX. A
            // small true net may vanish in each printed leg or in local currency
            // yet still have a reportable value or exchange-rate sensitivity.
            let reporting_value = if self.index.currency() == report_currency {
                net
            } else if net_w.is_zero()
                && !args
                    .iter()
                    .zip(&weights)
                    .any(|(x, w)| !w.is_zero() && x.has_nonzero_derivative_lanes())
            {
                T::zero()
            } else {
                let fx = exchange_rate(
                    &mut fx,
                    self.index.currency(),
                    report_currency,
                    mark.date,
                    EnergyFxUse::Reporting,
                )?;
                let n = args.len();
                args.push(fx);
                T::lift_jet2_fn(
                    &args,
                    (net_w * fx.val()).to_f64(),
                    |i| if i == n { net_w } else { weights[i] * fx.val() },
                    |i, j| match (i == n, j == n) {
                        (true, false) => weights[j],
                        (false, true) => weights[i],
                        _ => Wide::ZERO,
                    },
                )
            };
            if ![gross, fees, net, reporting_value]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(EnergyError::InvalidValue);
            }
            Ok(ListedEnergyValue {
                gross,
                fees,
                net,
                reporting_value,
            })
        })
    }
}
/// A price in official integer exchange ticks tagged with its listed expiry.
/// It is never inferred by rounding a curve price.
pub type ListedEnergyTicks<'a> = ListedEnergyPrice<'a, i64>;
impl ListedEnergyFuture {
    pub fn tick_quote(
        &self,
        date: Date,
        kind: ListedEnergyPriceKind,
        ticks: i64,
    ) -> Result<ListedEnergyTicks<'_>> {
        self.validate_date(date, kind)?;
        if self.index.domain() == super::EnergyPriceDomain::StrictlyPositive && ticks <= 0 {
            return Err(EnergyError::InvalidPrice);
        }
        Ok(ListedEnergyTicks {
            contract: self,
            date,
            kind,
            price: ticks,
        })
    }
}
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum EnergyFutureClearingError {
    #[error(transparent)]
    Energy(#[from] EnergyError),
    #[error(transparent)]
    Clearing(#[from] ql_instruments::FuturesVariationError),
}
/// Cash-settled clearing book for a single expiry in its settlement
/// currency's minor units. No implicit futures roll, delivery invoice or FX.
pub struct EnergyFutureClearing<'a> {
    contract: &'a ListedEnergyFuture,
    book: ql_instruments::FuturesClearingBook,
}
impl<'a> EnergyFutureClearing<'a> {
    /// `money_tick` is the published cash value of one tick on one **whole
    /// lot**. It already includes the physical multiplier.
    pub fn new(
        contract: &'a ListedEnergyFuture,
        money_tick: ql_instruments::FuturesTickValue,
        rule: ql_instruments::FuturesRounding,
        sessions: Vec<ql_instruments::FuturesClearingSession>,
        opening_lots: i64,
        previous: Option<ListedEnergyTicks<'_>>,
    ) -> std::result::Result<Self, EnergyFutureClearingError> {
        if sessions.last().map(|s| s.date) != Some(contract.final_mark) {
            return Err(EnergyError::InvalidTerms.into());
        }
        let mut closed = None;
        if let Some(p) = previous {
            if p.contract != contract {
                return Err(EnergyError::WrongIndex.into());
            }
            if p.kind != ListedEnergyPriceKind::Settlement {
                return Err(EnergyError::InvalidTerms.into());
            }
            closed = Some((p.date, p.price));
        }
        let book = ql_instruments::FuturesClearingBook::new(
            money_tick,
            rule,
            contract.last_trade,
            sessions,
            opening_lots,
            closed,
        )?;
        Ok(Self { contract, book })
    }
    pub fn contract(&self) -> &'a ListedEnergyFuture {
        self.contract
    }
    pub fn ledger(&self) -> &ql_instruments::FuturesClearingBook {
        &self.book
    }
    /// Post the next official mark of this expiry. Fill dates are exchange
    /// session dates, not wall-clock execution timestamps. Individual fills, even at
    /// the same price, stay separate for notional-style cash rounding.
    pub fn post(
        &mut self,
        close: ListedEnergyTicks<'_>,
        fills: &[(i64, ListedEnergyTicks<'_>)],
    ) -> std::result::Result<ql_instruments::FuturesClearedDay, EnergyFutureClearingError> {
        if close.contract != self.contract {
            return Err(EnergyError::WrongIndex.into());
        }
        if close.kind != ListedEnergyPriceKind::Settlement {
            return Err(EnergyError::InvalidTerms.into());
        }
        let mut rows = Vec::with_capacity(fills.len());
        for &(lots, p) in fills {
            if p.contract != self.contract {
                return Err(EnergyError::WrongIndex.into());
            }
            if p.date != close.date || p.kind != ListedEnergyPriceKind::Trade {
                return Err(EnergyError::InvalidTerms.into());
            }
            rows.push(ql_instruments::FuturesFill {
                lots,
                price_ticks: p.price,
            });
        }
        Ok(self.book.post(close.date, close.price, &rows)?)
    }
}
