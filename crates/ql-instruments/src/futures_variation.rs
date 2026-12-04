//! Exact settlement variation on one listed futures series. Prices are
//! signed integer quote ticks, quantities signed contracts, and cash units
//! are the settlement currency's minor unit. No FX, fees or physical invoice.
use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};
use ql_time::Date;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuturesRounding {
    /// Round each per-contract price level to money before differencing.
    Normal,
    /// Round the quantity-weighted price change of each individual fill
    /// and of the opening net position separately.
    SpecialNotional,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FuturesVariationError {
    #[error("the tick value must be a positive rational amount")]
    TickValue,
    #[error("a carried position requires its prior official settlement")]
    MissingPrevious,
    #[error("invalid clearing, banking, expiry, or opening reference dates")]
    Dates,
    #[error("expected the next clearing session {0}")]
    WrongSession(Date),
    #[error("no clearing session remains")]
    Final,
    #[error("new fills cannot clear after the specified last trading session")]
    AfterLastTrade,
    #[error("no official settlement posted for required session {0}")]
    MissingSettlement(Date),
    #[error("the net number of contracts does not fit i64")]
    PositionOverflow,
    #[error("the required cash amount does not fit i128 minor units")]
    CashOverflow,
}
type Result<T> = std::result::Result<T, FuturesVariationError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuturesTickValue {
    numerator: u64,
    denominator: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuturesFill {
    /// Positive for a buy and negative for a sell.
    pub lots: i64,
    pub price_ticks: i64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuturesVariation {
    /// None only if this gross component overflows i128. Its contribution
    /// to the exact total below is still included.
    pub opening_minor: Option<i128>,
    pub trades_minor: Option<i128>,
    pub total_minor: i128,
    /// Opening plus fills. On a final settlement these contracts receive
    /// their variation before the cash-settled position is extinguished.
    pub closing_lots: i64,
}
impl FuturesTickValue {
    /// Minor settlement-currency units for a one-tick move in one contract.
    /// This already includes the contract value factor; do not multiply by
    /// physical units per lot again.
    pub fn new(numerator: u64, denominator: u64) -> Result<Self> {
        if numerator == 0 || denominator == 0 {
            return Err(FuturesVariationError::TickValue);
        }
        let (mut a, mut b) = (numerator, denominator);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Ok(Self {
            numerator: numerator / a,
            denominator: denominator / a,
        })
    }
    pub fn numerator(self) -> u64 {
        self.numerator
    }
    pub fn denominator(self) -> u64 {
        self.denominator
    }
    // Multiply by the tick value and round to minor units, half away from zero.
    fn money(self, ticks: BigInt) -> BigInt {
        let n = ticks * self.numerator;
        let q = &n / self.denominator;
        let rem = (&n % self.denominator).abs();
        if (rem << 1) >= BigInt::from(self.denominator) {
            q + n.signum()
        } else {
            q
        }
    }
    pub fn variation(
        self,
        rounding: FuturesRounding,
        opening_lots: i64,
        previous_ticks: Option<i64>,
        fills: &[FuturesFill],
        close_ticks: i64,
    ) -> Result<FuturesVariation> {
        let close = BigInt::from(close_ticks);
        let close_money = self.money(close.clone());
        let delta = |q: i64, p: i64| {
            if q == 0 {
                return BigInt::zero();
            }
            match rounding {
                FuturesRounding::Normal => (&close_money - self.money(BigInt::from(p))) * q,
                FuturesRounding::SpecialNotional => self.money((&close - p) * q),
            }
        };
        let open = if opening_lots == 0 {
            BigInt::zero()
        } else {
            delta(
                opening_lots,
                previous_ticks.ok_or(FuturesVariationError::MissingPrevious)?,
            )
        };
        let (mut trades, mut qty) = (BigInt::zero(), BigInt::from(opening_lots));
        for fill in fills {
            trades += delta(fill.lots, fill.price_ticks);
            qty += fill.lots;
        }
        Ok(FuturesVariation {
            total_minor: minor(&(&open + &trades))?,
            closing_lots: qty
                .to_i64()
                .ok_or(FuturesVariationError::PositionOverflow)?,
            opening_minor: open.to_i128(),
            trades_minor: trades.to_i128(),
        })
    }
}
fn minor(x: &BigInt) -> Result<i128> {
    x.to_i128().ok_or(FuturesVariationError::CashOverflow)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuturesClearingSession {
    /// The resolved clearing business date, not necessarily execution date.
    pub date: Date,
    pub bank_date: Date,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuturesClearedDay {
    pub session: FuturesClearingSession,
    pub settlement_ticks: i64,
    pub variation: FuturesVariation,
    /// Zero after the final cash settlement; otherwise variation.closing_lots.
    pub carrying_lots: i64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuturesClearingBalance {
    pub banked_minor: i128,
    pub pending_minor: i128,
    /// Sum of all included variation since this book's opening reference;
    /// not a second payment or the current open-trade NPV.
    pub lifetime_minor: i128,
    pub carrying_lots: i64,
}
#[derive(Clone, Debug)]
pub struct FuturesClearingBook {
    tick: FuturesTickValue,
    rounding: FuturesRounding,
    last_trade: Date,
    sessions: Vec<FuturesClearingSession>,
    opening: i64,
    previous: Option<(Date, i64)>,
    days: Vec<FuturesClearedDay>,
}
impl FuturesClearingBook {
    /// A single series with an explicit schedule. The last session is final
    /// cash settlement. All fills are assumed cleared by `last_trade`;
    /// late allocations and corrections are outside this book. A nonzero
    /// opening inventory needs the previous session's official same-series
    /// settlement. Its starting snapshot is only available after that close.
    pub fn new(
        tick: FuturesTickValue,
        rounding: FuturesRounding,
        last_trade: Date,
        sessions: Vec<FuturesClearingSession>,
        opening_lots: i64,
        previous: Option<(Date, i64)>,
    ) -> Result<Self> {
        let Some(last) = sessions.last() else {
            return Err(FuturesVariationError::Dates);
        };
        if last_trade > last.date
            || sessions.iter().any(|d| d.bank_date < d.date)
            || sessions
                .windows(2)
                .any(|p| p[0].date >= p[1].date || p[0].bank_date > p[1].bank_date)
            || previous.is_some_and(|(d, _)| d >= sessions[0].date)
        {
            return Err(FuturesVariationError::Dates);
        }
        if opening_lots != 0 && previous.is_none() {
            return Err(FuturesVariationError::MissingPrevious);
        }
        Ok(Self {
            tick,
            rounding,
            last_trade,
            sessions,
            opening: opening_lots,
            previous,
            days: Vec::new(),
        })
    }
    pub fn tick_value(&self) -> FuturesTickValue {
        self.tick
    }
    pub fn rounding(&self) -> FuturesRounding {
        self.rounding
    }
    pub fn last_trade_date(&self) -> Date {
        self.last_trade
    }
    pub fn final_date(&self) -> Date {
        self.sessions
            .last()
            .expect("nonempty session schedule")
            .date
    }
    pub fn sessions(&self) -> &[FuturesClearingSession] {
        &self.sessions
    }
    pub fn cleared_days(&self) -> &[FuturesClearedDay] {
        &self.days
    }
    pub fn next_session(&self) -> Option<FuturesClearingSession> {
        self.sessions.get(self.days.len()).copied()
    }
    pub fn carrying_lots(&self) -> i64 {
        self.days.last().map_or(self.opening, |p| p.carrying_lots)
    }
    /// Post exactly the next official close and its fills; failure does not
    /// advance the book. The immediately prior clearing mark (not the most
    /// recent banked cash) resets the variation reference.
    pub fn post(
        &mut self,
        date: Date,
        close_ticks: i64,
        fills: &[FuturesFill],
    ) -> Result<FuturesClearedDay> {
        let session = self.next_session().ok_or(FuturesVariationError::Final)?;
        if session.date != date {
            return Err(FuturesVariationError::WrongSession(session.date));
        }
        if date > self.last_trade && fills.iter().any(|f| f.lots != 0) {
            return Err(FuturesVariationError::AfterLastTrade);
        }
        let prev = self
            .days
            .last()
            .map(|d| d.settlement_ticks)
            .or(self.previous.map(|(_, p)| p));
        let variation = self.tick.variation(
            self.rounding,
            self.carrying_lots(),
            prev,
            fills,
            close_ticks,
        )?;
        let carrying_lots = if date == self.final_date() {
            0
        } else {
            variation.closing_lots
        };
        let row = FuturesClearedDay {
            session,
            settlement_ticks: close_ticks,
            variation,
            carrying_lots,
        };
        self.days.push(row);
        Ok(row)
    }
    /// Cash known at a requested clearing/banking cut. A future loaded row
    /// cannot affect an earlier view. Missing past official marks needed for
    /// pending cash are errors, never forecasts from a different contract.
    pub fn balance(
        &self,
        as_of: Date,
        include_today_close: bool,
        include_today_bank: bool,
    ) -> Result<FuturesClearingBalance> {
        self.check_origin(as_of)?;
        if !include_today_close && self.previous.is_some_and(|(d, _)| d == as_of) {
            return Err(FuturesVariationError::Dates);
        }
        let n = self
            .sessions
            .partition_point(|s| s.date < as_of || include_today_close && s.date == as_of);
        let rows = self.posted(n)?;
        let b = rows.partition_point(|s| {
            s.session.bank_date < as_of || include_today_bank && s.session.bank_date == as_of
        });
        let banked = sum_days(&rows[..b]);
        let pending = sum_days(&rows[b..]);
        Ok(FuturesClearingBalance {
            banked_minor: minor(&banked)?,
            pending_minor: minor(&pending)?,
            lifetime_minor: minor(&(banked + pending))?,
            carrying_lots: rows.last().map_or(self.opening, |p| p.carrying_lots),
        })
    }
    /// Banked variation only. Does not require marks for sessions whose
    /// banking date lies beyond this cut.
    pub fn banked_minor(&self, as_of: Date, include_today_bank: bool) -> Result<i128> {
        self.check_origin(as_of)?;
        let n = self
            .sessions
            .partition_point(|s| s.bank_date < as_of || include_today_bank && s.bank_date == as_of);
        minor(&sum_days(self.posted(n)?))
    }
    fn check_origin(&self, date: Date) -> Result<()> {
        if self.previous.is_some_and(|(d, _)| d > date) {
            Err(FuturesVariationError::Dates)
        } else {
            Ok(())
        }
    }
    fn posted(&self, n: usize) -> Result<&[FuturesClearedDay]> {
        self.days.get(..n).ok_or_else(|| {
            FuturesVariationError::MissingSettlement(self.sessions[self.days.len()].date)
        })
    }
}
fn sum_days(days: &[FuturesClearedDay]) -> BigInt {
    days.iter()
        .map(|d| BigInt::from(d.variation.total_minor))
        .sum()
}
