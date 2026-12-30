//! Cash/equity split valuation of a bullet, physically convertible bond.
//! All decisions observe ex-dividend stock. A put takes priority over an issuer
//! cap; the holder then keeps current coupon cash or elects shares instead.
//! Already detached coupons survive either decision. Ties retain continuation.
mod grid;
mod tree;
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum DatedConvertibleError {
    #[error("invalid convertible terms: {0}")]
    Terms(&'static str),
    #[error("unrepresentable convertible value or grid")]
    Numerical,
    #[error(transparent)]
    Bond(#[from] ql_instruments::bond::DatedFixedBondError),
    #[error(transparent)]
    Equity(#[from] ql_instruments::DatedEquityMarketError),
}
use DatedConvertibleError as E;
use grid::{Grid, Mark};
use ql_instruments::bond::{DatedBondPrice, DatedFixedBond};
use ql_instruments::{DatedEquityMarket, EquityDiscountCurve, EquitySpotSide};
use ql_time::Date;
use std::collections::{BTreeMap, BTreeSet};
use tree::{Balance, Redemption};

#[derive(Debug, Clone)]
pub enum ConvertibleExercise {
    European(Date),
    Bermudan(Vec<Date>),
    American { from: Date, to: Date },
}
#[derive(Debug, Clone, Copy)]
pub struct ConvertibleCall {
    pub notice: Date,
    pub redemption: Date,
    /// Absolute quote per 100 par, paid on redemption.
    pub price: DatedBondPrice,
    /// If specified, stock on notice must exceed or equal this multiple
    /// of bullet redemption cash / shares. Not an N-of-M history test.
    pub trigger_multiple: Option<f64>,
    /// Holder can elect shares on called redemption even outside the ordinary window.
    pub conversion_on_call: bool,
}
#[derive(Debug, Clone, Copy)]
pub struct ConvertiblePut {
    pub date: Date,
    pub price: DatedBondPrice,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertibleOwnership {
    Buyer,
    HeldSince(Date),
}
#[derive(Debug, Clone, Copy)]
pub struct ConvertibleDates {
    pub valuation: Date,
    pub settlement: Date,
    pub reporting: Date,
    pub ownership: ConvertibleOwnership,
    /// Known irrevocable call; identify it by its original notice date.
    /// None means notices prior to valuation were not exercised.
    pub called_notice: Option<Date>,
}
pub struct ConvertibleMarket<'a> {
    pub equity: &'a DatedEquityMarket,
    pub spot: f64,
    pub spot_side: EquitySpotSide,
    /// Multiplicative credit-only discount (e.g. exp(-spread*t)), in addition to risk-free.
    /// No default intensity, jump or recovery is inferred.
    pub spread_discount: &'a EquityDiscountCurve,
    /// Cash/share on ex-date. The escrowed stock and all decisions are ex-dividend.
    pub cash_dividends: &'a [(Date, f64)],
}
#[derive(Debug, Clone, Copy)]
pub struct DatedConvertibleValue {
    /// Value of the requested ownership claim, discounted to valuation.
    pub currency_pv: f64,
    pub cash_pv: f64,
    pub equity_pv: f64,
    /// Portion of cash_pv irrevocably detached and still unpaid as of valuation.
    pub retained_coupon_pv: f64,
    /// Requested claim in units of risk-free cash on reporting date.
    pub reporting_value: f64,
    /// New-buyer forward settlement quotes (ex detached receivables), per 100 par.
    pub dirty_per_100: f64,
    pub clean_per_100: f64,
    pub accrued_per_100: f64,
    pub steps: usize,
}
/// Bullet bond. Original coupon cash and principal amounts are currency amounts.
#[derive(Debug, Clone)]
pub struct DatedConvertible {
    bond: DatedFixedBond,
    shares: f64,
    maturity: Date,
    face: f64,
    redemption: f64,
    exercise: ConvertibleExercise,
    calls: Vec<ConvertibleCall>,
    puts: Vec<ConvertiblePut>,
}
fn checked(x: f64) -> Result<f64, E> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(E::Numerical)
    }
}
impl DatedConvertible {
    pub fn new(
        bond: DatedFixedBond,
        shares_per_100: f64,
        exercise: ConvertibleExercise,
        calls: Vec<ConvertibleCall>,
        puts: Vec<ConvertiblePut>,
    ) -> Result<Self, E> {
        let [p] = bond.principal_payments() else {
            return Err(E::Terms("single bullet principal required"));
        };
        let (maturity, face, redemption) = (p.payment_date, p.face_repaid, p.amount);
        let shares = checked(shares_per_100 * (face / 100.))?;
        if shares <= 0. || redemption <= 0. || bond.cashflows().iter().any(|f| f.amount < 0.) {
            return Err(E::Terms(
                "positive conversion/redemption and nonnegative coupons required",
            ));
        }
        let legal = |d: Date| bond.redemption_basis(d).is_ok();
        let good = match &exercise {
            ConvertibleExercise::European(d) => legal(*d),
            ConvertibleExercise::American { from, to } => from <= to && legal(*from) && legal(*to),
            ConvertibleExercise::Bermudan(ds) => {
                !ds.is_empty()
                    && ds.iter().copied().all(legal)
                    && !ds.windows(2).any(|w| w[0] >= w[1])
            }
        };
        let valid_price = |p: DatedBondPrice| {
            let v = match p {
                DatedBondPrice::Clean(x) | DatedBondPrice::Dirty(x) => x,
            };
            v.is_finite() && v >= 0.
        };
        if !good
            || calls.windows(2).any(|w| w[0].redemption >= w[1].notice)
            || calls.iter().any(|c| {
                !legal(c.notice)
                    || !legal(c.redemption)
                    || c.notice > c.redemption
                    || !valid_price(c.price)
                    || c.trigger_multiple
                        .is_some_and(|z| !(z.is_finite() && z > 0.))
            })
            || puts.windows(2).any(|w| w[0].date >= w[1].date)
            || puts.iter().any(|p| !legal(p.date) || !valid_price(p.price))
        {
            return Err(E::Terms(
                "invalid exercise dates, price or overlapping notices",
            ));
        }
        Ok(Self {
            bond,
            shares,
            maturity,
            face,
            redemption,
            exercise,
            calls,
            puts,
        })
    }
    fn strike(&self, date: Date, quote: DatedBondPrice) -> Result<f64, E> {
        // Market clean quote plus market accrued, including negative accrual after detachment.
        let value = match quote {
            DatedBondPrice::Dirty(p) => p,
            DatedBondPrice::Clean(p) => {
                p + if date == self.maturity {
                    0.
                } else {
                    self.bond.accrued_per_100(date)?
                }
            }
        };
        let cash = checked(value * (self.face / 100.))?;
        if cash < 0. {
            return Err(E::Terms("negative dirty exercise cash"));
        }
        Ok(cash)
    }
    /// Value from the observed spot/variance date, with buyer rights from settlement.
    /// The dirty quote is the current buyer claim divided by risk-free settlement
    /// discount, not a deterministic spot roll that removes pre-settlement variance.
    /// A held claim additionally owns eligible detached cash and can convert earlier.
    /// Call windows cannot overlap; corporate actions, stochastic credit and dilution
    /// are not part of this separated-discount model.
    pub fn price(
        &self,
        dates: ConvertibleDates,
        m: &ConvertibleMarket<'_>,
        resolution: usize,
    ) -> Result<DatedConvertibleValue, E> {
        let a = dates.valuation;
        let s = dates.settlement;
        if s < a
            || s >= self.maturity
            || dates.reporting < a
            || !m.spot.is_finite()
            || m.spot <= 0.
            || matches!(dates.ownership,ConvertibleOwnership::HeldSince(h) if h>a)
        {
            return Err(E::Terms("dates/spot; settlement must precede maturity"));
        }
        self.bond.outstanding_face(a)?;
        if let ConvertibleOwnership::HeldSince(h) = dates.ownership {
            self.bond.outstanding_face(h)?;
        }
        let announced = dates
            .called_notice
            .map(|n| {
                self.calls
                    .iter()
                    .find(|c| c.notice == n && n <= a && c.redemption > s)
                    .ok_or(E::Terms("unknown, unexpired called notice required"))
            })
            .transpose()?;
        // A forward buyer does not own optional issuer/put decisions before delivery.
        // A known prior announcement with still-pending redemption is supported.
        if self
            .calls
            .iter()
            .any(|c| c.notice >= a && c.notice < s && Some(c.notice) != dates.called_notice)
            || self.puts.iter().any(|p| p.date >= a && p.date < s)
        {
            return Err(E::Terms("intervening optional call/put before settlement"));
        }
        let grid = Grid::new(self, dates, m, resolution)?;
        let (buyer, _) = self.claim(&grid, dates, m, ConvertibleOwnership::Buyer, announced)?;
        let (balance, retained) = match dates.ownership {
            ConvertibleOwnership::Buyer => (buyer, 0.),
            h => self.claim(&grid, dates, m, h, announced)?,
        };
        let dirty = checked(
            buyer.total() / m.equity.risk_free.relative_discount(a, s)? / self.face * 100.,
        )?;
        let accrued = self.bond.accrued_per_100(s)?;
        Ok(DatedConvertibleValue {
            currency_pv: balance.total(),
            cash_pv: balance.cash,
            equity_pv: balance.equity,
            reporting_value: checked(
                balance.total() / m.equity.risk_free.relative_discount(a, dates.reporting)?,
            )?,
            retained_coupon_pv: retained,
            dirty_per_100: dirty,
            clean_per_100: checked(dirty - accrued)?,
            accrued_per_100: accrued,
            steps: grid.edges.len(),
        })
    }
    fn claim(
        &self,
        grid: &Grid,
        dates: ConvertibleDates,
        m: &ConvertibleMarket<'_>,
        own: ConvertibleOwnership,
        announced: Option<&ConvertibleCall>,
    ) -> Result<(Balance, f64), E> {
        let a = dates.valuation;
        let cut = if own == ConvertibleOwnership::Buyer {
            dates.settlement
        } else {
            a
        };
        let mut retained = 0.;
        let mut marks = BTreeMap::<Date, Mark>::new();
        // An irrevocable notice replaces the terminal claim. The full equity
        // grid still sets the reserve for dividends after called redemption.
        let (end, redemption, convert) = match announced {
            Some(c) => (
                c.redemption,
                self.strike(c.redemption, c.price)?,
                c.conversion_on_call,
            ),
            None => (self.maturity, self.redemption, false),
        };
        let n = grid
            .layers
            .partition_point(|l| l.time <= f64::from(end.days()));
        let layers = &grid.layers[..n];
        let mut first = layers
            .iter()
            .find_map(|l| l.date.filter(|&d| l.exercise && d >= cut))
            .unwrap_or(end);
        for p in &self.puts {
            if p.date >= cut && p.date <= end {
                first = first.min(p.date);
                marks.entry(p.date).or_default().put = Some(self.strike(p.date, p.price)?);
            }
        }
        for c in &self.calls {
            if c.notice < cut || announced.is_some() {
                continue;
            }
            first = first.min(c.notice);
            marks.entry(c.redemption).or_default().end =
                Some((self.strike(c.redemption, c.price)?, c.conversion_on_call));
            let trigger = c
                .trigger_multiple
                .map(|x| checked(x * (self.redemption / self.shares)))
                .transpose()?
                .unwrap_or(0.);
            marks.entry(c.notice).or_default().start = Some(trigger);
        }
        // Cash that vests before the first decision is unconditional. Keeping
        // it out of the rollback preserves the terminal cash/share split.
        let mut certain = 0.;
        for f in self.bond.cashflows() {
            let Some(c) = &f.coupon else { continue };
            if f.payment_date <= cut {
                continue;
            }
            let pv = |at| {
                let df = m.equity.risk_free.relative_discount(at, f.payment_date)?
                    * m.spread_discount.relative_discount(at, f.payment_date)?;
                checked(f.amount * df)
            };
            let ex = c.ex_coupon_date.filter(|&d| d < f.payment_date);
            if ex.unwrap_or(f.payment_date) > end {
                continue;
            }
            if let Some(d) = ex
                && d <= cut
            {
                if matches!(own,ConvertibleOwnership::HeldSince(h) if h<d) {
                    retained += pv(a)?;
                }
            } else if f.payment_date < first || ex.is_some_and(|d| d <= first) {
                certain += pv(a)?;
            } else if let Some(d) = ex {
                marks.entry(d).or_default().detach += pv(d)?;
            } else {
                marks.entry(f.payment_date).or_default().coupon += f.amount;
            }
        }
        let t0 = layers.last().unwrap();
        let mut live = vec![Balance::cash(redemption); 2 * t0.width + 1];
        let mut called: Option<Vec<Balance>> = None;
        let (mut exact, mut notice_exact): (Option<Redemption>, Option<Redemption>) = (None, None);
        for (i, layer) in layers.iter().enumerate().rev() {
            let mark = layer
                .date
                .and_then(|d| marks.get(&d))
                .copied()
                .unwrap_or_default();
            let elective = layer.exercise && layer.time >= f64::from(cut.days());
            let holder_event =
                elective || mark.put.is_some() || mark.coupon != 0. || mark.detach != 0.;
            if i == 0 || holder_event || mark.start.is_some() {
                if let Some(k) = exact {
                    k.values(grid, i, &mut live)?;
                }
                if let (Some(k), Some(b)) = (notice_exact, called.as_mut()) {
                    k.values(grid, i, b)?;
                }
            }
            let make = |base: f64, convert: bool| Redemption {
                end: i,
                cash: base.max(mark.put.unwrap_or(base)) + mark.coupon,
                irrevocable: mark.detach,
                shares: if convert { self.shares } else { 0. },
            };
            if i + 1 == n && mark.start.is_none() {
                exact = Some(make(redemption, convert || elective));
            } else if holder_event || mark.start.is_some() {
                exact = None;
            }
            if let Some((price, convert)) = mark.end {
                called = Some(vec![Balance::cash(price); live.len()]);
                notice_exact = Some(make(price, convert || elective));
            } else if holder_event {
                notice_exact = None;
            }
            // The analytic redemption already includes the terminal mark.
            // These terminal nodes would be discarded by the exact rollback.
            if exact.is_none() && (elective || !mark.empty()) {
                for (j, v) in live.iter_mut().enumerate() {
                    let spot = layer.stock(j, grid.h)?;
                    let shares = Balance::shares(checked(spot * self.shares)?);
                    let adjust = |v: &mut Balance, may_convert: bool| -> Result<(), E> {
                        if let Some(p) = mark.put {
                            *v = v.better(Balance::cash(p));
                        }
                        v.cash += mark.coupon;
                        if may_convert {
                            *v = v.better(shares);
                        }
                        v.cash += mark.detach;
                        v.check()?;
                        Ok(())
                    };
                    adjust(v, elective)?;
                    if let Some(ref mut branch) = called {
                        let alt = &mut branch[j];
                        adjust(
                            alt,
                            elective || mark.end.is_some_and(|(_, convert)| convert),
                        )?;
                        if mark.start.is_some_and(|trigger| spot >= trigger) {
                            *v = v.cap(*alt);
                        }
                    }
                }
            }
            if mark.start.is_some() {
                called = None;
                notice_exact = None;
            }
            if i > 0 {
                let edge = &grid.edges[i - 1];
                let n = 2 * grid.layers[i - 1].width + 1;
                if exact.is_some() {
                    live.truncate(n)
                } else {
                    edge.back(&mut live)?;
                }
                if let Some(b) = called.as_mut() {
                    if notice_exact.is_some() {
                        b.truncate(n)
                    } else {
                        edge.back(b)?;
                    }
                }
            }
        }
        let mut v = live[0];
        v.cash += retained + certain;
        Ok((v.check()?, retained))
    }
}
