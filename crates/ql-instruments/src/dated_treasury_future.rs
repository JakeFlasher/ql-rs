//! Deterministic cash-and-carry choices, not a margin model or a stochastic delivery option.
use crate::{
    BondForwardQuote, BondForwardSide, BondIncomeDate, BondIncomeKind, BondIncomeMark,
    BondIncomeSource, DatedBondForwardError, DatedBondPrice, DatedFixedBond, DatedFixedBondError,
    ProjectedBondForward, ProjectedBondForwardError,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError,
    YieldTermStructure,
};
use ql_time::{Date, DayCounter};
use std::collections::BTreeSet;
use thiserror::Error;

/// Eligibility, conversion factors and business dates are supplied, not inferred.
#[derive(Clone, Debug, PartialEq)]
pub struct TreasuryDeliverable {
    pub bond_id: u32,
    pub bond: DatedFixedBond,
    pub conversion_factor: f64,
    pub delivery_dates: Vec<Date>,
}

#[derive(Clone, Copy)]
pub enum TreasurySpot<'a, T: Real = f64> {
    /// Nominal price per 100 outstanding at spot settlement.
    Quote(DatedBondPrice<T>),
    /// Price entitled bond cash on its issuer curve.
    Curve(&'a dyn YieldTermStructure<T>, &'a DayCounter),
}

pub struct TreasuryBondFunding<'a, T: Real = f64> {
    pub bond_id: u32,
    pub spot: TreasurySpot<'a, T>,
    pub repo: &'a dyn YieldTermStructure<T>,
    pub repo_clock: &'a DayCounter,
    pub income: &'a dyn YieldTermStructure<T>,
    pub income_clock: &'a DayCounter,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TreasuryDeliveryRow<T: Real = f64> {
    pub bond_id: u32,
    pub delivery_date: Date,
    pub conversion_factor: f64,
    pub spot_clean_100: T,
    pub spot_accrued_100: f64,
    pub delivery_accrued_100: f64,
    /// Retained cash discounted to spot on the issue's income curve, per 100.
    pub retained_income_100: T,
    pub forward_clean_100: T,
    /// Outright clean forward price divided by the published conversion factor.
    pub adjusted_quote_100: T,
    pub gross_basis_100: T,
    pub net_basis_100: T,
    /// Gross basis minus net basis.
    pub carry_100: T,
    /// Unrounded nominal dirty invoice in currency for one contract, not a clearing invoice.
    pub invoice_cash: T,
    /// Invoice less financed cost at delivery, in currency for one contract.
    pub seller_delivery_cash: T,
    /// Seller delivery cash discounted on the common curve to the reporting date.
    pub seller_surplus_pv: T,
    /// One rate financing both the spot and the actual dated retained cash.
    /// None for a zero tenor, an inadmissible target or an unrepresentable inversion.
    pub implied_repo: Option<T>,
    /// Rate financing the spot less income held at its independently marked PV.
    pub implied_repo_with_income: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TreasuryDeliveryAnalysis<T: Real = f64> {
    /// Bond input order, then that bond's eligible delivery dates.
    pub rows: Vec<TreasuryDeliveryRow<T>>,
    /// Minimum adjusted quote (points per 100), not an expectation or a margined futures price.
    pub fair_quote_100: f64,
    /// All exact primal ties in row order; no unique gradient is asserted at a tie.
    pub fair_rows: Vec<usize>,
    /// Cheapest nominal net-basis points at the supplied quote, before discounting.
    pub min_net_basis_rows: Vec<usize>,
    pub best_seller_pv_rows: Vec<usize>,
    /// Empty if no candidate's same-rate implied repo is identified.
    pub max_implied_repo_rows: Vec<usize>,
}

#[derive(Debug, Error, PartialEq)]
pub enum TreasuryFutureError {
    #[error("bad contract face, conversion factor, identifier or dated deliverable")]
    InvalidTerms,
    #[error("market entries must match the resolved deliverables in order")]
    WrongMarket,
    #[error("non-finite basis, quote, or cash")]
    NonFinite,
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Forward(#[from] ProjectedBondForwardError<DatedFixedBondError>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedTreasuryFuture {
    spot: Date,
    contract_face: f64,
    issues: Vec<TreasuryDeliverable>,
}

impl DatedTreasuryFuture {
    /// Each issue must remain tradable with unchanged outstanding face through its delivery window.
    pub fn new(
        spot_settlement: Date,
        contract_face: f64,
        deliverables: Vec<TreasuryDeliverable>,
    ) -> Result<Self, TreasuryFutureError> {
        if deliverables.is_empty() || !contract_face.is_finite() || contract_face <= 0. {
            return Err(TreasuryFutureError::InvalidTerms);
        }
        let mut ids = BTreeSet::new();
        for b in &deliverables {
            if !ids.insert(b.bond_id)
                || !b.conversion_factor.is_finite()
                || b.conversion_factor <= 0.
                || b.delivery_dates.is_empty()
                || b.delivery_dates[0] < spot_settlement
                || b.delivery_dates.windows(2).any(|p| p[0] >= p[1])
            {
                return Err(TreasuryFutureError::InvalidTerms);
            }
            b.bond.outstanding_face(spot_settlement)?;
            let last = b.delivery_dates[b.delivery_dates.len() - 1];
            if b.bond
                .principal_payments()
                .iter()
                .any(|p| spot_settlement < p.payment_date && p.payment_date <= last)
            {
                return Err(TreasuryFutureError::InvalidTerms);
            }
        }
        Ok(Self {
            spot: spot_settlement,
            contract_face,
            issues: deliverables,
        })
    }

    /// Resolved order expected by the market data slice.
    pub fn deliverables(&self) -> &[TreasuryDeliverable] {
        &self.issues
    }
    pub fn spot_settlement(&self) -> Date {
        self.spot
    }
    pub fn contract_face(&self) -> f64 {
        self.contract_face
    }

    /// The observed quote is in points per 100. All bonds and curves must be in the
    /// same currency. Issue-specific financing determines each forward; only the
    /// supplied common discount law compares dated profits. Neither future quote
    /// movements, daily margin nor exchange cash rounding is modeled.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        markets: &[TreasuryBondFunding<'_, T>],
        quote_100: T,
        common_discount: &D,
        common_clock: &DayCounter,
        report_date: Date,
        repo_day_count: DayCounter,
        repo_compounding: Compounding,
    ) -> Result<TreasuryDeliveryAnalysis<T>, TreasuryFutureError> {
        if markets.len() != self.issues.len()
            || self
                .issues
                .iter()
                .zip(markets)
                .any(|(b, m)| b.bond_id != m.bond_id)
        {
            return Err(TreasuryFutureError::WrongMarket);
        }
        finite(quote_100)?;
        InterestRate::try_new(0., repo_day_count.clone(), repo_compounding)
            .and_then(|r| r.discount_factor(1.))
            .map_err(DatedBondForwardError::from)
            .map_err(ProjectedBondForwardError::from)?;
        let common = CashflowDiscount::new(common_discount, common_clock, report_date)?;
        let mut rows = Vec::new();
        for (b, m) in self.issues.iter().zip(markets) {
            let mut source = PerHundred {
                bond: &b.bond,
                face: b.bond.outstanding_face(self.spot)?,
            };
            let repo = CashflowDiscount::new(m.repo, m.repo_clock, self.spot)?;
            let spot_accrued_100 = b.bond.accrued_per_100(self.spot)?;
            let strike_clean = finite(quote_100 * b.conversion_factor)?;
            let strike = BondForwardQuote::Nominal(DatedBondPrice::Clean(strike_clean));
            for &date in &b.delivery_dates {
                let f = ProjectedBondForward::try_new(self.spot, date, None)
                    .map_err(ProjectedBondForwardError::from)?;
                let v = match m.spot {
                    TreasurySpot::Quote(q) => f.price_from_spot_quote(
                        &mut source,
                        BondForwardSide::Short,
                        strike,
                        BondForwardQuote::Nominal(q),
                        m.repo,
                        m.repo_clock,
                        m.income,
                        m.income_clock,
                        Some(self.spot),
                    )?,
                    TreasurySpot::Curve(c, dc) => f.price_multi_curve(
                        &mut source,
                        BondForwardSide::Short,
                        strike,
                        c,
                        dc,
                        m.repo,
                        m.repo_clock,
                        m.income,
                        m.income_clock,
                        Some(self.spot),
                    )?,
                };
                let spot_clean_100 = match m.spot {
                    TreasurySpot::Quote(DatedBondPrice::Clean(q)) => q,
                    _ => finite(v.spot_value - spot_accrued_100)?,
                };
                let delivery_accrued_100 = b.bond.accrued_per_100(date)?;
                let gross_basis_100 = finite(spot_clean_100 - strike_clean)?;
                // Use the short forward's cash residual: subtracting two rounded
                // clean prices can erase a small but real retained payment.
                let net_basis_100 = finite(-v.npv / repo.at(date)?)?;
                let lot = |p: T| {
                    if (self.contract_face / 100.).is_normal() {
                        p * (self.contract_face / 100.)
                    } else {
                        (p / 100.) * self.contract_face
                    }
                };
                let seller_delivery_cash = finite(lot(-net_basis_100))?;
                let spot = match m.spot {
                    TreasurySpot::Quote(q) => BondForwardQuote::Nominal(q),
                    TreasurySpot::Curve(..) => BondForwardQuote::BookedCash(v.spot_value),
                };
                rows.push(TreasuryDeliveryRow {
                    bond_id: b.bond_id,
                    delivery_date: date,
                    conversion_factor: b.conversion_factor,
                    spot_clean_100,
                    spot_accrued_100,
                    delivery_accrued_100,
                    retained_income_100: v.spot_income,
                    forward_clean_100: v.fair_strike,
                    adjusted_quote_100: finite(v.fair_strike / b.conversion_factor)?,
                    gross_basis_100,
                    net_basis_100,
                    carry_100: finite(gross_basis_100 - net_basis_100)?,
                    invoice_cash: finite(lot(strike_clean + delivery_accrued_100))?,
                    seller_delivery_cash,
                    seller_surplus_pv: finite(seller_delivery_cash * common.at(date)?)?,
                    implied_repo: optional_repo(f.implied_repo_rate(
                        &mut source,
                        spot,
                        strike,
                        repo_day_count.clone(),
                        repo_compounding,
                    ))?,
                    implied_repo_with_income: optional_repo(f.implied_yield_with_income(
                        &mut source,
                        spot,
                        strike,
                        m.income,
                        m.income_clock,
                        repo_day_count.clone(),
                        repo_compounding,
                    ))?,
                });
            }
        }
        let fair_rows = maximizing(rows.iter().map(|r| Some(-r.adjusted_quote_100.val())));
        Ok(TreasuryDeliveryAnalysis {
            fair_quote_100: rows[fair_rows[0]].adjusted_quote_100.val(),
            fair_rows,
            min_net_basis_rows: maximizing(rows.iter().map(|r| Some(-r.net_basis_100.val()))),
            best_seller_pv_rows: maximizing(rows.iter().map(|r| Some(r.seller_surplus_pv.val()))),
            max_implied_repo_rows: maximizing(rows.iter().map(|r| r.implied_repo.map(|x| x.val()))),
            rows,
        })
    }
}

fn finite<T: Real>(x: T) -> Result<T, TreasuryFutureError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(TreasuryFutureError::NonFinite)
}
fn optional_repo<T: Real>(
    r: Result<T, ProjectedBondForwardError<DatedFixedBondError>>,
) -> Result<Option<T>, TreasuryFutureError> {
    match r {
        Ok(x) => Ok(Some(finite(x)?)),
        Err(ProjectedBondForwardError::Forward(
            DatedBondForwardError::InvalidRepoTarget
            | DatedBondForwardError::NoImpliedRepoRate
            | DatedBondForwardError::Rate(
                InterestRateError::InvalidFactor | InterestRateError::NonFinite,
            )
            | DatedBondForwardError::NonFinite,
        )) => Ok(None),
        Err(e) => Err(e.into()),
    }
}
fn maximizing(values: impl Iterator<Item = Option<f64>>) -> Vec<usize> {
    let mut best = f64::NEG_INFINITY;
    let mut ids = Vec::new();
    for (i, x) in values.enumerate() {
        if let Some(x) = x
            && x >= best
        {
            if x > best {
                best = x;
                ids.clear();
            }
            ids.push(i);
        }
    }
    ids
}

// A standard 100 face in the existing bond cash/repo engine. Computing an
// invoice on the original issue face then rescaling a tiny net profit can
// spuriously untie economically identical deliverables with different faces.
struct PerHundred<'a> {
    bond: &'a DatedFixedBond,
    face: f64,
}
impl PerHundred<'_> {
    fn points(&self, x: f64) -> f64 {
        if (self.face / 100.).is_normal() {
            x / (self.face / 100.)
        } else {
            (x / self.face) * 100.
        }
    }
}
impl<T: Real> BondIncomeSource<T> for PerHundred<'_> {
    type Error = DatedFixedBondError;
    fn cash_dates(&self) -> Vec<BondIncomeDate> {
        let mut d = <&DatedFixedBond as BondIncomeSource<f64>>::cash_dates(&self.bond);
        for row in &mut d {
            if let BondIncomeKind::Principal { face_repaid } = &mut row.kind {
                *face_repaid = self.points(*face_repaid);
            }
        }
        d
    }
    fn outstanding_face(&self, _: Date) -> Result<f64, Self::Error> {
        Ok(100.)
    }
    fn accrued_per_100(&mut self, d: Date) -> Result<T, Self::Error> {
        self.bond.accrued_per_100(d).map(T::from_f64)
    }
    fn amount_at(&mut self, i: usize) -> Result<T, Self::Error> {
        let coupons = self.bond.fixed_coupons();
        let amount = if let Some(c) = coupons.get(i) {
            c.interest(c.accrual_start, c.accrual_end)?
        } else {
            self.bond
                .principal_payments()
                .get(i - coupons.len())
                .ok_or(DatedFixedBondError::InvalidDates)?
                .amount
        };
        Ok(T::from_f64(self.points(amount)))
    }
    fn cash_at(&mut self, i: usize) -> Result<BondIncomeMark<T>, Self::Error> {
        let m = <&DatedFixedBond as BondIncomeSource<f64>>::cash_at(&mut self.bond, i)?;
        Ok(BondIncomeMark {
            amount: T::from_f64(self.points(m.amount)),
            coupon_bps: T::from_f64(self.points(m.coupon_bps)),
        })
    }
}
