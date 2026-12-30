//! Conditional catastrophe cash under explicit weighted paths. Discounted physical
//! expectations are not market prices absent a pricing-measure assumption.
mod beta_risk;
mod risk;
mod seasonal;
pub use beta_risk::*;
use ql_ad::Real;
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_instruments::{
    DatedFixedBond, DatedFixedBondError, DatedPrincipal, IborCoupon, IborCouponError,
    OvernightMarket,
};
use ql_time::{Date, DayCounter};
pub use risk::*;
pub use seasonal::seasonal_cat_paths;

#[derive(Debug, PartialEq, thiserror::Error)]
pub enum DatedCatError {
    #[error("invalid dated cat terms: {0}")]
    Terms(&'static str),
    #[error("missing IBOR market for an entitled unvested coupon")]
    MissingIbor,
    #[error("unrepresentable catastrophe cash or exposure")]
    Value,
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Ibor(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}
use DatedCatError as E;
fn finite<T: Real>(v: T) -> Result<T, E> {
    v.all_lanes_finite().then_some(v).ok_or(E::Value)
}
#[derive(Debug, Clone, Copy)]
pub enum CatCouponVesting {
    AtPayment,
    /// Fix the amount on contractual ex-date if present, else on payment.
    AtExOrPayment,
    /// Opening risky notional averaged over actual days in [accrual start, end).
    CalendarDayAccrual,
}
#[derive(Debug, Clone, Copy)]
pub enum CatEntitlement {
    Buyer,
    HeldSince(Date),
}
#[derive(Debug, Clone)]
pub struct CatIborCoupon {
    pub coupon: IborCoupon,
    pub notional: f64,
    pub gearing: f64,
    pub spread: f64,
}
#[derive(Debug, Clone)]
enum BaseCoupon {
    Fixed(f64),
    Ibor(Box<CatIborCoupon>),
}
#[derive(Debug, Clone)]
struct Coupon {
    start: Date,
    end: Date,
    pay: Date,
    ex: Option<Date>,
    base: BaseCoupon,
}
#[derive(Debug, Clone)]
pub struct DatedCatBond {
    bond: DatedFixedBond,
    coupons: Vec<Coupon>,
    cover: CatCover,
    vesting: CatCouponVesting,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatCashKind {
    Coupon,
    Principal,
}
#[derive(Debug, Clone)]
pub struct CatExpectedCash<T: Real = f64> {
    pub kind: CatCashKind,
    pub date: Date,
    pub expected_notional_factor: f64,
    /// Absent only if a floating coupon is fully extinguished. No fixing is needed then.
    pub unimpaired_cash: Option<T>,
    pub expected_cash: T,
    pub discounted_expectation: T,
}
#[derive(Debug, Clone)]
pub struct DatedCatValue<T: Real = f64> {
    pub measure: CatMeasure,
    pub loss: CatLossSummary,
    /// All PV quantities are denominated in currency on the reporting (NPV) date.
    pub discounted_expectation: T,
    pub coupon_pv: T,
    pub principal_pv: T,
    /// Contractual principal cash haircut on entitled payments, not a loss fraction.
    pub impaired_principal_pv: T,
    /// Parallel unit additive annual spread sensitivity of the *IBOR* coupons, in reporting currency.
    pub ibor_spread_annuity: T,
    pub settlement_value: T,
    /// Per 100 gross remaining contractual face; not per surviving insured face.
    pub dirty_per_100: Option<T>,
    pub payments: Vec<CatExpectedCash<T>>,
}
impl CatIborCoupon {
    fn project<T: Real>(
        &self,
        as_of: Date,
        market: Option<&OvernightMarket<'_, dyn YieldTermStructure<T> + '_>>,
        spread: f64,
    ) -> Result<(T, T), E> {
        let accrual = finite(T::from_f64(self.notional * self.coupon.accrual_fraction()))?;
        let amount = if self.gearing == 0. {
            finite(accrual * spread)?
        } else {
            let market = market.ok_or(E::MissingIbor)?;
            if market.as_of != as_of {
                return Err(E::Terms("different IBOR as-of"));
            }
            self.coupon
                .value(
                    market,
                    self.notional,
                    T::from_f64(self.gearing),
                    T::from_f64(spread),
                )?
                .amount
        };
        Ok((amount, accrual))
    }
}
impl Coupon {
    fn factor(
        &self,
        paths: &risk::LossPaths,
        dates: SwapValuationDates,
        owner: CatEntitlement,
        vesting: CatCouponVesting,
    ) -> Option<f64> {
        let detached = self
            .ex
            .filter(|&d| !matches!(owner, CatEntitlement::HeldSince(h) if h < d));
        dates.entitled_coupon(self.pay, detached).then(|| {
            paths.average(|v| match vesting {
                CatCouponVesting::AtPayment => v.fraction(self.pay),
                CatCouponVesting::AtExOrPayment => v.fraction(self.ex.unwrap_or(self.pay)),
                CatCouponVesting::CalendarDayAccrual => v.accrual(self.start, self.end),
            })
        })
    }
}

impl DatedCatBond {
    pub fn from_fixed(
        bond: &DatedFixedBond,
        cover: CatCover,
        vesting: CatCouponVesting,
    ) -> Result<Self, E> {
        let mat = bond.principal_payments().last().unwrap().payment_date;
        cover.validate(mat)?;
        if matches!(vesting, CatCouponVesting::CalendarDayAccrual)
            && bond
                .fixed_coupons()
                .iter()
                .any(|c| c.accrual_end > c.payment_date)
        {
            return Err(E::Terms("accrual notional not vested by payment"));
        }
        let coupons = bond
            .fixed_coupons()
            .iter()
            .zip(bond.cashflows().iter().filter(|f| f.coupon.is_some()))
            .map(|(c, f)| Coupon {
                start: c.accrual_start,
                end: c.accrual_end,
                pay: c.payment_date,
                ex: c.ex_coupon_date,
                base: BaseCoupon::Fixed(f.amount),
            })
            .collect();
        Ok(Self {
            bond: bond.clone(),
            coupons,
            cover,
            vesting,
        })
    }
    pub fn from_ibor(
        issue: Date,
        legs: Vec<CatIborCoupon>,
        principal: Vec<DatedPrincipal>,
        cover: CatCover,
        vesting: CatCouponVesting,
    ) -> Result<Self, E> {
        let bond = DatedFixedBond::try_new(issue, vec![], principal)?;
        let mat = bond.principal_payments().last().unwrap().payment_date;
        cover.validate(mat)?;
        if legs.windows(2).any(|p| {
            p[0].coupon.payment_date() > p[1].coupon.payment_date()
                || p[0].coupon.index() != p[1].coupon.index()
        }) {
            return Err(E::Terms("ordered, single-index IBOR leg required"));
        }
        let mut coupons = vec![];
        for leg in legs {
            let c = &leg.coupon;
            let pay = c.payment_date();
            if !leg.notional.is_finite()
                || leg.notional <= 0.
                || !leg.gearing.is_finite()
                || !leg.spread.is_finite()
                || pay <= issue
                || pay > mat
                || c.accrual_end() > pay
            {
                return Err(E::Terms("invalid IBOR cat coupon"));
            }
            coupons.push(Coupon {
                start: c.accrual_start(),
                end: c.accrual_end(),
                pay,
                ex: c.ex_coupon_date(),
                base: BaseCoupon::Ibor(Box::new(leg)),
            });
        }
        Ok(Self {
            bond,
            coupons,
            cover,
            vesting,
        })
    }
    fn checked_paths(
        &self,
        book: &CatScenarioBook,
        dates: SwapValuationDates,
        owner: CatEntitlement,
        reference: Date,
    ) -> Result<risk::LossPaths, E> {
        let a = book.as_of();
        let mat = self.bond.principal_payments().last().unwrap().payment_date;
        if !dates.valid(a, reference) {
            return Err(E::Terms("invalid valuation dates"));
        }
        if dates.settlement < mat {
            self.bond.outstanding_face(dates.settlement)?;
        }
        if let CatEntitlement::HeldSince(h) = owner {
            if h > a {
                return Err(E::Terms("future acquisition date"));
            }
            self.bond.outstanding_face(h)?;
        }
        Ok(book.paths(self.cover))
    }
    /// The settlement *cash cutoff* changes entitlements, never the original catastrophe window.
    /// Supplied severity is known for each historical occurrence, including any pending recognition.
    /// Same deterministic rate projections/discount curves in all paths (no joint rate/peril model).
    pub fn value<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        book: &CatScenarioBook,
        dates: SwapValuationDates,
        owner: CatEntitlement,
        discount: &D,
        clock: &DayCounter,
        ibor: Option<&OvernightMarket<'_, dyn YieldTermStructure<T> + '_>>,
    ) -> Result<DatedCatValue<T>, E> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let a = book.as_of();
            let paths = self.checked_paths(book, dates, owner, discount.reference_date())?;
            let mat = self.bond.principal_payments().last().unwrap().payment_date;
            let loss = paths.summary(a, mat);
            let mut out = DatedCatValue {
                measure: book.measure(),
                loss,
                discounted_expectation: T::zero(),
                coupon_pv: T::zero(),
                principal_pv: T::zero(),
                impaired_principal_pv: T::zero(),
                ibor_spread_annuity: T::zero(),
                settlement_value: T::zero(),
                dirty_per_100: None,
                payments: vec![],
            };
            let mut curve = None;
            let mut factor = |date| {
                if curve.is_none() {
                    curve = Some(CashflowDiscount::new(discount, clock, dates.npv_date)?);
                }
                curve.as_ref().unwrap().at(date)
            };
            for c in &self.coupons {
                let Some(p) = c.factor(&paths, dates, owner, self.vesting) else {
                    continue;
                };
                let gross = match &c.base {
                    BaseCoupon::Fixed(x) => Some(T::from_f64(*x)),
                    BaseCoupon::Ibor(_) if p == 0. => None,
                    BaseCoupon::Ibor(x) => {
                        let (amount, accrual) = x.project(a, ibor, x.spread)?;
                        out.ibor_spread_annuity += accrual * p * factor(c.pay)?;
                        Some(amount)
                    }
                };
                let cash = finite(gross.unwrap_or(T::zero()) * p)?;
                let pv = if p == 0. {
                    T::zero()
                } else {
                    finite(cash * factor(c.pay)?)?
                };
                out.coupon_pv += pv;
                out.payments.push(CatExpectedCash {
                    kind: CatCashKind::Coupon,
                    date: c.pay,
                    expected_notional_factor: p,
                    unimpaired_cash: gross,
                    expected_cash: cash,
                    discounted_expectation: pv,
                });
            }
            let mut gross_face = 0.;
            for pr in self
                .bond
                .principal_payments()
                .iter()
                .filter(|p| dates.entitled(p.payment_date))
            {
                let p = paths.average(|v| v.fraction(pr.payment_date));
                let l = paths.average(|v| v.loss(pr.payment_date));
                let df = factor(pr.payment_date)?;
                let cash = finite(T::from_f64(pr.amount * p))?;
                let pv = finite(df * cash)?;
                out.principal_pv += pv;
                out.impaired_principal_pv += df * (pr.amount * l);
                gross_face += pr.face_repaid;
                out.payments.push(CatExpectedCash {
                    kind: CatCashKind::Principal,
                    date: pr.payment_date,
                    expected_notional_factor: p,
                    unimpaired_cash: Some(T::from_f64(pr.amount)),
                    expected_cash: cash,
                    discounted_expectation: pv,
                });
            }
            out.payments.sort_by_key(|row| row.date); // coupon before principal on a common date
            finite(out.ibor_spread_annuity)?;
            finite(out.impaired_principal_pv)?;
            out.discounted_expectation = finite(out.coupon_pv + out.principal_pv)?;
            if !out.payments.is_empty() {
                out.settlement_value =
                    finite(out.discounted_expectation / factor(dates.settlement)?)?;
            }
            if gross_face > 0. {
                out.dirty_per_100 =
                    Some(finite((out.settlement_value / finite(gross_face)?) * 100.)?);
            }
            Ok(out)
        })
    }
}
