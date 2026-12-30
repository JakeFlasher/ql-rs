//! Dated bullet and amortizing floating-rate bonds over [`IborCoupon`] and [`OvernightCoupon`] legs
//! (`ql/instruments/bonds/floatingratebond.cpp`, `ql/instruments/bonds/amortizingfloatingratebond.cpp`).

use crate::overnight_coupon::scaled_cash;
use crate::{
    CashflowAnalyticsError, DatedBondPrice, DatedPrincipal, IborCoupon, IborCouponConvention,
    IborCouponError, IndexMarket, OvernightConvention, OvernightCoupon, OvernightCouponError,
    YieldCashflow, YieldCouponDates, cashflows_npv_with_z_spread, solve_z_spread,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, RateIndex, RateIndexError,
    SwapValuationDates, YieldTermStructure,
};
use ql_math::scaled_math::mul_ratio;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum DatedFloatingBondError {
    #[error("invalid floating bond coupon, schedule, or redemption dates")]
    InvalidDates,
    #[error("invalid floating bond notional, gearing, spread, or redemption")]
    InvalidTerms,
    #[error("floating bond is not tradable at settlement")]
    NotTradable,
    #[error("non-finite floating bond price, accrued interest, or cash amount")]
    NonFinite,
    #[error("discount margin inversion requires a positive dirty price and valid cashflows")]
    InvalidMarginTarget,
    #[error("no finite unique discount margin or requested accuracy not attained")]
    NoDiscountMargin,
    #[error(transparent)]
    Ibor(#[from] IborCouponError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Analytics(#[from] CashflowAnalyticsError),
}

#[derive(Clone, Debug, PartialEq)]
pub enum FloatingBondCouponKind {
    Ibor(IborCoupon),
    Overnight(OvernightCoupon),
}

impl FloatingBondCouponKind {
    pub fn accrual_start(&self) -> Date {
        match self {
            Self::Ibor(c) => c.accrual_start(),
            Self::Overnight(c) => c.accrual_start(),
        }
    }
    pub fn accrual_end(&self) -> Date {
        match self {
            Self::Ibor(c) => c.accrual_end(),
            Self::Overnight(c) => c.accrual_end(),
        }
    }
    pub fn payment_date(&self) -> Date {
        match self {
            Self::Ibor(c) => c.payment_date(),
            Self::Overnight(c) => c.payment_date(),
        }
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        match self {
            Self::Ibor(c) => c.ex_coupon_date(),
            Self::Overnight(c) => c.ex_coupon_date(),
        }
    }
    pub fn accrual_fraction(&self) -> f64 {
        match self {
            Self::Ibor(c) => c.accrual_fraction(),
            Self::Overnight(c) => c.accrual_fraction(),
        }
    }
    pub fn index(&self) -> &RateIndex {
        match self {
            Self::Ibor(c) => c.index(),
            Self::Overnight(c) => c.index(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFloatingBondCoupon {
    pub coupon: FloatingBondCouponKind,
    pub notional: f64,
    pub gearing: f64,
    pub spread: f64,
}

impl DatedFloatingBondCoupon {
    pub fn payment_date(&self) -> Date {
        self.coupon.payment_date()
    }
    pub fn accrual_start(&self) -> Date {
        self.coupon.accrual_start()
    }
    pub fn accrual_end(&self) -> Date {
        self.coupon.accrual_end()
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        self.coupon.ex_coupon_date()
    }

    pub fn amount<T: Real, F: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.coupon.index() != market.history.index() {
                return Err(RateIndexError::WrongHistory.into());
            }
            let g = T::from_f64(self.gearing);
            let s = T::from_f64(self.spread);
            let cash = match &self.coupon {
                FloatingBondCouponKind::Ibor(c) => {
                    if self.gearing == 0.0 {
                        scaled_cash(s, c.accrual_fraction(), self.notional)
                    } else {
                        c.value(market, self.notional, g, s)?.amount
                    }
                }
                FloatingBondCouponKind::Overnight(c) => {
                    c.cash_amount(market, self.notional, g, s)?
                }
            };
            cash.all_lanes_finite()
                .then_some(cash)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }

    pub fn accrued_amount<T: Real, F: YieldTermStructure<T> + ?Sized>(
        &self,
        date: Date,
        market: &IndexMarket<'_, F>,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.coupon.index() != market.history.index() {
                return Err(RateIndexError::WrongHistory.into());
            }
            let g = T::from_f64(self.gearing);
            let s = T::from_f64(self.spread);
            let acc = match &self.coupon {
                FloatingBondCouponKind::Ibor(c) => {
                    if self.gearing == 0.0 {
                        let fraction = c.signed_accrual_fraction(date)?.unwrap_or(0.);
                        scaled_cash(s, fraction, self.notional)
                    } else {
                        c.accrued_amount(date, market, self.notional, g, s)?
                    }
                }
                FloatingBondCouponKind::Overnight(c) => {
                    c.accrued_amount(date, market, self.notional, g, s)?
                }
            };
            acc.all_lanes_finite()
                .then_some(acc)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }
}

/// Payment adjustment, lag, ex-coupon offset, and redemption schedule for floating-rate bonds.
#[derive(Clone, Copy, Debug)]
pub struct FloatingBondPayments<'a> {
    pub calendar: &'a BitsetCalendar,
    pub convention: BusinessDayConvention,
    pub payment_lag_days: u32,
    pub ex_coupon_days: Option<(&'a BitsetCalendar, u32)>,
    /// Per-redemption prices per 100 repaid face (`&[100.0]` or `&[]` for par redemptions).
    pub redemptions_per_100: &'a [f64],
}

impl<'a> FloatingBondPayments<'a> {
    pub fn par(calendar: &'a BitsetCalendar, convention: BusinessDayConvention) -> Self {
        Self {
            calendar,
            convention,
            payment_lag_days: 0,
            ex_coupon_days: None,
            redemptions_per_100: &[100.0],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedFloatingBondValuation<T: Real = f64> {
    /// PV at the discount origin of income still owned at the later of that date and market as-of.
    pub currency_npv: T,
    /// Present value on `settlement` of settlement-entitled cashflows (`QuantLib::Bond::settlementValue()`).
    pub settlement_value: T,
    /// Accrued interest in currency units at `settlement`.
    pub accrued_amount: T,
    /// Accrued interest per 100 remaining face at `settlement` (`QuantLib::Bond::accruedAmount()`).
    pub accrued_per_100: T,
    /// Dirty price per 100 remaining face at `settlement`.
    pub dirty_per_100: T,
    /// Clean price per 100 remaining face at `settlement`.
    pub clean_per_100: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFloatingRateBond {
    issue_date: Date,
    coupons: Vec<DatedFloatingBondCoupon>,
    principal: Vec<DatedPrincipal>,
    all_payment_dates: Vec<Date>,
}

fn expand_param(
    slice: &[f64],
    n: usize,
    default_val: f64,
) -> Result<Vec<f64>, DatedFloatingBondError> {
    if slice.len() > n || slice.iter().any(|x| !x.is_finite()) {
        return Err(DatedFloatingBondError::InvalidTerms);
    }
    if slice.is_empty() {
        return Ok(vec![default_val; n]);
    }
    let last = *slice.last().unwrap();
    Ok((0..n)
        .map(|i| slice.get(i).copied().unwrap_or(last))
        .collect())
}

fn resolve_amortizing_principal(
    notionals: &[f64],
    payment_dates: &[Date],
    redemptions_per_100: &[f64],
) -> Result<Vec<DatedPrincipal>, DatedFloatingBondError> {
    let n = notionals.len();
    if n == 0 || payment_dates.len() != n {
        return Err(DatedFloatingBondError::InvalidTerms);
    }
    if notionals.iter().any(|&x| !x.is_finite() || x <= 0.0)
        || notionals.windows(2).any(|w| w[0] < w[1])
        || redemptions_per_100
            .iter()
            .any(|&r| !r.is_finite() || r < 0.0)
    {
        return Err(DatedFloatingBondError::InvalidTerms);
    }
    let mut step_faces = Vec::new();
    for i in 0..n - 1 {
        let repaid = notionals[i] - notionals[i + 1];
        if repaid > 0.0 {
            step_faces.push((payment_dates[i], repaid));
        }
    }
    step_faces.push((payment_dates[n - 1], notionals[n - 1]));
    if redemptions_per_100.len() > step_faces.len() {
        return Err(DatedFloatingBondError::InvalidTerms);
    }
    let mut out = Vec::with_capacity(step_faces.len());
    for (idx, &(payment_date, face_repaid)) in step_faces.iter().enumerate() {
        let r = redemptions_per_100
            .get(idx)
            .copied()
            .or_else(|| redemptions_per_100.last().copied())
            .unwrap_or(100.0);
        let amount = mul_ratio(face_repaid, r, 100.);
        if !amount.is_finite() {
            return Err(DatedFloatingBondError::NonFinite);
        }
        out.push(DatedPrincipal {
            payment_date,
            face_repaid,
            amount,
        });
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum ScheduleCouponKind {
    Ibor(IborCouponConvention),
    Overnight(OvernightConvention),
}

fn per_100<T: Real>(value: T, face: f64) -> T {
    mul_ratio(value, T::from_f64(100.), T::from_f64(face))
}

impl DatedFloatingRateBond {
    /// Construct a floating-rate bond from explicit coupons and principal repayments.
    pub fn try_new(
        issue_date: Date,
        coupons: Vec<DatedFloatingBondCoupon>,
        principal: Vec<DatedPrincipal>,
    ) -> Result<Self, DatedFloatingBondError> {
        let final_date = principal
            .last()
            .ok_or(DatedFloatingBondError::InvalidTerms)?
            .payment_date;
        if coupons.is_empty()
            || principal
                .windows(2)
                .any(|p| p[0].payment_date > p[1].payment_date)
            || coupons
                .windows(2)
                .any(|c| c[0].payment_date() > c[1].payment_date())
        {
            return Err(DatedFloatingBondError::InvalidDates);
        }
        let first_index = coupons[0].coupon.index();
        for c in &coupons {
            if c.accrual_start() >= c.accrual_end()
                || c.accrual_start() > c.payment_date()
                || c.payment_date() <= issue_date
                || c.payment_date() > final_date
                || c.ex_coupon_date().is_some_and(|d| d > c.payment_date())
            {
                return Err(DatedFloatingBondError::InvalidDates);
            }
            if !c.notional.is_finite()
                || c.notional <= 0.0
                || !c.gearing.is_finite()
                || !c.spread.is_finite()
                || c.coupon.index() != first_index
            {
                return Err(DatedFloatingBondError::InvalidTerms);
            }
        }
        for p in &principal {
            if p.payment_date <= issue_date {
                return Err(DatedFloatingBondError::InvalidDates);
            }
            if !p.face_repaid.is_finite()
                || p.face_repaid <= 0.0
                || !p.amount.is_finite()
                || p.amount < 0.0
            {
                return Err(DatedFloatingBondError::InvalidTerms);
            }
        }
        let total_face: f64 = principal.iter().map(|p| p.face_repaid).sum();
        if !total_face.is_finite() || total_face <= 0.0 {
            return Err(DatedFloatingBondError::NonFinite);
        }
        let mut all_payment_dates: Vec<Date> = coupons
            .iter()
            .map(|c| c.payment_date())
            .chain(principal.iter().map(|p| p.payment_date))
            .collect();
        all_payment_dates.sort();
        all_payment_dates.dedup();
        Ok(Self {
            issue_date,
            coupons,
            principal,
            all_payment_dates,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn from_schedule_kind(
        issue_date: Option<Date>,
        schedule: &Schedule,
        tenor: Period,
        index: Arc<RateIndex>,
        payment_dc: DayCounter,
        notionals: &[f64],
        gearings: &[f64],
        spreads: &[f64],
        kind: ScheduleCouponKind,
        pay: FloatingBondPayments<'_>,
    ) -> Result<Self, DatedFloatingBondError> {
        let dates = schedule.dates();
        if dates.len() < 2 || notionals.is_empty() {
            return Err(DatedFloatingBondError::InvalidTerms);
        }
        let n = dates.len() - 1;
        let issue = issue_date.unwrap_or(dates[0]);
        if issue > dates[0] {
            return Err(DatedFloatingBondError::InvalidDates);
        }
        let expanded_notionals = expand_param(notionals, n, 0.0)?;
        let expanded_gearings = expand_param(gearings, n, 1.0)?;
        let expanded_spreads = expand_param(spreads, n, 0.0)?;
        let refs = crate::dated_swap_helper::funding_references(
            schedule,
            tenor,
            matches!(kind, ScheduleCouponKind::Overnight(_)),
            pay.convention,
        )?;
        let lag = i32::try_from(pay.payment_lag_days)
            .map_err(|_| DatedFloatingBondError::InvalidDates)?;

        let mut coupons = Vec::with_capacity(n);
        let mut payment_dates = Vec::with_capacity(n);
        for (i, w) in dates.windows(2).enumerate() {
            let payment_date =
                pay.calendar
                    .try_advance(w[1], Period::Days(lag), pay.convention, false)?;
            let mut coupon = match kind {
                ScheduleCouponKind::Ibor(conv) => {
                    FloatingBondCouponKind::Ibor(IborCoupon::resolve(
                        Arc::clone(&index),
                        w[0],
                        w[1],
                        payment_date,
                        payment_dc.clone(),
                        Some(refs[i]),
                        conv,
                    )?)
                }
                ScheduleCouponKind::Overnight(conv) => {
                    FloatingBondCouponKind::Overnight(OvernightCoupon::resolve_with_periods(
                        Arc::clone(&index),
                        w[0],
                        w[1],
                        payment_date,
                        payment_dc.clone(),
                        conv,
                        Some(refs[i]),
                        None,
                    )?)
                }
            };
            if let Some((ex_cal, ex_days)) = pay.ex_coupon_days
                && ex_days > 0
            {
                let ex_lag =
                    i32::try_from(ex_days).map_err(|_| DatedFloatingBondError::InvalidDates)?;
                let ex_date = ex_cal.try_advance(
                    payment_date,
                    Period::Days(-ex_lag),
                    BusinessDayConvention::Preceding,
                    false,
                )?;
                coupon = match coupon {
                    FloatingBondCouponKind::Ibor(c) => {
                        FloatingBondCouponKind::Ibor(c.with_ex_coupon_date(ex_date)?)
                    }
                    FloatingBondCouponKind::Overnight(c) => {
                        FloatingBondCouponKind::Overnight(c.with_ex_coupon_date(ex_date)?)
                    }
                };
            }
            payment_dates.push(payment_date);
            coupons.push(DatedFloatingBondCoupon {
                coupon,
                notional: expanded_notionals[i],
                gearing: expanded_gearings[i],
                spread: expanded_spreads[i],
            });
        }
        let principal = resolve_amortizing_principal(
            &expanded_notionals,
            &payment_dates,
            pay.redemptions_per_100,
        )?;
        Self::try_new(issue, coupons, principal)
    }

    /// Build a bullet or amortizing IBOR floating-rate bond from an accrual schedule.
    #[allow(clippy::too_many_arguments)]
    pub fn from_ibor_schedule(
        issue_date: Option<Date>,
        schedule: &Schedule,
        tenor: Period,
        index: Arc<RateIndex>,
        payment_dc: DayCounter,
        notionals: &[f64],
        gearings: &[f64],
        spreads: &[f64],
        coupon_convention: IborCouponConvention,
        pay: FloatingBondPayments<'_>,
    ) -> Result<Self, DatedFloatingBondError> {
        Self::from_schedule_kind(
            issue_date,
            schedule,
            tenor,
            index,
            payment_dc,
            notionals,
            gearings,
            spreads,
            ScheduleCouponKind::Ibor(coupon_convention),
            pay,
        )
    }

    /// Build a bullet or amortizing overnight-indexed floating-rate bond from an accrual schedule.
    #[allow(clippy::too_many_arguments)]
    pub fn from_overnight_schedule(
        issue_date: Option<Date>,
        schedule: &Schedule,
        tenor: Period,
        index: Arc<RateIndex>,
        payment_dc: DayCounter,
        notionals: &[f64],
        gearings: &[f64],
        spreads: &[f64],
        overnight_convention: OvernightConvention,
        pay: FloatingBondPayments<'_>,
    ) -> Result<Self, DatedFloatingBondError> {
        Self::from_schedule_kind(
            issue_date,
            schedule,
            tenor,
            index,
            payment_dc,
            notionals,
            gearings,
            spreads,
            ScheduleCouponKind::Overnight(overnight_convention),
            pay,
        )
    }

    pub fn issue_date(&self) -> Date {
        self.issue_date
    }
    pub fn maturity_date(&self) -> Date {
        self.principal
            .last()
            .expect("non-empty principal")
            .payment_date
    }
    pub fn coupons(&self) -> &[DatedFloatingBondCoupon] {
        &self.coupons
    }
    pub fn principal_payments(&self) -> &[DatedPrincipal] {
        &self.principal
    }
    pub fn index(&self) -> &RateIndex {
        self.coupons[0].coupon.index()
    }

    pub fn outstanding_face(&self, settlement: Date) -> Result<f64, DatedFloatingBondError> {
        let i = self
            .principal
            .partition_point(|p| p.payment_date <= settlement);
        if settlement < self.issue_date || i == self.principal.len() {
            return Err(DatedFloatingBondError::NotTradable);
        }
        let face: f64 = self.principal[i..].iter().map(|p| p.face_repaid).sum();
        face.is_finite()
            .then_some(face)
            .ok_or(DatedFloatingBondError::NonFinite)
    }

    /// Accrued interest in currency units at `settlement` (`QuantLib::CashFlows::accruedAmount`).
    pub fn accrued_amount<T: Real, F: YieldTermStructure<T> + ?Sized>(
        &self,
        settlement: Date,
        market: &IndexMarket<'_, F>,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let _ = self.outstanding_face(settlement)?;
            let idx = self.all_payment_dates.partition_point(|&d| d <= settlement);
            let Some(&next_pay) = self.all_payment_dates.get(idx) else {
                return Ok(T::zero());
            };
            let first = self
                .coupons
                .partition_point(|c| c.payment_date() < next_pay);
            let mut total = T::zero();
            for c in self.coupons[first..]
                .iter()
                .take_while(|c| c.payment_date() == next_pay)
            {
                if settlement > c.accrual_start() {
                    total += c.accrued_amount(settlement, market)?;
                }
            }
            total
                .all_lanes_finite()
                .then_some(total)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }

    /// Accrued interest per 100 remaining face at `settlement` (`QuantLib::Bond::accruedAmount`).
    pub fn accrued_per_100<T: Real, F: YieldTermStructure<T> + ?Sized>(
        &self,
        settlement: Date,
        market: &IndexMarket<'_, F>,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let face = self.outstanding_face(settlement)?;
            let amt = self.accrued_amount(settlement, market)?;
            let per_100 = per_100(amt, face);
            per_100
                .all_lanes_finite()
                .then_some(per_100)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }

    /// Materialize entitled coupon and principal cashflows in payment-date order
    /// (coupons precede principal on shared payment dates).
    fn entitled_yield_flows<T: Real, F: YieldTermStructure<T> + ?Sized>(
        &self,
        dates: SwapValuationDates,
        market: &IndexMarket<'_, F>,
    ) -> Result<Vec<YieldCashflow<T>>, DatedFloatingBondError> {
        let mut flows = Vec::with_capacity(self.coupons.len() + self.principal.len());
        let mut c_idx = 0;
        let mut p_idx = 0;
        while c_idx < self.coupons.len() || p_idx < self.principal.len() {
            let take_coupon = match (self.coupons.get(c_idx), self.principal.get(p_idx)) {
                (Some(c), Some(p)) => c.payment_date() <= p.payment_date,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if take_coupon {
                let c = &self.coupons[c_idx];
                c_idx += 1;
                if dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
                    flows.push(YieldCashflow {
                        payment_date: c.payment_date(),
                        amount: c.amount(market)?,
                        coupon: Some(YieldCouponDates {
                            accrual_start: c.accrual_start(),
                            reference_start: c.accrual_start(),
                            reference_end: c.accrual_end(),
                            ex_coupon_date: c.ex_coupon_date(),
                        }),
                    });
                }
            } else {
                let p = &self.principal[p_idx];
                p_idx += 1;
                if dates.entitled(p.payment_date) {
                    flows.push(YieldCashflow {
                        payment_date: p.payment_date,
                        amount: T::from_f64(p.amount),
                        coupon: None,
                    });
                }
            }
        }
        Ok(flows)
    }

    // Express both sides of the spread equation in price points.
    fn margin_flows<T: Real, F: YieldTermStructure<T> + ?Sized>(
        &self,
        dates: SwapValuationDates,
        market: &IndexMarket<'_, F>,
        face: f64,
    ) -> Result<Vec<YieldCashflow<T>>, DatedFloatingBondError> {
        let mut flows = self.entitled_yield_flows(dates, market)?;
        for flow in &mut flows {
            flow.amount = per_100(flow.amount, face);
        }
        Ok(flows)
    }

    /// Present value on `dates.npv_date` using `dates.settlement` for cashflow entitlement.
    pub fn npv<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        dates: SwapValuationDates,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(DatedFloatingBondError::InvalidDates);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let flows = self.entitled_yield_flows(dates, market)?;
            let mut total = T::zero();
            for flow in &flows {
                total += flow.amount * disc.at(flow.payment_date)?;
            }
            total
                .all_lanes_finite()
                .then_some(total)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }

    /// Settlement value in currency units on `settlement` (`QuantLib::Bond::settlementValue`).
    pub fn settlement_value<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        settlement: Date,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let _ = self.outstanding_face(settlement)?;
            self.npv(
                SwapValuationDates::at(settlement),
                market,
                discount,
                discount_clock,
            )
        })
    }

    /// Dirty price per 100 remaining face on `settlement` (`QuantLib::Bond::dirtyPrice`).
    pub fn dirty_price<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        settlement: Date,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let face = self.outstanding_face(settlement)?;
            let sv = self.settlement_value(settlement, market, discount, discount_clock)?;
            let dirty = per_100(sv, face);
            dirty
                .all_lanes_finite()
                .then_some(dirty)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }

    /// Clean price per 100 remaining face on `settlement` (`QuantLib::Bond::cleanPrice`).
    pub fn clean_price<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        settlement: Date,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let dirty = self.dirty_price(settlement, market, discount, discount_clock)?;
            let acc = self.accrued_per_100(settlement, market)?;
            let clean = dirty - acc;
            clean
                .all_lanes_finite()
                .then_some(clean)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }

    /// Full settlement valuation bundle (`currency_npv`, `settlement_value`, `accrued_amount`,
    /// `accrued_per_100`, `dirty_per_100`, `clean_per_100`).
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        settlement: Date,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<DatedFloatingBondValuation<T>, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let face = self.outstanding_face(settlement)?;
            let settlement_dates = SwapValuationDates::at(settlement);
            if !settlement_dates.valid(market.as_of, discount.reference_date()) {
                return Err(DatedFloatingBondError::InvalidDates);
            }
            let settlement_value = self.npv(settlement_dates, market, discount, discount_clock)?;
            let ref_date = discount.reference_date();
            // On a seasoned curve the discount origin sets the currency
            // units, while the fixing cut-off is the first eligible cash date.
            let currency_npv = if ref_date == settlement {
                settlement_value
            } else {
                self.npv(
                    SwapValuationDates {
                        npv_date: ref_date,
                        ..SwapValuationDates::at(ref_date.max(market.as_of))
                    },
                    market,
                    discount,
                    discount_clock,
                )?
            };
            let accrued_amount = self.accrued_amount(settlement, market)?;
            let accrued_per_100 = per_100(accrued_amount, face);
            let dirty_per_100 = per_100(settlement_value, face);
            let clean_per_100 = dirty_per_100 - accrued_per_100;
            if ![
                currency_npv,
                settlement_value,
                accrued_amount,
                accrued_per_100,
                dirty_per_100,
                clean_per_100,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            {
                return Err(DatedFloatingBondError::NonFinite);
            }
            Ok(DatedFloatingBondValuation {
                currency_npv,
                settlement_value,
                accrued_amount,
                accrued_per_100,
                dirty_per_100,
                clean_per_100,
            })
        })
    }

    /// Dirty price per 100 remaining face on `settlement` with a constant discount margin `dm`
    /// added over `discount` (holding index projection on `market.forward`).
    pub fn dirty_price_with_discount_margin<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        settlement: Date,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dm: T,
        compounding: Compounding,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let face = self.outstanding_face(settlement)?;
            let dates = SwapValuationDates::at(settlement);
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(DatedFloatingBondError::InvalidDates);
            }
            let flows = self.margin_flows(dates, market, face)?;
            let dirty = cashflows_npv_with_z_spread(
                &flows,
                discount,
                discount_clock,
                dm,
                compounding,
                dates,
            )?;
            dirty
                .all_lanes_finite()
                .then_some(dirty)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }

    /// Clean price per 100 remaining face on `settlement` with a constant discount margin `dm`
    /// added over `discount`.
    pub fn clean_price_with_discount_margin<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        settlement: Date,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dm: T,
        compounding: Compounding,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let dirty = self.dirty_price_with_discount_margin(
                settlement,
                market,
                discount,
                discount_clock,
                dm,
                compounding,
            )?;
            let acc = self.accrued_per_100(settlement, market)?;
            let clean = dirty - acc;
            clean
                .all_lanes_finite()
                .then_some(clean)
                .ok_or(DatedFloatingBondError::NonFinite)
        })
    }

    /// Solve for the constant additive spread (`discount_margin`) over `discount` (under
    /// `compounding`) that reproduces the target clean or dirty `price` on `settlement`, while
    /// forecasting floating coupons on `market.forward`.
    ///
    /// Propagates exact `Dual` and `Dual2` derivatives wrt `price`, `market.forward`, and `discount`
    /// via the implicit function theorem.
    pub fn discount_margin<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        settlement: Date,
        price: DatedBondPrice<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        compounding: Compounding,
    ) -> Result<T, DatedFloatingBondError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let face = self.outstanding_face(settlement)?;
            let dates = SwapValuationDates::at(settlement);
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(DatedFloatingBondError::InvalidDates);
            }
            let dirty = match price {
                DatedBondPrice::Clean(p) => p + self.accrued_per_100(settlement, market)?,
                DatedBondPrice::Dirty(p) => p,
            };
            if !dirty.all_lanes_finite() {
                return Err(DatedFloatingBondError::NonFinite);
            }
            if dirty.val() <= 0.0 {
                return Err(DatedFloatingBondError::InvalidMarginTarget);
            }
            let flows = self.margin_flows(dates, market, face)?;
            solve_z_spread(&flows, dirty, discount, discount_clock, compounding, dates).map_err(
                |e| match e {
                    CashflowAnalyticsError::InvalidTarget => {
                        DatedFloatingBondError::InvalidMarginTarget
                    }
                    CashflowAnalyticsError::NoZSpread => DatedFloatingBondError::NoDiscountMargin,
                    CashflowAnalyticsError::InvalidDates => DatedFloatingBondError::InvalidDates,
                    CashflowAnalyticsError::NonFinite => DatedFloatingBondError::NonFinite,
                    other => DatedFloatingBondError::Analytics(other),
                },
            )
        })
    }
}

mod income_source;
