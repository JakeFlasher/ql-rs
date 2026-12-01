//! Dated equity index, equity cashflows, equity total-return swaps, and perpetual futures
//! (`ql/indexes/equityindex.cpp`, `ql/cashflows/equitycashflow.cpp`,
//! `ql/instruments/equitytotalreturnswap.cpp`, `ql/instruments/perpetualfutures.cpp`,
//! `ql/pricingengines/futures/discountingperpetualfuturesengine.cpp`).

use crate::{
    BondForwardSide, IborCoupon, IborCouponConvention, IborCouponError, IndexMarket,
    OvernightConvention, OvernightCoupon, OvernightCouponError, SwapPayment, SwapType,
    SwapValuationDates,
};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, DatedCashflowError, RateIndex, YieldTermStructure};
use ql_math::{Interpolator1D, LinearInterpolator, NaturalCubicSpline, quadrature::gauss_legendre};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    Schedule, ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum DatedEquityTrsError {
    #[error("invalid equity index, TRS schedule, or perpetual futures parameters")]
    InvalidTerms,
    #[error("not a valid equity fixing day: {0:?}")]
    InvalidFixingDate(Date),
    #[error("duplicate equity fixing date: {0:?}")]
    DuplicateFixing(Date),
    #[error("equity fixing history belongs to another index")]
    WrongHistory,
    #[error("required historical equity fixing missing on {0:?}")]
    MissingFixing(Date),
    #[error("cannot forecast equity index: missing both spot and historical fixing")]
    MissingSpotAndHistory,
    #[error("interest rate curve required to forecast equity index")]
    MissingInterestCurve,
    #[error("non-finite or non-positive equity level, discount factor, or valuation result")]
    InvalidValue,
    #[error("no finite unique fair funding margin")]
    NoFairMargin,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Ibor(#[from] IborCouponError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
}

impl From<DatedCashflowError> for DatedEquityTrsError {
    fn from(err: DatedCashflowError) -> Self {
        match err {
            DatedCashflowError::Terms => Self::InvalidTerms,
            DatedCashflowError::Value => Self::InvalidValue,
            DatedCashflowError::Calendar(e) => Self::Calendar(e),
        }
    }
}

// ============================================================================
// 1. DatedEquityIndex & EquityFixings
// ============================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EquityReturnType {
    /// Dividends are excluded from the published index level (`QuantLib::EquityIndex::Price`).
    #[default]
    Price,
    /// Dividends are reinvested in the index level (`QuantLib::EquityIndex::TotalReturn`).
    TotalReturn,
    /// Dividends are reinvested and funding cost is deducted (`QuantLib::EquityIndex::ExcessReturn`).
    ExcessReturn,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatedEquityIndex {
    name: String,
    fixing_calendar: Arc<BitsetCalendar>,
    return_type: EquityReturnType,
}

impl DatedEquityIndex {
    pub fn try_new(
        name: impl Into<String>,
        fixing_calendar: Arc<BitsetCalendar>,
        return_type: EquityReturnType,
    ) -> Result<Self, DatedEquityTrsError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        Ok(Self {
            name,
            fixing_calendar,
            return_type,
        })
    }

    pub fn price_index(
        name: impl Into<String>,
        fixing_calendar: Arc<BitsetCalendar>,
    ) -> Result<Self, DatedEquityTrsError> {
        Self::try_new(name, fixing_calendar, EquityReturnType::Price)
    }

    pub fn total_return_index(
        name: impl Into<String>,
        fixing_calendar: Arc<BitsetCalendar>,
    ) -> Result<Self, DatedEquityTrsError> {
        Self::try_new(name, fixing_calendar, EquityReturnType::TotalReturn)
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn fixing_calendar(&self) -> &BitsetCalendar {
        &self.fixing_calendar
    }
    pub fn return_type(&self) -> EquityReturnType {
        self.return_type
    }
    pub fn is_valid_fixing_date(&self, date: Date) -> bool {
        self.fixing_calendar.is_business_day(date)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EquityFixings {
    index: DatedEquityIndex,
    data: Vec<(Date, f64)>,
}

impl EquityFixings {
    pub fn empty(index: &DatedEquityIndex) -> Self {
        Self {
            index: index.clone(),
            data: Vec::new(),
        }
    }

    pub fn try_new(
        index: &DatedEquityIndex,
        mut observations: Vec<(Date, f64)>,
    ) -> Result<Self, DatedEquityTrsError> {
        for &(d, x) in &observations {
            if !index.is_valid_fixing_date(d) {
                return Err(DatedEquityTrsError::InvalidFixingDate(d));
            }
            if !x.is_finite() || x <= 0.0 {
                return Err(DatedEquityTrsError::InvalidValue);
            }
        }
        observations.sort_by_key(|p| p.0);
        if let Some(w) = observations.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(DatedEquityTrsError::DuplicateFixing(w[0].0));
        }
        Ok(Self {
            index: index.clone(),
            data: observations,
        })
    }

    pub fn index(&self) -> &DatedEquityIndex {
        &self.index
    }

    pub fn get(&self, date: Date) -> Option<f64> {
        self.data
            .binary_search_by_key(&date, |&(d, _)| d)
            .ok()
            .map(|i| self.data[i].1)
    }
}

pub struct EquityIndexMarket<'a, T: Real = f64> {
    pub as_of: Date,
    pub spot: Option<T>,
    pub history: &'a EquityFixings,
    pub forecast_todays_fixing: bool,
    pub interest: Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
    pub dividend: Option<(&'a dyn YieldTermStructure<T>, &'a DayCounter)>,
    /// Optional ex-dividend cash amounts `(ex_date, cash_per_index_unit)`.
    pub discrete_dividends: &'a [(Date, T)],
}

#[inline]
fn relative_df<T: Real>(
    curve: &dyn YieldTermStructure<T>,
    clock: &DayCounter,
    from: Date,
    to: Date,
) -> Result<T, DatedEquityTrsError> {
    let ref_date = curve.reference_date();
    if from < ref_date || to < from {
        return Err(DatedEquityTrsError::InvalidTerms);
    }
    if from == to {
        return Ok(T::one());
    }
    let t0 = clock.year_fraction(ref_date, from, None, None);
    let t1 = clock.year_fraction(ref_date, to, None, None);
    if !t0.is_finite() || !t1.is_finite() || t0 < 0.0 || t1 < t0 {
        return Err(DatedEquityTrsError::InvalidTerms);
    }
    let d0 = if t0 == 0.0 {
        T::one()
    } else {
        curve.discount_factor(t0)
    };
    let d1 = if t1 == 0.0 {
        T::one()
    } else {
        curve.discount_factor(t1)
    };
    if !d0.all_lanes_finite() || !d1.all_lanes_finite() || d0.val() <= 0.0 || d1.val() <= 0.0 {
        return Err(DatedEquityTrsError::InvalidValue);
    }
    let ratio = d1 / d0;
    (ratio.all_lanes_finite() && ratio.val() > 0.0)
        .then_some(ratio)
        .ok_or(DatedEquityTrsError::InvalidValue)
}

impl DatedEquityIndex {
    fn validate_market<T: Real>(
        &self,
        market: &EquityIndexMarket<'_, T>,
    ) -> Result<(), DatedEquityTrsError> {
        if self != market.history.index() {
            return Err(DatedEquityTrsError::WrongHistory);
        }
        for &(_, div) in market.discrete_dividends {
            if !div.all_lanes_finite() || div.val() < 0.0 {
                return Err(DatedEquityTrsError::InvalidValue);
            }
        }
        Ok(())
    }

    fn resolve_spot<T: Real>(
        &self,
        market: &EquityIndexMarket<'_, T>,
    ) -> Result<T, DatedEquityTrsError> {
        if let Some(s) = market.spot {
            if !s.all_lanes_finite() || s.val() <= 0.0 {
                return Err(DatedEquityTrsError::InvalidValue);
            }
            return Ok(s);
        }
        let last_fixing_date = self
            .fixing_calendar
            .try_adjust(market.as_of, BusinessDayConvention::Preceding)?;
        if let Some(h) = market.history.get(last_fixing_date) {
            return Ok(T::from_f64(h));
        }
        Err(DatedEquityTrsError::MissingSpotAndHistory)
    }

    /// Project a future (or today's) index fixing (`ql/indexes/equityindex.cpp`).
    pub fn forecast_fixing<T: Real>(
        &self,
        fixing_date: Date,
        market: &EquityIndexMarket<'_, T>,
    ) -> Result<T, DatedEquityTrsError> {
        self.validate_market(market)?;
        if !self.is_valid_fixing_date(fixing_date) {
            return Err(DatedEquityTrsError::InvalidFixingDate(fixing_date));
        }
        if fixing_date < market.as_of {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        let spot = self.resolve_spot(market)?;
        self.project_forward_from(spot, market.as_of, fixing_date, market, 0.0)
    }

    fn project_forward_from<T: Real>(
        &self,
        start_level: T,
        start_date: Date,
        fixing_date: Date,
        market: &EquityIndexMarket<'_, T>,
        dividend_pass_through: f64,
    ) -> Result<T, DatedEquityTrsError> {
        if fixing_date == start_date {
            return Ok(start_level);
        }
        match self.return_type {
            EquityReturnType::ExcessReturn => Ok(start_level),
            EquityReturnType::TotalReturn => {
                let (r_curve, r_dc) = market
                    .interest
                    .ok_or(DatedEquityTrsError::MissingInterestCurve)?;
                let p_r = relative_df(r_curve, r_dc, start_date, fixing_date)?;
                let fwd = start_level / p_r;
                (fwd.all_lanes_finite() && fwd.val() > 0.0)
                    .then_some(fwd)
                    .ok_or(DatedEquityTrsError::InvalidValue)
            }
            EquityReturnType::Price => {
                let (r_curve, r_dc) = market
                    .interest
                    .ok_or(DatedEquityTrsError::MissingInterestCurve)?;
                let p_r = relative_df(r_curve, r_dc, start_date, fixing_date)?;
                let deduction = 1.0 - dividend_pass_through;
                let div_df = |from: Date, to: Date| -> Result<T, DatedEquityTrsError> {
                    let Some((q_curve, q_dc)) = market.dividend else {
                        return Ok(T::one());
                    };
                    if deduction == 0.0 || from == to {
                        return Ok(T::one());
                    }
                    let raw = relative_df(q_curve, q_dc, from, to)?;
                    if deduction == 1.0 {
                        Ok(raw)
                    } else {
                        let out = (raw.ln() * deduction).exp();
                        (out.all_lanes_finite() && out.val() > 0.0)
                            .then_some(out)
                            .ok_or(DatedEquityTrsError::InvalidValue)
                    }
                };

                let mut fwd = start_level * div_df(start_date, fixing_date)? / p_r;
                if deduction != 0.0 {
                    for &(ex_date, div_cash) in market.discrete_dividends {
                        if ex_date > start_date
                            && ex_date <= fixing_date
                            && (div_cash.val() > 0.0 || div_cash.has_nonzero_derivative_lanes())
                        {
                            let p_r_div = relative_df(r_curve, r_dc, ex_date, fixing_date)?;
                            let p_q_div = div_df(ex_date, fixing_date)?;
                            fwd -= (div_cash * deduction) * (p_q_div / p_r_div);
                        }
                    }
                }
                (fwd.all_lanes_finite() && fwd.val() > 0.0)
                    .then_some(fwd)
                    .ok_or(DatedEquityTrsError::InvalidValue)
            }
        }
    }

    /// Resolve a historical or forecasted index fixing (`QuantLib::EquityIndex::fixing`).
    pub fn fixing<T: Real>(
        &self,
        fixing_date: Date,
        market: &EquityIndexMarket<'_, T>,
    ) -> Result<T, DatedEquityTrsError> {
        self.validate_market(market)?;
        if !self.is_valid_fixing_date(fixing_date) {
            return Err(DatedEquityTrsError::InvalidFixingDate(fixing_date));
        }
        if fixing_date > market.as_of
            || (fixing_date == market.as_of && market.forecast_todays_fixing)
        {
            return self.forecast_fixing(fixing_date, market);
        }
        if let Some(h) = market.history.get(fixing_date) {
            return Ok(T::from_f64(h));
        }
        if fixing_date == market.as_of
            && let Some(s) = market.spot
        {
            if !s.all_lanes_finite() || s.val() <= 0.0 {
                return Err(DatedEquityTrsError::InvalidValue);
            }
            return Ok(s);
        }
        Err(DatedEquityTrsError::MissingFixing(fixing_date))
    }
}

// ============================================================================
// 2. DatedEquityCashFlow & DatedEquityTotalReturnSwap
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct DatedEquityCashFlow {
    index: Arc<DatedEquityIndex>,
    notional: f64,
    base_date: Date,
    fixing_date: Date,
    payment_date: Date,
    growth_only: bool,
    dividend_pass_through: f64,
}

impl DatedEquityCashFlow {
    pub fn try_new(
        index: Arc<DatedEquityIndex>,
        notional: f64,
        base_date: Date,
        fixing_date: Date,
        payment_date: Date,
        growth_only: bool,
        dividend_pass_through: f64,
    ) -> Result<Self, DatedEquityTrsError> {
        if !notional.is_finite()
            || notional < 0.0
            || fixing_date < base_date
            || payment_date < fixing_date
            || !dividend_pass_through.is_finite()
        {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        if !index.is_valid_fixing_date(base_date) {
            return Err(DatedEquityTrsError::InvalidFixingDate(base_date));
        }
        if !index.is_valid_fixing_date(fixing_date) {
            return Err(DatedEquityTrsError::InvalidFixingDate(fixing_date));
        }
        Ok(Self {
            index,
            notional,
            base_date,
            fixing_date,
            payment_date,
            growth_only,
            dividend_pass_through,
        })
    }

    pub fn index(&self) -> &DatedEquityIndex {
        &self.index
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn base_date(&self) -> Date {
        self.base_date
    }
    pub fn fixing_date(&self) -> Date {
        self.fixing_date
    }
    pub fn payment_date(&self) -> Date {
        self.payment_date
    }
    pub fn growth_only(&self) -> bool {
        self.growth_only
    }
    pub fn dividend_pass_through(&self) -> f64 {
        self.dividend_pass_through
    }

    pub fn amount<T: Real>(
        &self,
        market: &EquityIndexMarket<'_, T>,
    ) -> Result<T, DatedEquityTrsError> {
        let i0 = self.index.fixing(self.base_date, market)?;
        if i0.val() <= 0.0 {
            return Err(DatedEquityTrsError::InvalidValue);
        }

        let i1_effective = if self.index.return_type() == EquityReturnType::Price
            && self.dividend_pass_through != 0.0
            && self.fixing_date > self.base_date
        {
            let mut terminal = if self.fixing_date > market.as_of
                || (self.fixing_date == market.as_of && market.forecast_todays_fixing)
            {
                let (start_date, start_level) = if self.base_date > market.as_of {
                    (self.base_date, i0)
                } else {
                    (market.as_of, self.index.resolve_spot(market)?)
                };
                self.index.project_forward_from(
                    start_level,
                    start_date,
                    self.fixing_date,
                    market,
                    self.dividend_pass_through,
                )?
            } else {
                self.index.fixing(self.fixing_date, market)?
            };

            // Realized discrete cash dividends on `(base_date, min(fixing_date, as_of)]`.
            let hist_cutoff = self.fixing_date.min(market.as_of);
            if self.base_date < hist_cutoff {
                for &(ex_date, div_cash) in market.discrete_dividends {
                    if ex_date > self.base_date
                        && ex_date <= hist_cutoff
                        && (div_cash.val() > 0.0 || div_cash.has_nonzero_derivative_lanes())
                    {
                        terminal += div_cash * self.dividend_pass_through;
                    }
                }
            }
            terminal
        } else {
            self.index.fixing(self.fixing_date, market)?
        };

        let unit = if self.growth_only {
            i1_effective / i0 - 1.0
        } else {
            i1_effective / i0
        };
        let cash = unit * self.notional;
        cash.all_lanes_finite()
            .then_some(cash)
            .ok_or(DatedEquityTrsError::InvalidValue)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum EquityTrsFundingCoupon {
    Ibor(IborCoupon),
    Overnight(OvernightCoupon),
}

impl EquityTrsFundingCoupon {
    pub fn payment_date(&self) -> Date {
        match self {
            Self::Ibor(c) => c.payment_date(),
            Self::Overnight(c) => c.payment_date(),
        }
    }
    pub fn accrual_fraction(&self) -> f64 {
        match self {
            Self::Ibor(c) => c.accrual_fraction(),
            Self::Overnight(c) => c.accrual_fraction(),
        }
    }
}

pub struct DatedEquityTrsTerms<'a> {
    /// `Payer` pays the equity leg and receives the funding leg (`QuantLib::EquityTotalReturnSwap`).
    pub side: SwapType,
    pub notional: f64,
    pub equity_index: Arc<DatedEquityIndex>,
    pub funding_index: Arc<RateIndex>,
    pub funding_tenor: Period,
    pub funding_clock: DayCounter,
    pub payment: SwapPayment<'a>,
    /// `Frequency::Once` pays total equity return at maturity; recurring frequencies create
    /// periodic reset-notional equity cashflows (`ql/instruments/equitytotalreturnswap.cpp`).
    pub equity_payment_frequency: Frequency,
    /// Schedule rule used when generating periodic equity dates (`Backward` matches QuantLib default).
    pub equity_schedule_rule: DateGenerationRule,
    /// Fraction of dividends passed through on a `Price` equity index (`0.0` = pure price return,
    /// `1.0` = 100% total return; ignored when `equity_index` is already `TotalReturn`).
    pub dividend_pass_through: f64,
    pub ibor_convention: IborCouponConvention,
    pub overnight_convention: OvernightConvention,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedEquityTrsValue<T: Real = f64> {
    pub npv: T,
    pub equity_leg_npv: T,
    pub funding_leg_npv: T,
    pub funding_annuity: T,
    pub fair_margin: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedEquityTotalReturnSwap {
    side: SwapType,
    notional: f64,
    equity_payment_frequency: Frequency,
    equity_leg: Vec<DatedEquityCashFlow>,
    funding_leg: Vec<EquityTrsFundingCoupon>,
    daily_funding_spread: bool,
    latest: Date,
}

impl DatedEquityTotalReturnSwap {
    pub fn from_funding_schedule(
        funding_schedule: &Schedule,
        terms: DatedEquityTrsTerms<'_>,
    ) -> Result<Self, DatedEquityTrsError> {
        let sched_dates = funding_schedule.dates();
        if !terms.notional.is_finite()
            || terms.notional <= 0.0
            || sched_dates.len() < 2
            || !terms.dividend_pass_through.is_finite()
        {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        let lag = i32::try_from(terms.payment.lag_business_days)
            .map_err(|_| DatedEquityTrsError::InvalidTerms)?;
        let eom = funding_schedule.end_of_month;
        let pay_date_for = |end: Date| -> Result<Date, DatedEquityTrsError> {
            Ok(terms.payment.calendar.try_advance(
                end,
                Period::Days(lag),
                terms.payment.convention,
                eom,
            )?)
        };

        let mut latest = *sched_dates.last().unwrap();
        let mut equity_leg = Vec::new();
        match terms.equity_payment_frequency {
            Frequency::Once => {
                let start = sched_dates[0];
                let end = *sched_dates.last().unwrap();
                let pay = pay_date_for(end)?;
                latest = latest.max(pay);
                equity_leg.push(DatedEquityCashFlow::try_new(
                    Arc::clone(&terms.equity_index),
                    terms.notional,
                    start,
                    end,
                    pay,
                    true,
                    terms.dividend_pass_through,
                )?);
            }
            Frequency::NoFrequency => {
                return Err(DatedEquityTrsError::InvalidTerms);
            }
            freq => {
                let tenor = Period::from(freq);
                let eq_sched = ScheduleBuilder::new(
                    sched_dates[0],
                    *sched_dates.last().unwrap(),
                    tenor,
                    Arc::clone(&funding_schedule.calendar),
                )
                .convention(funding_schedule.convention)
                .termination_convention(funding_schedule.convention)
                .rule(terms.equity_schedule_rule)
                .end_of_month(eom)
                .try_build()?;
                let eq_dates = eq_sched.dates();
                if eq_dates.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(DatedEquityTrsError::InvalidTerms);
                }
                equity_leg.reserve(eq_dates.len() - 1);
                for w in eq_dates.windows(2) {
                    let pay = pay_date_for(w[1])?;
                    latest = latest.max(pay);
                    equity_leg.push(DatedEquityCashFlow::try_new(
                        Arc::clone(&terms.equity_index),
                        terms.notional,
                        w[0],
                        w[1],
                        pay,
                        true,
                        terms.dividend_pass_through,
                    )?);
                }
            }
        }

        let refs = funding_schedule
            .floating_coupon_reference_periods(terms.funding_tenor, terms.payment.convention)?;
        let is_on = terms.funding_index.is_overnight();
        let mut funding_leg = Vec::with_capacity(refs.len());
        for (w, rr) in sched_dates.windows(2).zip(refs) {
            let pay = terms.payment.pay(w[1])?;
            if is_on {
                let c = OvernightCoupon::resolve_with_periods(
                    Arc::clone(&terms.funding_index),
                    w[0],
                    w[1],
                    pay,
                    terms.funding_clock.clone(),
                    terms.overnight_convention,
                    Some(rr),
                    None,
                )?;
                latest = latest.max(pay).max(c.latest_observation_maturity());
                funding_leg.push(EquityTrsFundingCoupon::Overnight(c));
            } else {
                let c = IborCoupon::resolve(
                    Arc::clone(&terms.funding_index),
                    w[0],
                    w[1],
                    pay,
                    terms.funding_clock.clone(),
                    Some(rr),
                    terms.ibor_convention,
                )?;
                latest = latest.max(pay).max(c.fixing_end_date());
                funding_leg.push(EquityTrsFundingCoupon::Ibor(c));
            }
        }

        Ok(Self {
            side: terms.side,
            notional: terms.notional,
            equity_payment_frequency: terms.equity_payment_frequency,
            equity_leg,
            funding_leg,
            daily_funding_spread: is_on && terms.overnight_convention.daily_spread,
            latest,
        })
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn equity_payment_frequency(&self) -> Frequency {
        self.equity_payment_frequency
    }
    pub fn equity_leg(&self) -> &[DatedEquityCashFlow] {
        &self.equity_leg
    }
    pub fn funding_leg(&self) -> &[EquityTrsFundingCoupon] {
        &self.funding_leg
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real, FF: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        equity_market: &EquityIndexMarket<'_, T>,
        funding_market: &IndexMarket<'_, FF>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        gearing: T,
        margin: T,
    ) -> Result<DatedEquityTrsValue<T>, DatedEquityTrsError> {
        if !dates.valid(equity_market.as_of, discount.reference_date())
            || !dates.valid(funding_market.as_of, discount.reference_date())
            || !gearing.all_lanes_finite()
            || !margin.all_lanes_finite()
        {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;

        let mut equity_cash = T::zero();
        for cf in &self.equity_leg {
            if dates.entitled(cf.payment_date()) {
                let df = disc.at(cf.payment_date())?;
                equity_cash += cf.amount(equity_market)? * df;
            }
        }

        let mut funding_annuity = T::zero();
        let mut funding_without_margin = T::zero();
        let mut funding_cash = T::zero();
        for c in &self.funding_leg {
            if dates.entitled(c.payment_date()) {
                let df = disc.at(c.payment_date())?;
                let pv01 = df * c.accrual_fraction() * self.notional;
                funding_annuity += pv01;
                match c {
                    EquityTrsFundingCoupon::Ibor(ic) => {
                        if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
                            let (_, adj) = ic.fixings(funding_market, || None)?;
                            let base = (gearing * adj) * pv01;
                            funding_without_margin += base;
                            funding_cash += base + margin * pv01;
                        } else {
                            funding_cash += margin * pv01;
                        }
                    }
                    EquityTrsFundingCoupon::Overnight(oc) => {
                        let val = oc.value(funding_market, self.notional, gearing, margin)?;
                        funding_cash += val.amount * df;
                        if !self.daily_funding_spread {
                            funding_without_margin += (gearing * val.effective_index_rate) * pv01;
                        }
                    }
                }
            }
        }

        // In QuantLib::EquityTotalReturnSwap, Payer pays equity (-1) and receives funding (+1).
        let sign = if self.side == SwapType::Payer {
            1.0
        } else {
            -1.0
        };
        let equity_leg_npv = equity_cash * (-sign);
        let funding_leg_npv = funding_cash * sign;
        let npv = (funding_cash - equity_cash) * sign;

        let fair_margin = if !self.daily_funding_spread && funding_annuity.val() > 0.0 {
            Some((equity_cash - funding_without_margin) / funding_annuity)
        } else if self.daily_funding_spread && funding_annuity.val() > 0.0 && gearing.val() != 0.0 {
            // Solve nonlinear daily-compounded overnight margin if requested.
            match self.solve_daily_fair_margin(equity_cash, funding_market, &disc, dates, gearing) {
                Ok(m) => Some(m),
                Err(DatedEquityTrsError::NoFairMargin) => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };

        if ![npv, equity_leg_npv, funding_leg_npv, funding_annuity]
            .iter()
            .all(|v| v.all_lanes_finite())
            || fair_margin.is_some_and(|v| !v.all_lanes_finite())
        {
            return Err(DatedEquityTrsError::InvalidValue);
        }

        Ok(DatedEquityTrsValue {
            npv,
            equity_leg_npv,
            funding_leg_npv,
            funding_annuity,
            fair_margin,
        })
    }

    fn solve_daily_fair_margin<
        T: Real,
        FF: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        equity_cash: T,
        funding_market: &IndexMarket<'_, FF>,
        disc: &CashflowDiscount<'_, T, D>,
        dates: SwapValuationDates,
        gearing: T,
    ) -> Result<T, DatedEquityTrsError> {
        let eval_cash = |m: T| -> Result<T, DatedEquityTrsError> {
            let mut sum = T::zero();
            for c in &self.funding_leg {
                if dates.entitled(c.payment_date())
                    && let EquityTrsFundingCoupon::Overnight(oc) = c
                {
                    let df = disc.at(c.payment_date())?;
                    let val = oc.value(funding_market, self.notional, gearing, m)?;
                    sum += val.amount * df;
                }
            }
            Ok(sum)
        };
        let target_0 = equity_cash.val();
        let saved = ql_ad::TapeScope::try_with_active(|t| (t.len(), t.mark()));
        let bracket_res = (|| -> Result<(f64, f64), DatedEquityTrsError> {
            let scalar_res = |m_f64: f64| -> Result<f64, DatedEquityTrsError> {
                let res = eval_cash(T::from_f64(m_f64));
                if let Some((len, mark)) = saved {
                    ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
                }
                let v = res?.val() - target_0;
                v.is_finite()
                    .then_some(v)
                    .ok_or(DatedEquityTrsError::InvalidValue)
            };
            let at_zero = scalar_res(0.0)?;
            if at_zero == 0.0 {
                let mut h = 1e-4_f64;
                for _ in 0..64 {
                    if let (Ok(rm), Ok(rp)) = (scalar_res(-h), scalar_res(h))
                        && (rm == 0.0
                            || rp == 0.0
                            || rm.is_sign_positive() != rp.is_sign_positive())
                    {
                        return Ok((-h, h));
                    }
                    h *= 0.5;
                }
                return Err(DatedEquityTrsError::NoFairMargin);
            }
            let dir = -at_zero.signum() * gearing.val().signum();
            let mut good = 0.0;
            let mut trial = 0.01 * dir;
            let mut bad = None;
            for _ in 0..1150 {
                if !trial.is_finite() || trial == good {
                    break;
                }
                match scalar_res(trial) {
                    Ok(v) if v == 0.0 || v.is_sign_positive() != at_zero.is_sign_positive() => {
                        return Ok((good.min(trial), good.max(trial)));
                    }
                    Ok(_) => good = trial,
                    Err(_) => bad = Some(trial),
                }
                trial = bad.map_or(2.0 * trial, |stop| good + 0.5 * (stop - good));
            }
            Err(DatedEquityTrsError::NoFairMargin)
        })();
        if let Some((len, mark)) = saved.filter(|_| bracket_res.is_err()) {
            ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
        }
        let (a, b) = bracket_res?;
        ql_math::brent_solve_ad(
            |m| {
                eval_cash(m)
                    .map(|v| v - equity_cash)
                    .unwrap_or_else(|_| T::from_f64(f64::NAN))
            },
            a,
            b,
            1e-13,
            160,
        )
        .map_err(|_| DatedEquityTrsError::NoFairMargin)
    }
}

// ============================================================================
// 3. DatedPerpetualFutures
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerpetualPayoffType {
    /// Underlying FOR/DOM pair margined and settled in DOM (`QuantLib::PerpetualFutures::Linear`).
    Linear,
    /// Underlying FOR/DOM pair margined and settled in FOR (`QuantLib::PerpetualFutures::Inverse`).
    Inverse,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PerpetualFundingType {
    /// `(f_{t+1} - f_t) - fr_t * (f_t - x_t) - i_diff_t * x_t`.
    FundingWithPreviousSpot,
    /// `(f_{t+1} - f_t) - fr_t * x_{t+1} * (f_t - x_t)/x_t - i_diff_t * x_{t+1}`.
    #[default]
    FundingWithCurrentSpot,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PerpetualFundingInterval {
    /// Continuous-time funding (`Period(0, ...)` in QuantLib).
    Continuous,
    /// Calendar period (`Days`, `Weeks`, `Months`, `Years`, `Frequency`; zero length = `Continuous`).
    Period(Period),
    /// Sub-daily funding interval in hours (e.g., `Hours(8)` for standard 8-hour perpetual swaps).
    Hours(u32),
    /// Constant year-fraction interval `dt > 0`.
    YearFraction(f64),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PerpetualFundingInterpolation {
    /// Backward-flat piecewise-constant interpolation (`QuantLib::BackwardFlatInterpolation`).
    #[default]
    PiecewiseConstant,
    Linear,
    CubicSpline,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PerpetualFundingSchedule<T: Real = f64> {
    pub times: Vec<f64>,
    pub funding_rates: Vec<T>,
    pub interest_rate_diffs: Vec<T>,
    pub interpolation: PerpetualFundingInterpolation,
    pub max_t: f64,
}

impl<T: Real> PerpetualFundingSchedule<T> {
    pub fn constant(funding_rate: T, interest_rate_diff: T) -> Result<Self, DatedEquityTrsError> {
        Self::try_new(
            vec![0.0],
            vec![funding_rate],
            vec![interest_rate_diff],
            PerpetualFundingInterpolation::PiecewiseConstant,
            60.0,
        )
    }

    pub fn try_new(
        times: Vec<f64>,
        funding_rates: Vec<T>,
        interest_rate_diffs: Vec<T>,
        interpolation: PerpetualFundingInterpolation,
        max_t: f64,
    ) -> Result<Self, DatedEquityTrsError> {
        if times.is_empty()
            || times.len() != funding_rates.len()
            || times.len() != interest_rate_diffs.len()
            || !max_t.is_finite()
            || max_t <= 0.0
            || times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || times.windows(2).any(|w| w[1] <= w[0])
            || funding_rates.iter().any(|r| !r.all_lanes_finite())
            || interest_rate_diffs.iter().any(|d| !d.all_lanes_finite())
        {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        if matches!(interpolation, PerpetualFundingInterpolation::CubicSpline) && times.len() < 2 {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        // Flat extrapolation at max knot must have strictly positive funding rate so the infinite
        // horizon integral/series converges (`discountingperpetualfuturesengine.cpp` line 86).
        if funding_rates.last().unwrap().val() <= 0.0 {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        Ok(Self {
            times,
            funding_rates,
            interest_rate_diffs,
            interpolation,
            max_t,
        })
    }
}

enum CurveEvaluator<T: Real> {
    Constant(T),
    BackwardFlat(Vec<f64>, Vec<T>),
    Linear(LinearInterpolator<T>),
    Cubic(NaturalCubicSpline<T>, f64, f64, T, T),
}

impl<T: Real> CurveEvaluator<T> {
    fn build(
        times: &[f64],
        values: &[T],
        interp: PerpetualFundingInterpolation,
    ) -> Result<Self, DatedEquityTrsError> {
        if times.len() == 1 {
            return Ok(Self::Constant(values[0]));
        }
        match interp {
            PerpetualFundingInterpolation::PiecewiseConstant => {
                Ok(Self::BackwardFlat(times.to_vec(), values.to_vec()))
            }
            PerpetualFundingInterpolation::Linear => Ok(Self::Linear(
                LinearInterpolator::try_new(times.to_vec(), values.to_vec())
                    .map_err(|_| DatedEquityTrsError::InvalidTerms)?
                    .with_flat_extrapolation(true),
            )),
            PerpetualFundingInterpolation::CubicSpline => {
                let sp = NaturalCubicSpline::try_new(times.to_vec(), values.to_vec())
                    .map_err(|_| DatedEquityTrsError::InvalidTerms)?;
                Ok(Self::Cubic(
                    sp,
                    times[0],
                    *times.last().unwrap(),
                    values[0],
                    *values.last().unwrap(),
                ))
            }
        }
    }

    #[inline]
    fn eval_at(&self, t: f64) -> T {
        match self {
            Self::Constant(v) => *v,
            Self::BackwardFlat(xs, ys) => {
                if t <= xs[0] {
                    ys[0]
                } else if t >= *xs.last().unwrap() {
                    *ys.last().unwrap()
                } else {
                    let idx = xs.partition_point(|&x| x < t);
                    ys[idx]
                }
            }
            Self::Linear(lin) => lin.eval(T::from_f64(t)),
            Self::Cubic(sp, x_min, x_max, y_min, y_max) => {
                if t <= *x_min {
                    *y_min
                } else if t >= *x_max {
                    *y_max
                } else {
                    sp.eval(T::from_f64(t))
                }
            }
        }
    }
}

fn year_fraction_to_date(
    dc: &DayCounter,
    ref_date: Date,
    t: f64,
) -> Result<Date, DatedEquityTrsError> {
    if t == 0.0 {
        return Ok(ref_date);
    }
    let shift1 = (t * 365.25).round() as i64;
    let mut guess = Date::from_days(
        i32::try_from(i64::from(ref_date.days()) + shift1).map_err(|_| TimeError::OutOfRange)?,
    );
    let mut guess_t = dc.year_fraction(ref_date, guess, None, None);
    let shift2 = ((t - guess_t) * 365.25).round() as i64;
    guess = Date::from_days(
        i32::try_from(i64::from(guess.days()) + shift2).map_err(|_| TimeError::OutOfRange)?,
    );
    guess_t = dc.year_fraction(ref_date, guess, None, None);
    if (guess_t - t).abs() <= 500.0 * f64::EPSILON * (1.0 + t.abs()) {
        return Ok(guess);
    }
    let dir: i32 = if t >= guess_t { 1 } else { -1 };
    let comp_t = t + (dir as f64) * 500.0 * f64::EPSILON;
    for _ in 0..400 {
        let next = Date::from_days(guess.days().checked_add(dir).ok_or(TimeError::OutOfRange)?);
        let next_t = dc.year_fraction(ref_date, next, None, None);
        if (dir as f64) * (next_t - comp_t) < 0.0 {
            guess = next;
            guess_t = next_t;
        } else {
            break;
        }
    }
    let next = Date::from_days(guess.days().checked_add(dir).ok_or(TimeError::OutOfRange)?);
    let next_t = dc.year_fraction(ref_date, next, None, None);
    if (next_t - comp_t).abs() < (guess_t - comp_t).abs() {
        Ok(next)
    } else {
        Ok(guess)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerpetualFuturesValuation<T: Real = f64> {
    pub fair_price: T,
    pub scaling_factor: T,
    pub npv: T,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatedPerpetualFutures {
    payoff_type: PerpetualPayoffType,
    funding_type: PerpetualFundingType,
    funding_interval: PerpetualFundingInterval,
    calendar: Arc<BitsetCalendar>,
    day_counter: DayCounter,
}

impl DatedPerpetualFutures {
    pub fn try_new(
        payoff_type: PerpetualPayoffType,
        funding_type: PerpetualFundingType,
        funding_interval: PerpetualFundingInterval,
        calendar: Arc<BitsetCalendar>,
        day_counter: DayCounter,
    ) -> Result<Self, DatedEquityTrsError> {
        match funding_interval {
            PerpetualFundingInterval::Continuous => {}
            PerpetualFundingInterval::Hours(0) => {}
            PerpetualFundingInterval::Hours(_) => {}
            PerpetualFundingInterval::YearFraction(dt) => {
                if !dt.is_finite() || dt < 0.0 {
                    return Err(DatedEquityTrsError::InvalidTerms);
                }
            }
            PerpetualFundingInterval::Period(p) => match p {
                Period::Days(n) | Period::Weeks(n) | Period::Months(n) | Period::Years(n)
                    if n >= 0 => {}
                Period::Frequency(n, f)
                    if n >= 0 && !matches!(f, Frequency::Once | Frequency::NoFrequency) => {}
                _ => return Err(DatedEquityTrsError::InvalidTerms),
            },
        }
        Ok(Self {
            payoff_type,
            funding_type,
            funding_interval,
            calendar,
            day_counter,
        })
    }

    pub fn payoff_type(&self) -> PerpetualPayoffType {
        self.payoff_type
    }
    pub fn funding_type(&self) -> PerpetualFundingType {
        self.funding_type
    }
    pub fn funding_interval(&self) -> PerpetualFundingInterval {
        self.funding_interval
    }
    pub fn calendar(&self) -> &BitsetCalendar {
        &self.calendar
    }
    pub fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn build_discrete_grid(
        &self,
        ref_date: Date,
        max_t: f64,
    ) -> Result<Option<Vec<f64>>, DatedEquityTrsError> {
        enum StepKind {
            Continuous,
            FixedDt(f64),
            CalendarPeriod(Period),
            SubDailyHours(u32),
        }
        let kind = match self.funding_interval {
            PerpetualFundingInterval::Continuous => StepKind::Continuous,
            PerpetualFundingInterval::Hours(0) => StepKind::Continuous,
            PerpetualFundingInterval::Hours(h) => StepKind::SubDailyHours(h),
            PerpetualFundingInterval::YearFraction(0.0) => StepKind::Continuous,
            PerpetualFundingInterval::YearFraction(dt) => StepKind::FixedDt(dt),
            PerpetualFundingInterval::Period(p) => match p {
                Period::Days(0)
                | Period::Weeks(0)
                | Period::Months(0)
                | Period::Years(0)
                | Period::Frequency(0, _) => StepKind::Continuous,
                Period::Years(n) => StepKind::FixedDt(n as f64),
                Period::Months(n) => StepKind::FixedDt((n as f64) / 12.0),
                Period::Frequency(n, Frequency::Annual) => StepKind::FixedDt(n as f64),
                Period::Frequency(n, f) if f.months() > 0 => {
                    StepKind::FixedDt((n as f64 * f.months() as f64) / 12.0)
                }
                Period::Days(_)
                | Period::Weeks(_)
                | Period::Frequency(_, Frequency::Daily | Frequency::Weekly) => {
                    StepKind::CalendarPeriod(p)
                }
                _ => return Err(DatedEquityTrsError::InvalidTerms),
            },
        };

        if matches!(kind, StepKind::Continuous) {
            return Ok(None);
        }

        let mut grid = Vec::new();
        let mut t_grid = 0.0;
        let max_steps = 500_000_usize;
        while t_grid < max_t {
            if grid.len() >= max_steps {
                return Err(DatedEquityTrsError::InvalidTerms);
            }
            grid.push(t_grid);
            match kind {
                StepKind::Continuous => unreachable!(),
                StepKind::FixedDt(dt) => {
                    t_grid += dt;
                }
                StepKind::CalendarPeriod(p) => {
                    let d = year_fraction_to_date(&self.day_counter, ref_date, t_grid)?;
                    // Match QuantLib Calendar::advance(date, fundingFreq) default Following, false.
                    let next_d =
                        self.calendar
                            .try_advance(d, p, BusinessDayConvention::Following, false)?;
                    let next_t = self.day_counter.year_fraction(ref_date, next_d, None, None);
                    if !next_t.is_finite() || next_t <= t_grid {
                        return Err(DatedEquityTrsError::InvalidTerms);
                    }
                    t_grid = next_t;
                }
                StepKind::SubDailyHours(h) => {
                    let d = year_fraction_to_date(&self.day_counter, ref_date, t_grid)?;
                    let (y, _, _) = d.ymd();
                    let jan1 = Date::from_ymd(y, 1, 1)?;
                    let next_jan1 = Date::from_ymd(y + 1, 1, 1)?;
                    let days_in_year = self.day_counter.day_count(jan1, next_jan1) as f64;
                    if days_in_year <= 0.0 {
                        return Err(DatedEquityTrsError::InvalidTerms);
                    }
                    t_grid += (h as f64) / (days_in_year * 24.0);
                }
            }
        }
        Ok(Some(grid))
    }

    /// Fair arbitrage-free perpetual futures price (`DiscountingPerpetualFuturesEngine`).
    pub fn fair_price<
        T: Real,
        Dom: YieldTermStructure<T> + ?Sized,
        For: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        spot: T,
        domestic_discount: &Dom,
        foreign_discount: &For,
        schedule: &PerpetualFundingSchedule<T>,
    ) -> Result<T, DatedEquityTrsError> {
        Ok(self
            .price_position(
                BondForwardSide::Long,
                1.0,
                T::one(),
                spot,
                domestic_discount,
                foreign_discount,
                schedule,
            )?
            .fair_price)
    }

    /// Position NPV in settlement currency (`DOM` for `Linear`, `FOR` for `Inverse`) for an
    /// entered position of `quantity` units struck at `entry_price`.
    #[allow(clippy::too_many_arguments)]
    pub fn npv<
        T: Real,
        Dom: YieldTermStructure<T> + ?Sized,
        For: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        side: impl Into<BondForwardSide>,
        quantity: f64,
        entry_price: T,
        spot: T,
        domestic_discount: &Dom,
        foreign_discount: &For,
        schedule: &PerpetualFundingSchedule<T>,
    ) -> Result<T, DatedEquityTrsError> {
        Ok(self
            .price_position(
                side,
                quantity,
                entry_price,
                spot,
                domestic_discount,
                foreign_discount,
                schedule,
            )?
            .npv)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_position<
        T: Real,
        Dom: YieldTermStructure<T> + ?Sized,
        For: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        side: impl Into<BondForwardSide>,
        quantity: f64,
        entry_price: T,
        spot: T,
        domestic_discount: &Dom,
        foreign_discount: &For,
        schedule: &PerpetualFundingSchedule<T>,
    ) -> Result<PerpetualFuturesValuation<T>, DatedEquityTrsError> {
        if !quantity.is_finite()
            || quantity < 0.0
            || !entry_price.all_lanes_finite()
            || !spot.all_lanes_finite()
            || spot.val() <= 0.0
            || domestic_discount.reference_date() != foreign_discount.reference_date()
        {
            return Err(DatedEquityTrsError::InvalidTerms);
        }
        let side = side.into();
        if self.payoff_type == PerpetualPayoffType::Inverse && entry_price.val() <= 0.0 {
            return Err(DatedEquityTrsError::InvalidTerms);
        }

        let eff_dom: &dyn YieldTermStructure<T> = match self.payoff_type {
            PerpetualPayoffType::Linear => &domestic_discount,
            PerpetualPayoffType::Inverse => &foreign_discount,
        };
        let eff_for: &dyn YieldTermStructure<T> = match self.payoff_type {
            PerpetualPayoffType::Linear => &foreign_discount,
            PerpetualPayoffType::Inverse => &domestic_discount,
        };

        let k_interp = CurveEvaluator::build(
            &schedule.times,
            &schedule.funding_rates,
            schedule.interpolation,
        )?;
        let diff_interp = CurveEvaluator::build(
            &schedule.times,
            &schedule.interest_rate_diffs,
            schedule.interpolation,
        )?;

        let ref_date = domestic_discount.reference_date();
        let factor = if let Some(time_grid) = self.build_discrete_grid(ref_date, schedule.max_t)? {
            let m = time_grid.len();
            let mut k_grid: Vec<T> = time_grid.iter().map(|&t| k_interp.eval_at(t)).collect();
            let mut diff_grid: Vec<T> = time_grid.iter().map(|&t| diff_interp.eval_at(t)).collect();

            let mut df_dom = Vec::with_capacity(m);
            let mut df_for = Vec::with_capacity(m);
            for &t in &time_grid {
                let dd = if t == 0.0 {
                    T::one()
                } else {
                    eff_dom.discount_factor(t)
                };
                let df = if t == 0.0 {
                    T::one()
                } else {
                    eff_for.discount_factor(t)
                };
                if !dd.all_lanes_finite()
                    || !df.all_lanes_finite()
                    || dd.val() <= 0.0
                    || df.val() <= 0.0
                {
                    return Err(DatedEquityTrsError::InvalidValue);
                }
                df_dom.push(dd);
                df_for.push(df);
            }

            if self.funding_type == PerpetualFundingType::FundingWithCurrentSpot {
                let mut ratio = T::one();
                if m >= 2 {
                    for i in 0..m - 1 {
                        ratio = (df_for[i + 1] / df_for[i]) / (df_dom[i + 1] / df_dom[i]);
                        k_grid[i] *= ratio;
                        diff_grid[i] *= ratio;
                    }
                    k_grid[m - 1] *= ratio;
                    diff_grid[m - 1] *= ratio;
                } else {
                    let next_dt = schedule.max_t;
                    let dd_next = eff_dom.discount_factor(next_dt);
                    let df_next = eff_for.discount_factor(next_dt);
                    ratio = df_next / dd_next;
                    k_grid[0] *= ratio;
                    diff_grid[0] *= ratio;
                }
            }

            let mut prod = T::one();
            let mut sum = T::zero();
            for i in 0..m.saturating_sub(1) {
                let denom = T::one() + k_grid[i];
                if !denom.all_lanes_finite() || denom.val() <= 0.0 {
                    return Err(DatedEquityTrsError::InvalidValue);
                }
                prod /= denom;
                sum += prod * (k_grid[i] - diff_grid[i]) * (df_for[i] / df_dom[i]);
            }

            let i_last = m - 1;
            let denom_last = T::one() + k_grid[i_last];
            if !denom_last.all_lanes_finite() || denom_last.val() <= 0.0 {
                return Err(DatedEquityTrsError::InvalidValue);
            }
            prod /= denom_last;

            let t_last = time_grid[i_last];
            let dom_fwd_last = eff_dom.instantaneous_forward(t_last);
            let for_fwd_last = eff_for.instantaneous_forward(t_last);
            let last_term =
                prod * (k_grid[i_last] - diff_grid[i_last]) * (df_for[i_last] / df_dom[i_last]);
            let time_step = if m >= 2 {
                (time_grid[m - 1] - time_grid[0]) / ((m - 1) as f64)
            } else {
                schedule.max_t
            };
            let tail_ratio =
                (-(for_fwd_last - dom_fwd_last) * time_step).exp() / (T::one() + k_grid[i_last]);
            if !tail_ratio.all_lanes_finite() || tail_ratio.val() >= 1.0 {
                return Err(DatedEquityTrsError::InvalidValue);
            }
            sum + last_term / (T::one() - tail_ratio)
        } else {
            self.continuous_factor(eff_dom, eff_for, &k_interp, &diff_interp, schedule)?
        };

        if !factor.all_lanes_finite() || factor.val() <= 0.0 {
            return Err(DatedEquityTrsError::InvalidValue);
        }
        let fair_price = match self.payoff_type {
            PerpetualPayoffType::Linear => spot * factor,
            PerpetualPayoffType::Inverse => spot / factor,
        };
        let sign = match side {
            BondForwardSide::Long => 1.0,
            BondForwardSide::Short => -1.0,
        };
        let npv = match self.payoff_type {
            PerpetualPayoffType::Linear => (fair_price - entry_price) * (quantity * sign),
            PerpetualPayoffType::Inverse => {
                (T::one() / entry_price - T::one() / fair_price) * (quantity * sign)
            }
        };

        if ![fair_price, factor, npv]
            .iter()
            .all(|v| v.all_lanes_finite())
        {
            return Err(DatedEquityTrsError::InvalidValue);
        }

        Ok(PerpetualFuturesValuation {
            fair_price,
            scaling_factor: factor,
            npv,
        })
    }

    fn continuous_factor<T: Real>(
        &self,
        eff_dom: &dyn YieldTermStructure<T>,
        eff_for: &dyn YieldTermStructure<T>,
        k_interp: &CurveEvaluator<T>,
        diff_interp: &CurveEvaluator<T>,
        schedule: &PerpetualFundingSchedule<T>,
    ) -> Result<T, DatedEquityTrsError> {
        let max_t = schedule.max_t;
        // Assemble deterministic composite panel breakpoints from [0, max_t], funding knots,
        // curve integration knots, and 1.0-year subdivisions for high-order Gauss-Legendre accuracy.
        let mut breaks = vec![0.0, max_t];
        for &t in &schedule.times {
            if t > 0.0 && t < max_t {
                breaks.push(t);
            }
        }
        for &t in eff_dom
            .integration_knots()
            .iter()
            .chain(eff_for.integration_knots())
        {
            if t.is_finite() && t > 0.0 && t < max_t {
                breaks.push(t);
            }
        }
        let n_uniform = (max_t.ceil() as usize).clamp(1, 120);
        for j in 1..n_uniform {
            let t = max_t * (j as f64) / (n_uniform as f64);
            breaks.push(t);
        }
        breaks.sort_by(f64::total_cmp);
        breaks.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        let rule = gauss_legendre(16);
        let nodes = rule.nodes();
        let weights = rule.weights();

        let mut cum_k_int = T::zero();
        let mut integral = T::zero();
        for panel in breaks.windows(2) {
            let a = panel[0];
            let b = panel[1];
            let half = 0.5 * (b - a);
            let mid = 0.5 * (a + b);
            if half <= 0.0 {
                continue;
            }
            // Evaluate k(s_q) at the 16 Legendre nodes on [a, b], accumulating the integral
            // from `a` to `s_q` via 16-point Gauss-Legendre on [a, s_q] so every node uses a smooth
            // deterministic graph in `T`.
            for (&xi, &wi) in nodes.iter().zip(weights) {
                let s = mid + half * xi;
                let sub_half = 0.5 * (s - a);
                let sub_mid = 0.5 * (a + s);
                let mut local_k = T::zero();
                for (&sx, &sw) in nodes.iter().zip(weights) {
                    let u = sub_mid + sub_half * sx;
                    local_k += k_interp.eval_at(u) * (sw * sub_half);
                }
                let k_int_at_s = cum_k_int + local_k;
                let k_s = k_interp.eval_at(s);
                let diff_s = diff_interp.eval_at(s);
                let dd = eff_dom.discount_factor(s);
                let df = eff_for.discount_factor(s);
                if !dd.all_lanes_finite()
                    || !df.all_lanes_finite()
                    || dd.val() <= 0.0
                    || df.val() <= 0.0
                {
                    return Err(DatedEquityTrsError::InvalidValue);
                }
                let integrand = (k_s - diff_s) * (-k_int_at_s).exp() * (df / dd);
                integral += integrand * (wi * half);
            }
            // Advance cumulative k-integral across [a, b].
            for (&xi, &wi) in nodes.iter().zip(weights) {
                let s = mid + half * xi;
                cum_k_int += k_interp.eval_at(s) * (wi * half);
            }
        }

        // Analytic infinite-horizon tail for s > max_t under flat rate extrapolation
        // (`discountingperpetualfuturesengine.cpp` lines 220-230).
        let k_last = k_interp.eval_at(max_t);
        let diff_last = diff_interp.eval_at(max_t);
        let exp_k_last = (-cum_k_int).exp();
        let dom_fwd_last = eff_dom.instantaneous_forward(max_t);
        let for_fwd_last = eff_for.instantaneous_forward(max_t);
        let denom = k_last + for_fwd_last - dom_fwd_last;
        if !denom.all_lanes_finite() || denom.val() <= 0.0 {
            return Err(DatedEquityTrsError::InvalidValue);
        }
        let dd_max = eff_dom.discount_factor(max_t);
        let df_max = eff_for.discount_factor(max_t);
        if !dd_max.all_lanes_finite()
            || !df_max.all_lanes_finite()
            || dd_max.val() <= 0.0
            || df_max.val() <= 0.0
        {
            return Err(DatedEquityTrsError::InvalidValue);
        }
        let tail = (k_last - diff_last) * exp_k_last * (df_max / dd_max) / denom;
        Ok(integral + tail)
    }
}
