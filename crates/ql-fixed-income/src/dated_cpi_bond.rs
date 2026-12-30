//! Unrounded nominal cash and prices of a monthly CPI-indexed bullet.
//! The initial CPI is contractual; neither redemption convention is a par floor.
mod principal_floor;
pub use principal_floor::*;

use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError,
    YieldTermStructure,
};
use ql_inflation::{
    CpiInterpolation, CpiObservation, DatedCpiError, MonthlyCpiHistory, MonthlyCpiIndex,
};
use ql_instruments::{
    DatedBondPrice, DatedFixedBond, DatedFixedBondError, FixedBondPayments, YieldCashflow,
    YieldCashflowError, try_cashflows_npv_at_yield,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError,
};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpiBondPrincipal {
    /// Pay the real redemption times the terminal index ratio.
    Full,
    /// Exchange only index growth, possibly negative. Not ordinary sovereign redemption.
    GrowthOnly,
}
#[derive(Clone, Debug, PartialEq)]
pub struct DatedCpiBondTerms {
    pub index: MonthlyCpiIndex,
    pub issue_date: Date,
    pub face: f64,
    pub base_cpi: f64,
    pub real_coupon_rate: f64,
    pub accrual_clock: DayCounter,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub principal: CpiBondPrincipal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpiBondDates {
    /// Book entitlement and reporting date. Ex-coupon status applies here too.
    pub book: Date,
    pub settlement: Date,
    /// Settlement always excludes same-day payments; book inclusion is explicit.
    pub include_book_date_cash: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpiBondQuote<T: Real = f64> {
    pub dirty_per_100: T,
    pub accrued_per_100: T,
    pub clean_per_100: T,
}
impl<T: Real> CpiBondQuote<T> {
    fn new(dirty: T, accrued: T) -> Result<Self, DatedCpiBondError> {
        let clean = dirty - accrued;
        if ![dirty, accrued, clean].iter().all(|v| v.all_lanes_finite()) {
            return Err(DatedCpiBondError::InvalidValue);
        }
        Ok(Self {
            dirty_per_100: dirty,
            accrued_per_100: accrued,
            clean_per_100: clean,
        })
    }
    /// Unrounded conversion from a nominal settlement quote to real per 100.
    pub fn to_real(&self, settlement_index_ratio: T) -> Result<Self, DatedCpiBondError> {
        TapeScope::rollback_on_err(|| {
            if !settlement_index_ratio.all_lanes_finite() || settlement_index_ratio.val() <= 0. {
                return Err(DatedCpiBondError::InvalidValue);
            }
            Self::new(
                self.dirty_per_100 / settlement_index_ratio,
                self.accrued_per_100 / settlement_index_ratio,
            )
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCpiBondValue<T: Real = f64> {
    pub book_npv: T,
    pub settlement_value: T,
    /// None after redemption (including settlement on the repayment date).
    pub nominal_quote: Option<CpiBondQuote<T>>,
}
#[derive(Debug, PartialEq, Error)]
pub enum DatedCpiBondError {
    #[error("invalid dated CPI bond terms, valuation dates or payment index")]
    InvalidTerms,
    #[error("unrepresentable CPI bond value")]
    InvalidValue,
    #[error("no tradable settlement quote")]
    NotTradable,
    #[error("yield needs a positive dirty target and a bracket for nonnegative entitled cash")]
    UnidentifiableYield,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Dates(#[from] TimeError),
    #[error(transparent)]
    RealBond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Rate(#[from] InterestRateError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    YieldCash(#[from] YieldCashflowError),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedCpiBond {
    real: DatedFixedBond,
    terms: DatedCpiBondTerms,
    accrual_start: Date,
    observations: Vec<CpiObservation>,
}

// Contractual day counts precede the payment roll. Keep the unrounded
// level until a linker or swap nets the indexed principal against its base.
fn cpi_weights(date: Date, obs: CpiObservation) -> (f64, f64) {
    let b = if obs.second_month().is_some() {
        date.day() - 1
    } else {
        0
    };
    (
        f64::from(ql_time::days_in_month(date.year(), date.month()) - b),
        f64::from(b),
    )
}

#[derive(Clone, Copy)]
pub(crate) struct CpiReading<T> {
    pub(crate) level: T,
    unrounded: Wide,
}

impl<T: Real> CpiReading<T> {
    pub(crate) fn stated(level: T) -> Self {
        Self {
            level,
            unrounded: Wide::from_f64(level.val()),
        }
    }

    pub(crate) fn observe<E: From<DatedCpiError>>(
        obs: CpiObservation,
        contract: Date,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<Self, E> {
        let x = index.monthly_level(obs.first_month(), as_of, history, &mut forecast)?;
        let Some((month, _)) = obs.second_month() else {
            return Ok(Self::stated(x));
        };
        let y = index.monthly_level(month, as_of, history, forecast)?;
        let (a, b) = cpi_weights(contract, obs);
        let w = Wide::from_f64;
        let unrounded = (w(x.val()) * a + w(y.val()) * b) / (a + b);
        let level = T::lift_jet2_fn(
            &[x, y],
            unrounded.to_f64(),
            |i| w([a, b][i]) / (a + b),
            |_, _| Wide::ZERO,
        );
        if !level.all_lanes_finite() || level.val() <= 0. {
            return Err(DatedCpiError::InvalidLevel.into());
        }
        Ok(Self { level, unrounded })
    }

    pub(crate) fn growth(self, base: Self) -> T {
        let gap = self.level - base.level;
        let correction = self.unrounded - base.unrounded - Wide::from_f64(gap.val());
        (gap + correction.to_f64()) / base.level
    }
}

impl DatedCpiBond {
    /// Supply contractual accrual boundaries in the schedule; payment rolls
    /// do not shift the CPI observations. Ex-coupon dates are first detached dates.
    pub fn from_schedule(
        schedule: &Schedule,
        tenor: Period,
        pay: FixedBondPayments<'_>,
        terms: DatedCpiBondTerms,
    ) -> Result<Self, DatedCpiBondError> {
        if !terms.base_cpi.is_finite()
            || terms.base_cpi <= 0.
            || !terms.real_coupon_rate.is_finite()
        {
            return Err(DatedCpiBondError::InvalidTerms);
        }
        let rate = InterestRate::try_new(
            terms.real_coupon_rate,
            terms.accrual_clock.clone(),
            Compounding::Simple,
        )?;
        let real = DatedFixedBond::from_schedule(schedule, tenor, rate, terms.face, pay)?;
        let dates = schedule.dates();
        let mut observations: Vec<_> = dates[1..]
            .iter()
            .map(|&d| CpiObservation::resolve(d, terms.observation_lag_months, terms.interpolation))
            .collect::<Result<_, _>>()?;
        observations.push(*observations.last().ok_or(DatedCpiBondError::InvalidTerms)?);
        for (flow, obs) in real.cashflows().iter().zip(&observations) {
            if flow.payment_date <= terms.issue_date
                || obs.latest_month() > terms.index.availability_month(flow.payment_date)?
            {
                return Err(DatedCpiBondError::InvalidTerms);
            }
        }
        // The schedule builder uses the first accrual date as the issue date.
        // A linker can start accruing before or after it becomes tradable.
        let real = if terms.issue_date == dates[0] {
            real
        } else {
            DatedFixedBond::try_new(
                terms.issue_date,
                real.fixed_coupons().to_vec(),
                real.principal_payments().to_vec(),
            )?
        };
        Ok(Self {
            real,
            terms,
            accrual_start: dates[0],
            observations,
        })
    }
    pub fn terms(&self) -> &DatedCpiBondTerms {
        &self.terms
    }
    pub fn real_bond(&self) -> &DatedFixedBond {
        &self.real
    }
    pub fn real_cashflows(&self) -> &[YieldCashflow] {
        self.real.cashflows()
    }
    pub fn observations(&self) -> &[CpiObservation] {
        &self.observations
    }
    pub fn settlement_date(
        &self,
        as_of: Date,
        calendar: &BitsetCalendar,
        days: u32,
    ) -> Result<Date, DatedCpiBondError> {
        let lag = i32::try_from(days).map_err(|_| DatedCpiBondError::InvalidTerms)?;
        Ok(calendar
            .try_advance(
                as_of,
                Period::Days(lag),
                BusinessDayConvention::Following,
                false,
            )?
            .max(self.terms.issue_date))
    }
    fn tradable(&self, settlement: Date) -> bool {
        settlement >= self.terms.issue_date
            && self
                .real
                .cashflows()
                .last()
                .is_some_and(|f| f.payment_date > settlement)
    }
    fn validate_dates(
        &self,
        as_of: Date,
        discount_date: Date,
        dates: CpiBondDates,
    ) -> Result<(), DatedCpiBondError> {
        if dates.book < as_of
            || dates.book < discount_date
            || dates.settlement < dates.book
            || dates.settlement < self.terms.issue_date
        {
            return Err(DatedCpiBondError::InvalidTerms);
        }
        Ok(())
    }
    fn checked_ratio<T: Real>(&self, level: T) -> Option<T> {
        let ratio = level / self.terms.base_cpi;
        (ratio.all_lanes_finite() && ratio.val() > 0.).then_some(ratio)
    }
    pub fn index_ratio<T: Real, E: From<DatedCpiBondError> + From<DatedCpiError>>(
        &self,
        date: Date,
        as_of: Date,
        h: &MonthlyCpiHistory,
        forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        TapeScope::rollback_on_err(|| {
            let obs = CpiObservation::resolve(
                date,
                self.terms.observation_lag_months,
                self.terms.interpolation,
            )?;
            let level = obs.level(&self.terms.index, as_of, h, forecast)?;
            self.checked_ratio(level)
                .ok_or_else(|| DatedCpiBondError::InvalidValue.into())
        })
    }
    fn terminal_weights(&self) -> (f64, f64) {
        let end = self.real.fixed_coupons().last().unwrap().accrual_end;
        cpi_weights(end, *self.observations.last().unwrap())
    }

    fn cashflow_factor<T: Real, E: From<DatedCpiBondError> + From<DatedCpiError>>(
        &self,
        i: usize,
        as_of: Date,
        h: &MonthlyCpiHistory,
        forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        let obs = self.observations[i];
        let index = &self.terms.index;
        if self.terms.principal == CpiBondPrincipal::GrowthOnly
            && self.real.cashflows()[i].coupon.is_none()
        {
            let end = self.real.fixed_coupons().last().unwrap().accrual_end;
            let terminal = CpiReading::observe(obs, end, index, as_of, h, forecast)?;
            return Ok(terminal.growth(CpiReading::stated(T::from_f64(self.terms.base_cpi))));
        }
        let level = obs.level(index, as_of, h, forecast)?;
        self.checked_ratio(level)
            .ok_or_else(|| DatedCpiBondError::InvalidValue.into())
    }
    /// Unconditional single cashflow, without entitlement filtering.
    pub fn cashflow<T: Real, E: From<DatedCpiBondError> + From<DatedCpiError>>(
        &self,
        i: usize,
        as_of: Date,
        h: &MonthlyCpiHistory,
        forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<YieldCashflow<T>, E> {
        TapeScope::rollback_on_err(|| {
            let f = self
                .real
                .cashflows()
                .get(i)
                .ok_or(DatedCpiBondError::InvalidTerms)?;
            let amount = if f.amount == 0. {
                T::zero()
            } else {
                self.cashflow_factor(i, as_of, h, forecast)? * f.amount
            };
            if !amount.all_lanes_finite() {
                return Err(DatedCpiBondError::InvalidValue.into());
            }
            Ok(YieldCashflow {
                amount,
                payment_date: f.payment_date,
                coupon: f.coupon,
            })
        })
    }
    fn accrued<T: Real, E: From<DatedCpiBondError> + From<DatedCpiError>>(
        &self,
        settlement: Date,
        as_of: Date,
        h: &MonthlyCpiHistory,
        forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        let real = if settlement <= self.accrual_start {
            0.
        } else {
            self.real
                .accrued_per_100(settlement)
                .map_err(DatedCpiBondError::from)?
        };
        if real == 0. {
            return Ok(T::zero());
        }
        let v = self.index_ratio(settlement, as_of, h, forecast)? * real;
        if !v.all_lanes_finite() {
            return Err(DatedCpiBondError::InvalidValue.into());
        }
        Ok(v)
    }
    /// The pure monthly forecast is used only for CPI needed by an owned cashflow or by accrued.
    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        D: YieldTermStructure<T> + ?Sized,
        E: From<DatedCpiBondError> + From<DatedCpiError>,
    >(
        &self,
        as_of: Date,
        h: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: CpiBondDates,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<DatedCpiBondValue<T>, E> {
        TapeScope::rollback_on_err(|| {
            self.validate_dates(as_of, discount.reference_date(), dates)?;
            let (mut book_npv, mut settlement_value) = (T::zero(), T::zero());
            let (mut book_df, mut settle_df) = (None, None);
            for (i, &f) in self.real.cashflows().iter().enumerate() {
                let held = |cut, include| {
                    (f.payment_date > cut || include && f.payment_date == cut)
                        && !f.is_ex_coupon(cut)
                };
                let (b, s) = (
                    held(dates.book, dates.include_book_date_cash),
                    held(dates.settlement, false),
                );
                if !b && !s {
                    continue;
                }
                let amount = self.cashflow(i, as_of, h, &mut forecast)?.amount;
                for (active, total, cache, nv) in [
                    (b, &mut book_npv, &mut book_df, dates.book),
                    (s, &mut settlement_value, &mut settle_df, dates.settlement),
                ] {
                    if active {
                        let df = match cache {
                            Some(x) => x,
                            None => cache.insert(
                                CashflowDiscount::new(discount, discount_clock, nv)
                                    .map_err(DatedCpiBondError::from)?,
                            ),
                        };
                        *total +=
                            amount * df.at(f.payment_date).map_err(DatedCpiBondError::from)?;
                    }
                }
            }
            if !book_npv.all_lanes_finite() || !settlement_value.all_lanes_finite() {
                return Err(DatedCpiBondError::InvalidValue.into());
            }
            let nominal_quote = if self.tradable(dates.settlement) {
                Some(CpiBondQuote::new(
                    settlement_value / self.terms.face * 100.,
                    self.accrued(dates.settlement, as_of, h, forecast)?,
                )?)
            } else {
                None
            };
            Ok(DatedCpiBondValue {
                book_npv,
                settlement_value,
                nominal_quote,
            })
        })
    }
    /// Freeze nominal cash at this information date. A detached coupon remains
    /// a zero cashflow for stepwise yields but does not request its CPI fixing.
    pub fn project_settlement<T: Real, E: From<DatedCpiBondError> + From<DatedCpiError>>(
        &self,
        as_of: Date,
        settlement: Date,
        h: &MonthlyCpiHistory,
        forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<ProjectedCpiBond<T>, E> {
        self.project_settlement_with_accrual(as_of, settlement, h, true, forecast)
    }

    pub(crate) fn project_settlement_with_accrual<
        T: Real,
        E: From<DatedCpiBondError> + From<DatedCpiError>,
    >(
        &self,
        as_of: Date,
        settlement: Date,
        h: &MonthlyCpiHistory,
        include_accrued: bool,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<ProjectedCpiBond<T>, E> {
        TapeScope::rollback_on_err(|| {
            if settlement < as_of {
                return Err(DatedCpiBondError::InvalidTerms.into());
            }
            if !self.tradable(settlement) {
                return Err(DatedCpiBondError::NotTradable.into());
            }
            let mut flows = vec![];
            for (i, f) in self
                .real
                .cashflows()
                .iter()
                .enumerate()
                .filter(|(_, f)| f.payment_date > settlement)
            {
                flows.push(if !f.is_ex_coupon(settlement) {
                    self.cashflow(i, as_of, h, &mut forecast)?
                } else {
                    YieldCashflow {
                        payment_date: f.payment_date,
                        coupon: f.coupon,
                        amount: T::zero(),
                    }
                });
            }
            Ok(ProjectedCpiBond {
                flows,
                settlement,
                face: self.terms.face,
                accrued_per_100: if include_accrued {
                    self.accrued(settlement, as_of, h, forecast)?
                } else {
                    T::zero()
                },
            })
        })
    }
}
/// Frozen nominal indexed cashflows. Nominal yield is not a gilt real yield.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedCpiBond<T: Real = f64> {
    flows: Vec<YieldCashflow<T>>,
    settlement: Date,
    face: f64,
    accrued_per_100: T,
}
impl<T: Real> ProjectedCpiBond<T> {
    pub fn cashflows(&self) -> &[YieldCashflow<T>] {
        &self.flows
    }
    pub fn accrued_per_100(&self) -> T {
        self.accrued_per_100
    }
    pub fn price_at_nominal_yield(
        &self,
        y: &InterestRate<T>,
    ) -> Result<CpiBondQuote<T>, DatedCpiBondError> {
        TapeScope::rollback_on_err(|| {
            let pv = try_cashflows_npv_at_yield(
                &self.flows,
                y,
                self.settlement,
                self.settlement,
                false,
            )?;
            CpiBondQuote::new(pv / self.face * 100., self.accrued_per_100)
        })
    }
}
impl ProjectedCpiBond<f64> {
    /// Invert a nominal quote within the supplied yield bracket. Negative
    /// entitled payments do not ensure a unique IRR and are rejected.
    pub fn nominal_yield_from_price(
        &self,
        price: DatedBondPrice,
        dc: DayCounter,
        comp: Compounding,
        bracket: (f64, f64),
    ) -> Result<f64, DatedCpiBondError> {
        let target = match price {
            DatedBondPrice::Clean(p) => p + self.accrued_per_100,
            DatedBondPrice::Dirty(p) => p,
        };
        if self.flows.iter().any(|p| p.amount < 0.) {
            return Err(DatedCpiBondError::UnidentifiableYield);
        }
        crate::linker_real_yield::solve_linker_yield(
            target,
            bracket,
            |y| {
                self.price_at_nominal_yield(&InterestRate::try_new(y, dc.clone(), comp)?)
                    .map(|p| p.dirty_per_100)
            },
            || DatedCpiBondError::UnidentifiableYield,
        )
    }
}

mod income_source;
