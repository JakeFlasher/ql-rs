//! Dated periodic CPI-linked coupons, capped/floored CPI coupons, stripped embedded
//! CPI options, Black/Bachelier CPI coupon pricers, and CPI legs.
//!
//! Matches QuantLib `CPICoupon`, `CPICouponPricer`, `CPILeg`, and `StrippedCappedFlooredCoupon`
//! while extending cleanly to geared/spreaded periodic coupons `(gearing * r_real * I(t_k)/I_base + spread) * tau * notional`,
//! both fixed-base and period-over-period reset (`I(t_k)/I(t_{k-1})`) indexation, ex-coupon dates,
//! and cap/floor strikes on either the scaled coupon rate or the CPI index ratio.

use crate::{
    CpiInterpolation, CpiObservation, CpiRatioVolModel, DatedCpiError, ForwardCpiCapFloorError,
    ForwardCpiCorrelation, ForwardCpiLifecycleRegime, MonthlyCpiHistory, MonthlyCpiIndex,
    MonthlyZeroError, compute_term_forward_std_dev, cpi_vol_observation_date, observation_is_fixed,
};
use ql_ad::{Real, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, SwapPayment, SwapValuationDates, YieldTermStructure,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError,
};
use ql_vol::OptionletError;
use thiserror::Error;

/// Denominator CPI convention for [`DatedCpiCoupon`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiCouponBase<T> {
    /// Fixed contractual base CPI level $I_{\text{base}} > 0$.
    FixedBase(T),
    /// Contractual base date resolved with the coupon's `lag_months` and `interpolation`.
    ContractBaseDate(Date),
    /// Already-lagged base fixing date resolved with `0` lag and the coupon's `interpolation`,
    /// matching QuantLib `CPILeg::withBaseDate`.
    FixingBaseDate(Date),
    /// Period-over-period reset $I(t_k) / I(t_{k-1})$ from `accrual_start` to `accrual_end`.
    PeriodReset,
}

/// Strike domain for [`CappedFlooredCpiCoupon`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpiCouponStrikeMode {
    /// Strikes clamp the scaled coupon rate `gearing * r_real * (I(t_k)/I_base) + spread`.
    CouponRate,
    /// Strikes clamp the CPI index ratio `I(t_k)/I_base` directly (matching QuantLib `CPICouponPricer`).
    IndexRatio,
}

/// Terminal principal convention on [`DatedCpiLeg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpiLegRedemption {
    /// No terminal principal flow (periodic coupons only).
    None,
    /// Pay `notional * I(T_end) / I_base` (`subtractInflationNominal = false`).
    Full,
    /// Pay `notional * (I(T_end) / I_base - 1)` (`subtractInflationNominal = true`).
    GrowthOnly,
}

/// Optional ex-coupon roll convention matching QuantLib `CPILeg::withExCouponPeriod`.
#[derive(Clone, Copy, Debug)]
pub struct CpiExCouponSpec<'a> {
    pub calendar: &'a BitsetCalendar,
    pub period: Period,
    pub convention: BusinessDayConvention,
    pub end_of_month: bool,
}

#[derive(Debug, Error)]
pub enum DatedCpiCouponError {
    #[error("invalid CPI coupon or CPI leg terms")]
    InvalidTerms,
    #[error("invalid valuation, settlement, or volatility base dates")]
    InvalidDates,
    #[error("CPI observation is not published by its payment date")]
    UnpublishedAtPayment,
    #[error("unrepresentable CPI coupon or leg valuation")]
    InvalidValue,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    ForwardOption(#[from] ForwardCpiCapFloorError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    ZeroCurve(#[from] MonthlyZeroError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

#[derive(Clone, Debug)]
pub struct DatedCpiCouponTerms<T> {
    pub payment_date: Date,
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub reference_start: Option<Date>,
    pub reference_end: Option<Date>,
    pub ex_coupon_date: Option<Date>,
    pub day_counter: DayCounter,
    pub lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub base: CpiCouponBase<T>,
    pub notional: T,
    pub real_rate: T,
    pub gearing: T,
    pub spread: T,
}

#[derive(Clone, Debug)]
pub struct DatedCpiCoupon<T> {
    payment_date: Date,
    accrual_start: Date,
    accrual_end: Date,
    reference_start: Date,
    reference_end: Date,
    ex_coupon_date: Option<Date>,
    day_counter: DayCounter,
    accrual_fraction: f64,
    lag_months: u32,
    interpolation: CpiInterpolation,
    base: CpiCouponBase<T>,
    start_obs: Option<CpiObservation>,
    end_obs: CpiObservation,
    vol_start_date: Option<Date>,
    vol_end_date: Date,
    notional: T,
    real_rate: T,
    gearing: T,
    spread: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCpiCouponValue<T> {
    pub base_cpi: Option<T>,
    pub end_cpi: Option<T>,
    pub index_ratio: Option<T>,
    pub rate: Option<T>,
    pub regime: ForwardCpiLifecycleRegime,
    pub npv: T,
}

fn resolve_base_obs<T: Real>(
    base: CpiCouponBase<T>,
    accrual_start: Date,
    lag_months: u32,
    interpolation: CpiInterpolation,
) -> Result<(Option<CpiObservation>, Option<Date>), DatedCpiCouponError> {
    match base {
        CpiCouponBase::FixedBase(b) => {
            if !b.all_lanes_finite() || b.val() <= 0. {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            Ok((None, None))
        }
        CpiCouponBase::ContractBaseDate(d) => {
            let obs = CpiObservation::resolve(d, lag_months, interpolation)?;
            let vd = cpi_vol_observation_date(d, lag_months, interpolation)?;
            Ok((Some(obs), Some(vd)))
        }
        CpiCouponBase::FixingBaseDate(d) => {
            let obs = CpiObservation::resolve(d, 0, interpolation)?;
            let vd = cpi_vol_observation_date(d, 0, interpolation)?;
            Ok((Some(obs), Some(vd)))
        }
        CpiCouponBase::PeriodReset => {
            let obs = CpiObservation::resolve(accrual_start, lag_months, interpolation)?;
            let vd = cpi_vol_observation_date(accrual_start, lag_months, interpolation)?;
            Ok((Some(obs), Some(vd)))
        }
    }
}

impl<T: Real> DatedCpiCoupon<T> {
    pub fn new(
        index: &MonthlyCpiIndex,
        terms: DatedCpiCouponTerms<T>,
    ) -> Result<Self, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            let ref_start = terms.reference_start.unwrap_or(terms.accrual_start);
            let ref_end = terms.reference_end.unwrap_or(terms.accrual_end);
            if terms.accrual_start >= terms.accrual_end
                || terms.payment_date <= terms.accrual_start
                || ref_start >= ref_end
                || terms
                    .ex_coupon_date
                    .is_some_and(|ex| ex > terms.payment_date)
                || !terms.notional.all_lanes_finite()
                || terms.notional.val() <= 0.
                || !terms.real_rate.all_lanes_finite()
                || !terms.gearing.all_lanes_finite()
                || !terms.spread.all_lanes_finite()
            {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            let tau = terms.day_counter.year_fraction(
                terms.accrual_start,
                terms.accrual_end,
                Some(ref_start),
                Some(ref_end),
            );
            if !tau.is_finite() || tau <= 0. {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            let avail = index.availability_month(terms.payment_date)?;
            let end_obs =
                CpiObservation::resolve(terms.accrual_end, terms.lag_months, terms.interpolation)?;
            if end_obs.latest_month() > avail {
                return Err(DatedCpiCouponError::UnpublishedAtPayment);
            }
            let vol_end_date =
                cpi_vol_observation_date(terms.accrual_end, terms.lag_months, terms.interpolation)?;
            let (start_obs, vol_start_date) = resolve_base_obs(
                terms.base,
                terms.accrual_start,
                terms.lag_months,
                terms.interpolation,
            )?;
            if let Some(s_obs) = start_obs
                && (s_obs.latest_month() > avail
                    || s_obs.first_month() > end_obs.first_month()
                    || s_obs.latest_month() > end_obs.latest_month())
            {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            Ok(Self {
                payment_date: terms.payment_date,
                accrual_start: terms.accrual_start,
                accrual_end: terms.accrual_end,
                reference_start: ref_start,
                reference_end: ref_end,
                ex_coupon_date: terms.ex_coupon_date,
                day_counter: terms.day_counter,
                accrual_fraction: tau,
                lag_months: terms.lag_months,
                interpolation: terms.interpolation,
                base: terms.base,
                start_obs,
                end_obs,
                vol_start_date,
                vol_end_date,
                notional: terms.notional,
                real_rate: terms.real_rate,
                gearing: terms.gearing,
                spread: terms.spread,
            })
        })
    }

    pub fn payment_date(&self) -> Date {
        self.payment_date
    }
    pub fn accrual_start(&self) -> Date {
        self.accrual_start
    }
    pub fn accrual_end(&self) -> Date {
        self.accrual_end
    }
    pub fn reference_start(&self) -> Date {
        self.reference_start
    }
    pub fn reference_end(&self) -> Date {
        self.reference_end
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        self.ex_coupon_date
    }
    pub fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual_fraction
    }
    pub fn lag_months(&self) -> u32 {
        self.lag_months
    }
    pub fn interpolation(&self) -> CpiInterpolation {
        self.interpolation
    }
    pub fn base(&self) -> CpiCouponBase<T> {
        self.base
    }
    pub fn start_observation(&self) -> Option<CpiObservation> {
        self.start_obs
    }
    pub fn end_observation(&self) -> CpiObservation {
        self.end_obs
    }
    pub fn vol_start_date(&self) -> Option<Date> {
        self.vol_start_date
    }
    pub fn vol_end_date(&self) -> Date {
        self.vol_end_date
    }
    pub fn notional(&self) -> T {
        self.notional
    }
    pub fn real_rate(&self) -> T {
        self.real_rate
    }
    pub fn gearing(&self) -> T {
        self.gearing
    }
    pub fn spread(&self) -> T {
        self.spread
    }
    pub fn scaled_real_rate(&self) -> T {
        self.gearing * self.real_rate
    }

    pub fn entitled_at(&self, dates: SwapValuationDates) -> bool {
        dates.entitled(self.payment_date)
            && self.ex_coupon_date.is_none_or(|ex| dates.settlement < ex)
    }

    pub fn regime(
        &self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
    ) -> Result<ForwardCpiLifecycleRegime, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            let s_fixed = match self.start_obs {
                None => true,
                Some(obs) => observation_is_fixed(obs, index, as_of, history)?,
            };
            let e_fixed = observation_is_fixed(self.end_obs, index, as_of, history)?;
            Ok(if s_fixed && e_fixed {
                ForwardCpiLifecycleRegime::Historical
            } else if s_fixed {
                ForwardCpiLifecycleRegime::SpotBase
            } else {
                ForwardCpiLifecycleRegime::ForwardStarting
            })
        })
    }

    pub(crate) fn resolve_levels(
        &self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        regime: ForwardCpiLifecycleRegime,
        mut forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<(T, T), DatedCpiCouponError> {
        let base_cpi = match (self.base, self.start_obs) {
            (CpiCouponBase::FixedBase(b), _) => b,
            (_, Some(obs)) => match regime {
                ForwardCpiLifecycleRegime::Historical | ForwardCpiLifecycleRegime::SpotBase => obs
                    .level(index, as_of, history, |_| {
                        Err(DatedCpiCouponError::InvalidTerms)
                    })?,
                ForwardCpiLifecycleRegime::ForwardStarting => {
                    obs.level(index, as_of, history, &mut forecast_cpi)?
                }
            },
            _ => unreachable!(),
        };
        let end_cpi = match regime {
            ForwardCpiLifecycleRegime::Historical => {
                self.end_obs.level(index, as_of, history, |_| {
                    Err(DatedCpiCouponError::InvalidTerms)
                })?
            }
            ForwardCpiLifecycleRegime::SpotBase | ForwardCpiLifecycleRegime::ForwardStarting => {
                self.end_obs
                    .level(index, as_of, history, &mut forecast_cpi)?
            }
        };
        Ok((base_cpi, end_cpi))
    }

    pub fn index_ratio_at(
        &self,
        date: Date,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        mut forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<T, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            let i0 = match (self.base, self.start_obs) {
                (CpiCouponBase::FixedBase(b), _) => b,
                (_, Some(obs)) => obs.level(index, as_of, history, &mut forecast_cpi)?,
                _ => unreachable!(),
            };
            let obs_d = CpiObservation::resolve(date, self.lag_months, self.interpolation)?;
            let i1 = obs_d.level(index, as_of, history, &mut forecast_cpi)?;
            let ratio = i1 / i0;
            (ratio.all_lanes_finite() && ratio.val() > 0.)
                .then_some(ratio)
                .ok_or(DatedCpiCouponError::InvalidValue)
        })
    }

    /// Signed accrued coupon cash on `settlement`, returning negative ex-coupon accrual
    /// when `settlement >= ex_coupon_date` and `settlement < accrual_end`, matching
    /// QuantLib `CPICoupon::accruedAmount`.
    pub fn accrued_amount(
        &self,
        settlement: Date,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<T, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            let Some(signed_tau) = ql_curves::ex_coupon_accrual_fraction(
                settlement,
                self.accrual_start,
                self.accrual_end,
                self.payment_date,
                self.ex_coupon_date,
                &self.day_counter,
                (self.reference_start, self.reference_end),
            )
            .map_err(|_| DatedCpiCouponError::InvalidDates)?
            else {
                return Ok(T::zero());
            };
            let ratio = self.index_ratio_at(settlement, index, as_of, history, forecast_cpi)?;
            let rate = (self.gearing * self.real_rate).mul_add(ratio, self.spread);
            let amt = self.notional * rate * signed_tau;
            amt.all_lanes_finite()
                .then_some(amt)
                .ok_or(DatedCpiCouponError::InvalidValue)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<DatedCpiCouponValue<T>, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(DatedCpiCouponError::InvalidDates);
            }
            let regime = self.regime(index, as_of, history)?;
            if !self.entitled_at(dates) {
                return Ok(DatedCpiCouponValue {
                    base_cpi: None,
                    end_cpi: None,
                    index_ratio: None,
                    rate: None,
                    regime,
                    npv: T::zero(),
                });
            }
            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                .at(self.payment_date)?;
            let (base_cpi, end_cpi) =
                self.resolve_levels(index, as_of, history, regime, forecast_cpi)?;
            let ratio = end_cpi / base_cpi;
            let rate = (self.gearing * self.real_rate).mul_add(ratio, self.spread);
            let npv = self.notional * (df * self.accrual_fraction) * rate;
            if ![base_cpi, end_cpi, ratio, rate, npv]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(DatedCpiCouponError::InvalidValue);
            }
            Ok(DatedCpiCouponValue {
                base_cpi: Some(base_cpi),
                end_cpi: Some(end_cpi),
                index_ratio: Some(ratio),
                rate: Some(rate),
                regime,
                npv,
            })
        })
    }
}

/// Pricer interface for CPI ratio caplets and floorlets embedded in [`CappedFlooredCpiCoupon`].
pub trait CpiCouponPricer<T: Real> {
    /// Evaluate an undiscounted unit option on the CPI index ratio $R = I(t_k) / I_{\text{base}}$,
    /// returning `(adjusted_forward_ratio, ratio_option_rate, total_variance)`.
    fn price_ratio_option(
        &self,
        regime: ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError>;
}

/// Black / displaced-Black CPI coupon pricer matching QuantLib `CPICouponPricer` with
/// Black76 (or displaced Black) optionlet dynamics on $I(t_k)/I_{\text{base}}$.
#[derive(Clone, Debug)]
pub struct BlackCpiCouponPricer<T: Real, V> {
    vol_base_date: Date,
    vol_clock: DayCounter,
    shift: T,
    correlation: ForwardCpiCorrelation<T>,
    vol: V,
}

impl<T: Real, V: Fn(Date, T) -> Result<T, OptionletError>> BlackCpiCouponPricer<T, V> {
    pub fn new(vol_base_date: Date, vol_clock: DayCounter, vol: V) -> Self {
        Self {
            vol_base_date,
            vol_clock,
            shift: T::zero(),
            correlation: ForwardCpiCorrelation::IndependentIncrements,
            vol,
        }
    }

    pub fn with_shift(mut self, shift: T) -> Self {
        self.shift = shift;
        self
    }

    pub fn with_correlation(mut self, correlation: ForwardCpiCorrelation<T>) -> Self {
        self.correlation = correlation;
        self
    }

    pub fn vol_base_date(&self) -> Date {
        self.vol_base_date
    }
    pub fn vol_clock(&self) -> &DayCounter {
        &self.vol_clock
    }
    pub fn shift(&self) -> T {
        self.shift
    }
}

impl<T: Real> BlackCpiCouponPricer<T, fn(Date, T) -> Result<T, OptionletError>> {
    pub fn constant(
        vol_base_date: Date,
        vol_clock: DayCounter,
        constant_vol: T,
    ) -> BlackCpiCouponPricer<T, impl Fn(Date, T) -> Result<T, OptionletError> + Clone> {
        BlackCpiCouponPricer::new(vol_base_date, vol_clock, move |_, _| Ok(constant_vol))
    }
}

impl<T: Real, V: Fn(Date, T) -> Result<T, OptionletError>> CpiCouponPricer<T>
    for BlackCpiCouponPricer<T, V>
{
    fn price_ratio_option(
        &self,
        regime: ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        let model = if self.shift.val() == 0. && !self.shift.has_nonzero_derivative_lanes() {
            CpiRatioVolModel::Black
        } else {
            CpiRatioVolModel::ShiftedBlack { shift: self.shift }
        };
        price_ratio_option_with_model(
            regime,
            raw_forward_ratio,
            ratio_strike,
            is_call,
            vol_start_date,
            vol_end_date,
            self.vol_base_date,
            &self.vol_clock,
            self.correlation,
            model,
            &self.vol,
        )
    }
}

impl<T: Real, P: CpiCouponPricer<T> + ?Sized> CpiCouponPricer<T> for &P {
    fn price_ratio_option(
        &self,
        regime: ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        (**self).price_ratio_option(
            regime,
            raw_forward_ratio,
            ratio_strike,
            is_call,
            vol_start_date,
            vol_end_date,
        )
    }
}

/// Bachelier (normal) CPI coupon pricer on $I(t_k)/I_{\text{base}}$.
#[derive(Clone, Debug)]
pub struct BachelierCpiCouponPricer<T: Real, V> {
    vol_base_date: Date,
    vol_clock: DayCounter,
    correlation: ForwardCpiCorrelation<T>,
    vol: V,
}

impl<T: Real, V: Fn(Date, T) -> Result<T, OptionletError>> BachelierCpiCouponPricer<T, V> {
    pub fn new(vol_base_date: Date, vol_clock: DayCounter, vol: V) -> Self {
        Self {
            vol_base_date,
            vol_clock,
            correlation: ForwardCpiCorrelation::IndependentIncrements,
            vol,
        }
    }

    pub fn with_correlation(mut self, correlation: ForwardCpiCorrelation<T>) -> Self {
        self.correlation = correlation;
        self
    }

    pub fn vol_base_date(&self) -> Date {
        self.vol_base_date
    }
    pub fn vol_clock(&self) -> &DayCounter {
        &self.vol_clock
    }
}

impl<T: Real> BachelierCpiCouponPricer<T, fn(Date, T) -> Result<T, OptionletError>> {
    pub fn constant(
        vol_base_date: Date,
        vol_clock: DayCounter,
        constant_vol: T,
    ) -> BachelierCpiCouponPricer<T, impl Fn(Date, T) -> Result<T, OptionletError> + Clone> {
        BachelierCpiCouponPricer::new(vol_base_date, vol_clock, move |_, _| Ok(constant_vol))
    }
}

impl<T: Real, V: Fn(Date, T) -> Result<T, OptionletError>> CpiCouponPricer<T>
    for BachelierCpiCouponPricer<T, V>
{
    fn price_ratio_option(
        &self,
        regime: ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        price_ratio_option_with_model(
            regime,
            raw_forward_ratio,
            ratio_strike,
            is_call,
            vol_start_date,
            vol_end_date,
            self.vol_base_date,
            &self.vol_clock,
            self.correlation,
            CpiRatioVolModel::Bachelier,
            &self.vol,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn price_ratio_option_with_model<T: Real>(
    regime: ForwardCpiLifecycleRegime,
    raw_forward_ratio: T,
    ratio_strike: T,
    is_call: bool,
    vol_start_date: Option<Date>,
    vol_end_date: Date,
    vol_base_date: Date,
    vol_clock: &DayCounter,
    correlation: ForwardCpiCorrelation<T>,
    model: CpiRatioVolModel<T>,
    vol: &impl Fn(Date, T) -> Result<T, OptionletError>,
) -> Result<(T, T, T), DatedCpiCouponError> {
    if regime == ForwardCpiLifecycleRegime::Historical {
        let diff = raw_forward_ratio - ratio_strike;
        let opt = (if is_call { diff } else { -diff }).max_val(T::zero());
        return Ok((raw_forward_ratio, opt, T::zero()));
    }
    let t_end = vol_clock
        .year_fraction(vol_base_date, vol_end_date, None, None)
        .max(0.);
    let t_start = match (regime, vol_start_date) {
        (ForwardCpiLifecycleRegime::ForwardStarting, Some(vs)) => vol_clock
            .year_fraction(vol_base_date, vs, None, None)
            .max(0.),
        _ => 0.,
    };
    let s_start = if t_start > 0. {
        vol(vol_start_date.unwrap(), ratio_strike)?
    } else {
        T::zero()
    };
    let s_end = if t_end > 0. {
        vol(vol_end_date, ratio_strike)?
    } else {
        T::zero()
    };
    let (std_dev, var, jensen) =
        compute_term_forward_std_dev(s_start, t_start, s_end, t_end, correlation, model)?;
    let fwd = match (jensen, model) {
        (Some(jf), CpiRatioVolModel::Black) => raw_forward_ratio * jf,
        (Some(jf), CpiRatioVolModel::ShiftedBlack { shift }) => {
            (raw_forward_ratio + shift) * jf - shift
        }
        _ => raw_forward_ratio,
    };
    let diff = fwd - ratio_strike;
    let opt = model.unit_price_with_std_dev(fwd, ratio_strike, diff, std_dev, is_call)?;
    Ok((fwd, opt, var))
}

/// Dated periodic CPI coupon with optional cap and/or floor on either the scaled coupon rate
/// or the CPI index ratio.
#[derive(Clone, Debug)]
pub struct CappedFlooredCpiCoupon<T> {
    underlying: DatedCpiCoupon<T>,
    cap: Option<T>,
    floor: Option<T>,
    strike_mode: CpiCouponStrikeMode,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CappedFlooredCpiCouponValue<T> {
    pub index_ratio: Option<T>,
    pub vanilla_rate: Option<T>,
    pub caplet_rate: Option<T>,
    pub floorlet_rate: Option<T>,
    pub effective_rate: Option<T>,
    pub regime: ForwardCpiLifecycleRegime,
    pub vanilla_npv: T,
    pub npv: T,
}

impl<T: Real> CappedFlooredCpiCoupon<T> {
    pub fn new(
        underlying: DatedCpiCoupon<T>,
        cap: Option<T>,
        floor: Option<T>,
        strike_mode: CpiCouponStrikeMode,
    ) -> Result<Self, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            if cap.is_some_and(|c| !c.all_lanes_finite())
                || floor.is_some_and(|f| !f.all_lanes_finite())
                || cap.zip(floor).is_some_and(|(c, f)| c.val() < f.val())
            {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            if strike_mode == CpiCouponStrikeMode::IndexRatio
                && (cap.is_some_and(|c| c.val() <= 0.) || floor.is_some_and(|f| f.val() < 0.))
            {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            Ok(Self {
                underlying,
                cap,
                floor,
                strike_mode,
            })
        })
    }

    pub fn vanilla(underlying: DatedCpiCoupon<T>) -> Self {
        Self {
            underlying,
            cap: None,
            floor: None,
            strike_mode: CpiCouponStrikeMode::CouponRate,
        }
    }

    pub fn underlying(&self) -> &DatedCpiCoupon<T> {
        &self.underlying
    }
    pub fn cap(&self) -> Option<T> {
        self.cap
    }
    pub fn floor(&self) -> Option<T> {
        self.floor
    }
    pub fn strike_mode(&self) -> CpiCouponStrikeMode {
        self.strike_mode
    }
    pub fn is_capped(&self) -> bool {
        self.cap.is_some()
    }
    pub fn is_floored(&self) -> bool {
        self.floor.is_some()
    }
    pub fn is_collared(&self) -> bool {
        self.cap.is_some() && self.floor.is_some()
    }

    pub fn effective_ratio_cap(&self) -> Option<T> {
        match self.strike_mode {
            CpiCouponStrikeMode::IndexRatio => self.cap,
            CpiCouponStrikeMode::CouponRate => {
                let alpha = self.underlying.scaled_real_rate();
                (alpha.val() != 0.).then(|| {
                    let target = if alpha.val() > 0. {
                        self.cap?
                    } else {
                        self.floor?
                    };
                    Some((target - self.underlying.spread()) / alpha)
                })?
            }
        }
    }

    pub fn effective_ratio_floor(&self) -> Option<T> {
        match self.strike_mode {
            CpiCouponStrikeMode::IndexRatio => self.floor,
            CpiCouponStrikeMode::CouponRate => {
                let alpha = self.underlying.scaled_real_rate();
                (alpha.val() != 0.).then(|| {
                    let target = if alpha.val() > 0. {
                        self.floor?
                    } else {
                        self.cap?
                    };
                    Some((target - self.underlying.spread()) / alpha)
                })?
            }
        }
    }

    pub fn stripped(&self) -> StrippedCappedFlooredCpiCoupon<T> {
        StrippedCappedFlooredCpiCoupon {
            underlying: self.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        pricer: &impl CpiCouponPricer<T>,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<CappedFlooredCpiCouponValue<T>, DatedCpiCouponError> {
        self.price_with_ratio_override(
            index,
            as_of,
            history,
            discount,
            discount_clock,
            dates,
            pricer,
            None,
            forecast_cpi,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_with_ratio_override<D: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        pricer: &impl CpiCouponPricer<T>,
        uncapped_ratio_override: Option<T>,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<CappedFlooredCpiCouponValue<T>, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(DatedCpiCouponError::InvalidDates);
            }
            let u = &self.underlying;
            let regime = u.regime(index, as_of, history)?;
            if !u.entitled_at(dates) {
                return Ok(CappedFlooredCpiCouponValue {
                    index_ratio: None,
                    vanilla_rate: None,
                    caplet_rate: None,
                    floorlet_rate: None,
                    effective_rate: None,
                    regime,
                    vanilla_npv: T::zero(),
                    npv: T::zero(),
                });
            }
            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                .at(u.payment_date)?;
            let scale = u.notional * (df * u.accrual_fraction);
            let raw_ratio = if !self.is_capped() && !self.is_floored() {
                if let Some(r) = uncapped_ratio_override {
                    if !r.all_lanes_finite() || r.val() <= 0. {
                        return Err(DatedCpiCouponError::InvalidValue);
                    }
                    r
                } else {
                    let (base_cpi, end_cpi) =
                        u.resolve_levels(index, as_of, history, regime, forecast_cpi)?;
                    end_cpi / base_cpi
                }
            } else {
                let (base_cpi, end_cpi) =
                    u.resolve_levels(index, as_of, history, regime, forecast_cpi)?;
                end_cpi / base_cpi
            };
            let alpha = u.scaled_real_rate();
            let spread = u.spread;
            let zero_alpha = alpha.val() == 0. && !alpha.has_nonzero_derivative_lanes();

            let (fwd_ratio, caplet_rate, floorlet_rate) = if !self.is_capped() && !self.is_floored()
            {
                (raw_ratio, T::zero(), T::zero())
            } else if zero_alpha {
                match self.strike_mode {
                    CpiCouponStrikeMode::IndexRatio => (raw_ratio, T::zero(), T::zero()),
                    CpiCouponStrikeMode::CouponRate => {
                        let c_opt = self
                            .cap
                            .map_or_else(T::zero, |c| (spread - c).max_val(T::zero()));
                        let f_opt = self
                            .floor
                            .map_or_else(T::zero, |f| (f - spread).max_val(T::zero()));
                        (raw_ratio, c_opt, f_opt)
                    }
                }
            } else if u.start_obs.is_some() && u.start_obs == Some(u.end_obs) {
                // Identical start and end observations fix R == 1 deterministically.
                let van = alpha + spread;
                let (c_opt, f_opt) = match self.strike_mode {
                    CpiCouponStrikeMode::CouponRate => (
                        self.cap
                            .map_or_else(T::zero, |c| (van - c).max_val(T::zero())),
                        self.floor
                            .map_or_else(T::zero, |f| (f - van).max_val(T::zero())),
                    ),
                    CpiCouponStrikeMode::IndexRatio => (
                        self.cap
                            .map_or_else(T::zero, |kc| alpha * (T::one() - kc).max_val(T::zero())),
                        self.floor
                            .map_or_else(T::zero, |kf| alpha * (kf - T::one()).max_val(T::zero())),
                    ),
                };
                (T::one(), c_opt, f_opt)
            } else {
                match self.strike_mode {
                    CpiCouponStrikeMode::CouponRate => {
                        let mut adj_ratio = raw_ratio;
                        let c_rate = match self.cap {
                            None => T::zero(),
                            Some(c) => {
                                let k_eff = (c - spread) / alpha;
                                if !k_eff.all_lanes_finite() {
                                    return Err(DatedCpiCouponError::InvalidTerms);
                                }
                                let is_call = alpha.val() > 0.;
                                let (adj, unit, _) = pricer.price_ratio_option(
                                    regime,
                                    raw_ratio,
                                    k_eff,
                                    is_call,
                                    u.vol_start_date,
                                    u.vol_end_date,
                                )?;
                                adj_ratio = adj;
                                alpha.abs() * unit
                            }
                        };
                        let f_rate = match self.floor {
                            None => T::zero(),
                            Some(f) => {
                                let k_eff = (f - spread) / alpha;
                                if !k_eff.all_lanes_finite() {
                                    return Err(DatedCpiCouponError::InvalidTerms);
                                }
                                let is_call = alpha.val() < 0.;
                                let (adj, unit, _) = pricer.price_ratio_option(
                                    regime,
                                    raw_ratio,
                                    k_eff,
                                    is_call,
                                    u.vol_start_date,
                                    u.vol_end_date,
                                )?;
                                adj_ratio = adj;
                                alpha.abs() * unit
                            }
                        };
                        (adj_ratio, c_rate, f_rate)
                    }
                    CpiCouponStrikeMode::IndexRatio => {
                        let mut adj_ratio = raw_ratio;
                        let c_rate = match self.cap {
                            None => T::zero(),
                            Some(kc) => {
                                let (adj, unit, _) = pricer.price_ratio_option(
                                    regime,
                                    raw_ratio,
                                    kc,
                                    true,
                                    u.vol_start_date,
                                    u.vol_end_date,
                                )?;
                                adj_ratio = adj;
                                alpha * unit
                            }
                        };
                        let f_rate = match self.floor {
                            None => T::zero(),
                            Some(kf) => {
                                let (adj, unit, _) = pricer.price_ratio_option(
                                    regime,
                                    raw_ratio,
                                    kf,
                                    false,
                                    u.vol_start_date,
                                    u.vol_end_date,
                                )?;
                                adj_ratio = adj;
                                alpha * unit
                            }
                        };
                        (adj_ratio, c_rate, f_rate)
                    }
                }
            };

            let vanilla_rate = alpha.mul_add(fwd_ratio, spread);
            let effective_rate = vanilla_rate + floorlet_rate - caplet_rate;
            let vanilla_npv = scale * vanilla_rate;
            let npv = scale * effective_rate;
            if ![
                fwd_ratio,
                vanilla_rate,
                caplet_rate,
                floorlet_rate,
                effective_rate,
                vanilla_npv,
                npv,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            {
                return Err(DatedCpiCouponError::InvalidValue);
            }
            Ok(CappedFlooredCpiCouponValue {
                index_ratio: Some(fwd_ratio),
                vanilla_rate: Some(vanilla_rate),
                caplet_rate: Some(caplet_rate),
                floorlet_rate: Some(floorlet_rate),
                effective_rate: Some(effective_rate),
                regime,
                vanilla_npv,
                npv,
            })
        })
    }
}

/// Extracts the embedded CPI optionlet from [`CappedFlooredCpiCoupon`], matching
/// QuantLib `StrippedCappedFlooredCoupon`:
/// - Cap-only -> long caplet (`+caplet_rate`);
/// - Floor-only -> long floorlet (`+floorlet_rate`);
/// - Collared -> embedded collar (`floorlet_rate - caplet_rate`, so `vanilla + stripped == collared`).
#[derive(Clone, Debug)]
pub struct StrippedCappedFlooredCpiCoupon<T> {
    underlying: CappedFlooredCpiCoupon<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrippedCappedFlooredCpiCouponValue<T> {
    pub rate: Option<T>,
    pub caplet_rate: Option<T>,
    pub floorlet_rate: Option<T>,
    pub regime: ForwardCpiLifecycleRegime,
    pub caplet_npv: T,
    pub floorlet_npv: T,
    pub npv: T,
}

impl<T: Real> StrippedCappedFlooredCpiCoupon<T> {
    pub fn new(underlying: CappedFlooredCpiCoupon<T>) -> Self {
        Self { underlying }
    }

    pub fn underlying(&self) -> &CappedFlooredCpiCoupon<T> {
        &self.underlying
    }
    pub fn is_cap(&self) -> bool {
        self.underlying.is_capped()
    }
    pub fn is_floor(&self) -> bool {
        self.underlying.is_floored()
    }
    pub fn is_collar(&self) -> bool {
        self.underlying.is_collared()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        pricer: &impl CpiCouponPricer<T>,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<StrippedCappedFlooredCpiCouponValue<T>, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            let v = self.underlying.price(
                index,
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                pricer,
                forecast_cpi,
            )?;
            let Some((c_rate, f_rate)) = v.caplet_rate.zip(v.floorlet_rate) else {
                return Ok(StrippedCappedFlooredCpiCouponValue {
                    rate: None,
                    caplet_rate: None,
                    floorlet_rate: None,
                    regime: v.regime,
                    caplet_npv: T::zero(),
                    floorlet_npv: T::zero(),
                    npv: T::zero(),
                });
            };
            let u = self.underlying.underlying();
            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                .at(u.payment_date)?;
            let scale = u.notional * (df * u.accrual_fraction);
            let stripped_rate = if self.is_collar() {
                f_rate - c_rate
            } else {
                f_rate + c_rate
            };
            let caplet_npv = scale * c_rate;
            let floorlet_npv = scale * f_rate;
            let npv = scale * stripped_rate;
            if ![stripped_rate, caplet_npv, floorlet_npv, npv]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(DatedCpiCouponError::InvalidValue);
            }
            Ok(StrippedCappedFlooredCpiCouponValue {
                rate: Some(stripped_rate),
                caplet_rate: Some(c_rate),
                floorlet_rate: Some(f_rate),
                regime: v.regime,
                caplet_npv,
                floorlet_npv,
                npv,
            })
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DatedCpiPrincipalFlow<T> {
    pub(crate) payment_date: Date,
    pub(crate) notional: T,
    pub(crate) base: CpiCouponBase<T>,
    pub(crate) start_obs: Option<CpiObservation>,
    pub(crate) end_obs: CpiObservation,
    pub(crate) growth_only: bool,
}

pub struct DatedCpiLegTerms<'a, T> {
    pub index: MonthlyCpiIndex,
    pub tenor: Period,
    pub day_counter: DayCounter,
    pub payment: SwapPayment<'a>,
    pub ex_coupon: Option<CpiExCouponSpec<'a>>,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
    pub base: CpiCouponBase<T>,
    pub notionals: Vec<T>,
    pub real_rates: Vec<T>,
    pub gearings: Vec<T>,
    pub spreads: Vec<T>,
    pub caps: Vec<Option<T>>,
    pub floors: Vec<Option<T>>,
    pub strike_mode: CpiCouponStrikeMode,
    pub redemption: CpiLegRedemption,
}

fn negate_period(p: Period) -> Result<Period, DatedCpiCouponError> {
    let err = DatedCpiCouponError::InvalidTerms;
    Ok(match p {
        Period::Days(n) => Period::Days(n.checked_neg().ok_or(err)?),
        Period::Weeks(n) => Period::Weeks(n.checked_neg().ok_or(err)?),
        Period::Months(n) => Period::Months(n.checked_neg().ok_or(err)?),
        Period::Years(n) => Period::Years(n.checked_neg().ok_or(err)?),
        Period::Frequency(n, f) => Period::Frequency(n.checked_neg().ok_or(err)?, f),
    })
}

fn broadcast_param<T: Copy>(
    slice: &[T],
    idx: usize,
    default: Option<T>,
) -> Result<T, DatedCpiCouponError> {
    if slice.is_empty() {
        return default.ok_or(DatedCpiCouponError::InvalidTerms);
    }
    Ok(slice
        .get(idx)
        .copied()
        .unwrap_or_else(|| *slice.last().unwrap()))
}

/// Dated periodic CPI leg of [`CappedFlooredCpiCoupon`]s plus an optional indexed principal flow.
#[derive(Clone, Debug)]
pub struct DatedCpiLeg<T> {
    index: MonthlyCpiIndex,
    coupons: Vec<CappedFlooredCpiCoupon<T>>,
    principal: Option<DatedCpiPrincipalFlow<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedCpiLegValue<T> {
    pub npv: T,
    pub vanilla_coupon_npv: T,
    pub coupon_npv: T,
    pub principal_npv: T,
    pub coupons: Vec<CappedFlooredCpiCouponValue<T>>,
}

impl<T: Real> DatedCpiLeg<T> {
    pub fn from_coupons(
        index: MonthlyCpiIndex,
        coupons: Vec<CappedFlooredCpiCoupon<T>>,
    ) -> Result<Self, DatedCpiCouponError> {
        if coupons.is_empty() {
            return Err(DatedCpiCouponError::InvalidTerms);
        }
        Ok(Self {
            index,
            coupons,
            principal: None,
        })
    }

    pub fn from_schedule(
        schedule: &Schedule,
        t: DatedCpiLegTerms<'_, T>,
    ) -> Result<Self, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            let dates = schedule.dates();
            if dates.is_empty() || t.notionals.is_empty() {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            let n = dates.len() - 1;
            if n == 0 && t.redemption == CpiLegRedemption::None {
                return Err(DatedCpiCouponError::InvalidTerms);
            }

            let mut coupons = Vec::with_capacity(n);
            if n > 0 {
                if t.real_rates.is_empty() {
                    return Err(DatedCpiCouponError::InvalidTerms);
                }
                let refs =
                    schedule.floating_coupon_reference_periods(t.tenor, schedule.convention)?;
                for (i, (w, (ref_a, ref_b))) in dates.windows(2).zip(refs).enumerate() {
                    let pay = t.payment.pay(w[1])?;
                    let ex_coupon_date = match t.ex_coupon {
                        None => None,
                        Some(ex) => Some(ex.calendar.try_advance(
                            pay,
                            negate_period(ex.period)?,
                            ex.convention,
                            ex.end_of_month,
                        )?),
                    };
                    let notional = broadcast_param(&t.notionals, i, None)?;
                    let real_rate = broadcast_param(&t.real_rates, i, None)?;
                    let gearing = broadcast_param(&t.gearings, i, Some(T::one()))?;
                    let spread = broadcast_param(&t.spreads, i, Some(T::zero()))?;
                    let cap = broadcast_param(&t.caps, i, Some(None))?;
                    let floor = broadcast_param(&t.floors, i, Some(None))?;
                    let cpn = DatedCpiCoupon::new(
                        &t.index,
                        DatedCpiCouponTerms {
                            payment_date: pay,
                            accrual_start: w[0],
                            accrual_end: w[1],
                            reference_start: Some(ref_a),
                            reference_end: Some(ref_b),
                            ex_coupon_date,
                            day_counter: t.day_counter.clone(),
                            lag_months: t.observation_lag_months,
                            interpolation: t.interpolation,
                            base: t.base,
                            notional,
                            real_rate,
                            gearing,
                            spread,
                        },
                    )?;
                    coupons.push(CappedFlooredCpiCoupon::new(cpn, cap, floor, t.strike_mode)?);
                }
            }

            let principal = match t.redemption {
                CpiLegRedemption::None => None,
                CpiLegRedemption::Full | CpiLegRedemption::GrowthOnly => {
                    let end_date = *dates.last().unwrap();
                    let pay = t.payment.pay(end_date)?;
                    let avail = t.index.availability_month(pay)?;
                    let end_obs = CpiObservation::resolve(
                        end_date,
                        t.observation_lag_months,
                        t.interpolation,
                    )?;
                    if end_obs.latest_month() > avail {
                        return Err(DatedCpiCouponError::UnpublishedAtPayment);
                    }
                    let leg_start = dates[0];
                    let p_base = match t.base {
                        CpiCouponBase::PeriodReset => CpiCouponBase::ContractBaseDate(leg_start),
                        other => other,
                    };
                    let (start_obs, _) = resolve_base_obs(
                        p_base,
                        leg_start,
                        t.observation_lag_months,
                        t.interpolation,
                    )?;
                    if let Some(s_obs) = start_obs
                        && (s_obs.latest_month() > avail
                            || s_obs.latest_month() > end_obs.latest_month())
                    {
                        return Err(DatedCpiCouponError::InvalidTerms);
                    }
                    let notional = broadcast_param(&t.notionals, n, None)?;
                    if !notional.all_lanes_finite() || notional.val() <= 0. {
                        return Err(DatedCpiCouponError::InvalidTerms);
                    }
                    Some(DatedCpiPrincipalFlow {
                        payment_date: pay,
                        notional,
                        base: p_base,
                        start_obs,
                        end_obs,
                        growth_only: t.redemption == CpiLegRedemption::GrowthOnly,
                    })
                }
            };

            Ok(Self {
                index: t.index,
                coupons,
                principal,
            })
        })
    }

    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
    pub fn coupons(&self) -> &[CappedFlooredCpiCoupon<T>] {
        &self.coupons
    }
    pub(crate) fn principal_flow(&self) -> Option<&DatedCpiPrincipalFlow<T>> {
        self.principal.as_ref()
    }

    pub fn stripped(&self) -> StrippedCappedFlooredCpiLeg<T> {
        StrippedCappedFlooredCpiLeg {
            index: self.index.clone(),
            coupons: self
                .coupons
                .iter()
                .map(CappedFlooredCpiCoupon::stripped)
                .collect(),
        }
    }

    pub fn accrued_amount(
        &self,
        settlement: Date,
        as_of: Date,
        history: &MonthlyCpiHistory,
        mut forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<T, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            let mut sum = T::zero();
            for c in &self.coupons {
                sum += c.underlying().accrued_amount(
                    settlement,
                    &self.index,
                    as_of,
                    history,
                    &mut forecast_cpi,
                )?;
            }
            sum.all_lanes_finite()
                .then_some(sum)
                .ok_or(DatedCpiCouponError::InvalidValue)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        pricer: &impl CpiCouponPricer<T>,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<DatedCpiLegValue<T>, DatedCpiCouponError> {
        self.price_each_with(
            as_of,
            history,
            discount,
            discount_clock,
            dates,
            |_| pricer,
            forecast_cpi,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_each_with<D, P, M, F>(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        pricer_for_coupon: M,
        forecast_cpi: F,
    ) -> Result<DatedCpiLegValue<T>, DatedCpiCouponError>
    where
        D: YieldTermStructure<T> + ?Sized,
        P: CpiCouponPricer<T>,
        M: FnMut(usize) -> P,
        F: FnMut(Date) -> Result<T, DatedCpiCouponError>,
    {
        self.price_each_with_overrides(
            as_of,
            history,
            discount,
            discount_clock,
            dates,
            pricer_for_coupon,
            |_| Ok(None),
            None,
            forecast_cpi,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_each_with_overrides<D, P, M, R, F>(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        mut pricer_for_coupon: M,
        mut uncapped_ratio_for_coupon: R,
        principal_ratio_override: Option<T>,
        mut forecast_cpi: F,
    ) -> Result<DatedCpiLegValue<T>, DatedCpiCouponError>
    where
        D: YieldTermStructure<T> + ?Sized,
        P: CpiCouponPricer<T>,
        M: FnMut(usize) -> P,
        R: FnMut(usize) -> Result<Option<T>, DatedCpiCouponError>,
        F: FnMut(Date) -> Result<T, DatedCpiCouponError>,
    {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(DatedCpiCouponError::InvalidDates);
            }
            let mut vanilla_coupon_npv = T::zero();
            let mut coupon_npv = T::zero();
            let mut out = Vec::with_capacity(self.coupons.len());
            for (idx, c) in self.coupons.iter().enumerate() {
                let pricer = pricer_for_coupon(idx);
                let ratio_ov = uncapped_ratio_for_coupon(idx)?;
                let v = c.price_with_ratio_override(
                    &self.index,
                    as_of,
                    history,
                    discount,
                    discount_clock,
                    dates,
                    &pricer,
                    ratio_ov,
                    &mut forecast_cpi,
                )?;
                vanilla_coupon_npv += v.vanilla_npv;
                coupon_npv += v.npv;
                out.push(v);
            }
            let principal_npv = match &self.principal {
                Some(p) if dates.entitled(p.payment_date) => {
                    let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?
                        .at(p.payment_date)?;
                    let factor = if let Some(ratio) = principal_ratio_override {
                        if !ratio.all_lanes_finite() || ratio.val() <= 0. {
                            return Err(DatedCpiCouponError::InvalidValue);
                        }
                        if p.growth_only {
                            ratio - T::one()
                        } else {
                            ratio
                        }
                    } else {
                        let i0 = match (p.base, p.start_obs) {
                            (CpiCouponBase::FixedBase(b), _) => b,
                            (_, Some(obs)) => {
                                obs.level(&self.index, as_of, history, &mut forecast_cpi)?
                            }
                            _ => unreachable!(),
                        };
                        let i1 = p
                            .end_obs
                            .level(&self.index, as_of, history, &mut forecast_cpi)?;
                        if p.growth_only {
                            (i1 - i0) / i0
                        } else {
                            i1 / i0
                        }
                    };
                    p.notional * df * factor
                }
                _ => T::zero(),
            };
            let npv = coupon_npv + principal_npv;
            if ![vanilla_coupon_npv, coupon_npv, principal_npv, npv]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(DatedCpiCouponError::InvalidValue);
            }
            Ok(DatedCpiLegValue {
                npv,
                vanilla_coupon_npv,
                coupon_npv,
                principal_npv,
                coupons: out,
            })
        })
    }

    /// Price an uncapped/unfloored CPI leg (or compute its underlying vanilla valuation)
    /// without requiring any volatility surface.
    pub fn price_vanilla<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<DatedCpiLegValue<T>, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            if self.coupons.iter().any(|c| c.is_capped() || c.is_floored()) {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            let dummy = BlackCpiCouponPricer::constant(as_of, discount_clock.clone(), T::zero());
            self.price(
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                &dummy,
                forecast_cpi,
            )
        })
    }
}

/// Stripped embedded-option leg extracted from [`DatedCpiLeg`], matching QuantLib
/// `StrippedCappedFlooredCouponLeg`.
#[derive(Clone, Debug)]
pub struct StrippedCappedFlooredCpiLeg<T> {
    index: MonthlyCpiIndex,
    coupons: Vec<StrippedCappedFlooredCpiCoupon<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StrippedCappedFlooredCpiLegValue<T> {
    pub npv: T,
    pub total_caplet_npv: T,
    pub total_floorlet_npv: T,
    pub coupons: Vec<StrippedCappedFlooredCpiCouponValue<T>>,
}

impl<T: Real> StrippedCappedFlooredCpiLeg<T> {
    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
    pub fn coupons(&self) -> &[StrippedCappedFlooredCpiCoupon<T>] {
        &self.coupons
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        pricer: &impl CpiCouponPricer<T>,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<StrippedCappedFlooredCpiLegValue<T>, DatedCpiCouponError> {
        self.price_each_with(
            as_of,
            history,
            discount,
            discount_clock,
            dates,
            |_| pricer,
            forecast_cpi,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_each_with<D, P, M, F>(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        mut pricer_for_coupon: M,
        mut forecast_cpi: F,
    ) -> Result<StrippedCappedFlooredCpiLegValue<T>, DatedCpiCouponError>
    where
        D: YieldTermStructure<T> + ?Sized,
        P: CpiCouponPricer<T>,
        M: FnMut(usize) -> P,
        F: FnMut(Date) -> Result<T, DatedCpiCouponError>,
    {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date()) {
                return Err(DatedCpiCouponError::InvalidDates);
            }
            let mut npv = T::zero();
            let mut total_caplet_npv = T::zero();
            let mut total_floorlet_npv = T::zero();
            let mut out = Vec::with_capacity(self.coupons.len());
            for (idx, c) in self.coupons.iter().enumerate() {
                let pricer = pricer_for_coupon(idx);
                let v = c.price(
                    &self.index,
                    as_of,
                    history,
                    discount,
                    discount_clock,
                    dates,
                    &pricer,
                    &mut forecast_cpi,
                )?;
                npv += v.npv;
                total_caplet_npv += v.caplet_npv;
                total_floorlet_npv += v.floorlet_npv;
                out.push(v);
            }
            if ![npv, total_caplet_npv, total_floorlet_npv]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(DatedCpiCouponError::InvalidValue);
            }
            Ok(StrippedCappedFlooredCpiLegValue {
                npv,
                total_caplet_npv,
                total_floorlet_npv,
                coupons: out,
            })
        })
    }
}
