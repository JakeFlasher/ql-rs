//! Dated periodic CPI-linked coupons, capped/floored CPI coupons, stripped embedded
//! CPI options, Black/Bachelier CPI coupon pricers, and CPI legs.
//!
//! Matches QuantLib `CPICoupon`, `CPICouponPricer`, `CPILeg`, and `StrippedCappedFlooredCoupon`
//! while extending cleanly to geared/spreaded periodic coupons `(gearing * r_real * I(t_k)/I_base + spread) * tau * notional`,
//! both fixed-base and period-over-period reset (`I(t_k)/I(t_{k-1})`) indexation, ex-coupon dates,
//! and cap/floor strikes on either the scaled coupon rate or the CPI index ratio.

use crate::dated_zciis::{CpiGrowth, CpiProjection};
use crate::{
    CpiInterpolation, CpiObservation, CpiRatioVolModel, DatedCpiError, ForwardCpiCapFloorError,
    ForwardCpiCorrelation, ForwardCpiLifecycleRegime, MonthlyCpiHistory, MonthlyCpiIndex,
    MonthlyZeroError, compute_term_forward_std_dev, cpi_ratio_regime, cpi_term_vols,
    cpi_vol_observation_date,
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
    /// Already-lagged base fixing date. Linear interpolation uses this date's
    /// own month length. Use `ContractBaseDate` for unlagged weights.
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
    index: MonthlyCpiIndex,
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

fn check_observation_order(
    start: Option<CpiObservation>,
    end: CpiObservation,
) -> Result<(), DatedCpiCouponError> {
    // Equal fixing months can have different linear observation weights.
    let key = |obs: CpiObservation| (obs.first_month(), obs.second_month().map_or(0., |(_, w)| w));
    if start.is_some_and(|s| key(s) > key(end)) {
        return Err(DatedCpiCouponError::InvalidTerms);
    }
    Ok(())
}

fn coupon_cash<T: Real>(notional: T, df: T, tau: f64, rate: T) -> T {
    T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(tau), [notional, df, rate])])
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

fn resolve_levels<T: Real>(
    base: CpiCouponBase<T>,
    start: Option<CpiObservation>,
    end: CpiObservation,
    index: &MonthlyCpiIndex,
    as_of: Date,
    history: &MonthlyCpiHistory,
    mut forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
) -> Result<(CpiProjection<T>, CpiProjection<T>), DatedCpiCouponError> {
    let mut observe = |obs| {
        CpiProjection::observe(obs, index, as_of, history, |m| {
            forecast_cpi(m).map(CpiProjection::exact)
        })
    };
    let base = match (base, start) {
        (CpiCouponBase::FixedBase(b), _) => CpiProjection::exact(b),
        (_, Some(obs)) => observe(obs)?,
        _ => unreachable!(),
    };
    let end = if start == Some(end) {
        base
    } else {
        observe(end)?
    };
    Ok((base, end))
}

impl<T: Real> CpiGrowth<T> {
    fn coupon_rate(self, alpha: T, spread: T) -> T {
        // A coupon paying net growth can lose its entire cashflow when
        // rounded to a gross ratio before the spread cancels the real rate.
        if self.net.val().abs() <= 0.5
            && (alpha.val() + spread.val()).abs() <= 0.5 * alpha.val().abs()
        {
            alpha.mul_add(self.net, alpha + spread)
        } else {
            alpha.mul_add(self.gross, spread)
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
            check_observation_order(start_obs, end_obs)?;
            Ok(Self {
                index: index.clone(),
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

    fn check_index(&self, index: &MonthlyCpiIndex) -> Result<(), DatedCpiCouponError> {
        if self.index != *index {
            return Err(DatedCpiError::WrongHistory.into());
        }
        Ok(())
    }

    fn valuation_regime(
        &self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        entitled: bool,
    ) -> Result<ForwardCpiLifecycleRegime, DatedCpiCouponError> {
        self.check_index(index)?;
        Ok(cpi_ratio_regime(
            self.start_obs,
            self.end_obs,
            index,
            as_of,
            history,
            entitled,
        )?)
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
        dates.entitled_coupon(self.payment_date, self.ex_coupon_date)
    }

    pub fn regime(
        &self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
    ) -> Result<ForwardCpiLifecycleRegime, DatedCpiCouponError> {
        self.valuation_regime(index, as_of, history, true)
    }

    fn growth_at(
        &self,
        date: Date,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<CpiGrowth<T>, DatedCpiCouponError> {
        self.check_index(index)?;
        let obs = CpiObservation::resolve(date, self.lag_months, self.interpolation)?;
        let (i0, i1) = resolve_levels(
            self.base,
            self.start_obs,
            obs,
            index,
            as_of,
            history,
            forecast_cpi,
        )?;
        let growth = i0.growth_to(i1);
        (growth.gross.all_lanes_finite() && growth.gross.val() > 0.)
            .then_some(growth)
            .ok_or(DatedCpiCouponError::InvalidValue)
    }

    pub fn index_ratio_at(
        &self,
        date: Date,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        forecast_cpi: impl FnMut(Date) -> Result<T, DatedCpiCouponError>,
    ) -> Result<T, DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            Ok(self
                .growth_at(date, index, as_of, history, forecast_cpi)?
                .gross)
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
            let growth = self.growth_at(settlement, index, as_of, history, forecast_cpi)?;
            let rate = growth.coupon_rate(self.scaled_real_rate(), self.spread);
            let amt = coupon_cash(self.notional, T::one(), signed_tau, rate);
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
            let entitled = self.entitled_at(dates);
            let regime = self.valuation_regime(index, as_of, history, entitled)?;
            if !entitled {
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
            let (start, end) = resolve_levels(
                self.base,
                self.start_obs,
                self.end_obs,
                index,
                as_of,
                history,
                forecast_cpi,
            )?;
            let growth = start.growth_to(end);
            let (base_cpi, end_cpi, ratio) = (start.level, end.level, growth.gross);
            let rate = growth.coupon_rate(self.scaled_real_rate(), self.spread);
            let npv = coupon_cash(self.notional, df, self.accrual_fraction, rate);
            if ratio.val() <= 0.
                || ![base_cpi, end_cpi, ratio, rate, npv]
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

    /// As in `price_ratio_option`, with both gross and net growth from
    /// the fixing pair. The net rate can retain a spread below one ulp.
    #[doc(hidden)]
    fn price_ratio_option_with_growth(
        &self,
        regime: ForwardCpiLifecycleRegime,
        growth: (T, T),
        ratio_strike: T,
        is_call: bool,
        vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        self.price_ratio_option(
            regime,
            growth.0,
            ratio_strike,
            is_call,
            vol_start_date,
            vol_end_date,
        )
    }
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

    fn price_ratio_option_with_growth(
        &self,
        regime: ForwardCpiLifecycleRegime,
        growth: (T, T),
        ratio_strike: T,
        is_call: bool,
        vol_start_date: Option<Date>,
        vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        (**self).price_ratio_option_with_growth(
            regime,
            growth,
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
    TapeScope::rollback_on_err(|| {
        if !raw_forward_ratio.all_lanes_finite() || !ratio_strike.all_lanes_finite() {
            return Err(DatedCpiCouponError::InvalidTerms);
        }
        if regime == ForwardCpiLifecycleRegime::Historical {
            let diff = raw_forward_ratio - ratio_strike;
            let opt = (if is_call { diff } else { -diff }).max_val(T::zero());
            return Ok((raw_forward_ratio, opt, T::zero()));
        }
        let (s_start, t_start, s_end, t_end) = cpi_term_vols(
            regime,
            vol_start_date,
            vol_end_date,
            vol_base_date,
            vol_clock,
            |d| vol(d, ratio_strike),
        )?;
        let (std_dev, var, jensen) =
            compute_term_forward_std_dev(s_start, t_start, s_end, t_end, correlation, model)?;
        let (fwd, opt) = model.price_ratio(
            raw_forward_ratio,
            ratio_strike,
            raw_forward_ratio - ratio_strike,
            std_dev,
            jensen,
            is_call,
        )?;
        Ok((fwd, opt, var))
    })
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
            let entitled = u.entitled_at(dates);
            let regime = u.valuation_regime(index, as_of, history, entitled)?;
            if !entitled {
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
            let cash = |rate| coupon_cash(u.notional, df, u.accrual_fraction, rate);
            let vanilla = !self.is_capped() && !self.is_floored();
            let growth = if let Some(r) = uncapped_ratio_override.filter(|_| vanilla) {
                CpiGrowth {
                    gross: r,
                    net: r - T::one(),
                }
            } else {
                let (start, end) = resolve_levels(
                    u.base,
                    u.start_obs,
                    u.end_obs,
                    index,
                    as_of,
                    history,
                    forecast_cpi,
                )?;
                start.growth_to(end)
            };
            let raw_ratio = growth.gross;
            if !raw_ratio.all_lanes_finite() || raw_ratio.val() <= 0. {
                return Err(DatedCpiCouponError::InvalidValue);
            }
            let alpha = u.scaled_real_rate();
            let spread = u.spread;
            let same_fixing = u.start_obs == Some(u.end_obs);
            let fixed_rate = alpha.val() == 0.
                && (!alpha.has_nonzero_derivative_lanes()
                    || self.strike_mode == CpiCouponStrikeMode::CouponRate);

            let observed = same_fixing || regime == ForwardCpiLifecycleRegime::Historical;
            let rate = |ratio| {
                if vanilla || observed {
                    growth.coupon_rate(alpha, spread)
                } else {
                    alpha.mul_add(ratio, spread)
                }
            };
            let mut clamped = None;
            let (fwd_ratio, caplet_rate, floorlet_rate) = if vanilla {
                (raw_ratio, T::zero(), T::zero())
            } else if fixed_rate || observed {
                // A known coupon can be clamped directly, even when the gearing is zero.
                let ratio = if same_fixing {
                    T::one()
                } else if fixed_rate && alpha.has_nonzero_derivative_lanes() {
                    if self
                        .cap
                        .into_iter()
                        .chain(self.floor)
                        .any(|k| k.val() == spread.val())
                    {
                        return Err(DatedCpiCouponError::InvalidTerms);
                    }
                    match regime {
                        ForwardCpiLifecycleRegime::Historical => raw_ratio,
                        // The smooth slope uses the payment-adjusted first moment.
                        ForwardCpiLifecycleRegime::SpotBase => {
                            pricer
                                .price_ratio_option(
                                    regime,
                                    raw_ratio,
                                    raw_ratio,
                                    true,
                                    u.vol_start_date,
                                    u.vol_end_date,
                                )?
                                .0
                        }
                        // A strike-dependent forward convexity correction has no defined strike here.
                        ForwardCpiLifecycleRegime::ForwardStarting => {
                            return Err(DatedCpiCouponError::InvalidTerms);
                        }
                    }
                } else {
                    raw_ratio
                };
                let vanilla_rate = rate(ratio);
                let mut intrinsic = |k: T, cap: bool| {
                    let (diff, factor) = match self.strike_mode {
                        CpiCouponStrikeMode::CouponRate => (vanilla_rate - k, T::one()),
                        CpiCouponStrikeMode::IndexRatio => {
                            (growth.strike_gap(k, k - T::one()), alpha)
                        }
                    };
                    let itm = if cap { diff } else { -diff };
                    // Direct settlement keeps a tiny strike when subtracting the
                    // option amount from the vanilla coupon would round to zero.
                    if itm.val() > 0. {
                        clamped = Some(match self.strike_mode {
                            CpiCouponStrikeMode::CouponRate => k,
                            CpiCouponStrikeMode::IndexRatio => alpha.mul_add(k, spread),
                        });
                    }
                    factor * itm.max_val(T::zero())
                };
                let caplet = self.cap.map_or_else(T::zero, |k| intrinsic(k, true));
                let floorlet = self.floor.map_or_else(T::zero, |k| intrinsic(k, false));
                (ratio, caplet, floorlet)
            } else {
                let mut adjusted_ratio = raw_ratio;
                let mut anchor = None;
                let mut option = |strike: Option<T>, cap: bool| {
                    let Some(k) = strike else {
                        return Ok(T::zero());
                    };
                    let (ratio_strike, is_call, factor) = match self.strike_mode {
                        CpiCouponStrikeMode::IndexRatio => (k, cap, alpha),
                        CpiCouponStrikeMode::CouponRate => {
                            let effective = (k - spread) / alpha;
                            if !effective.all_lanes_finite() {
                                return Err(DatedCpiCouponError::InvalidTerms);
                            }
                            (effective, cap == (alpha.val() > 0.), alpha.abs())
                        }
                    };
                    // Price the out-of-the-money side once. Put-call parity
                    // then expresses a binding cap as strike minus put, and
                    // a binding floor as strike plus call.
                    let opposite = if is_call {
                        raw_ratio.val() > ratio_strike.val()
                    } else {
                        raw_ratio.val() < ratio_strike.val()
                    };
                    let (adj, unit, _) = pricer.price_ratio_option_with_growth(
                        regime,
                        (raw_ratio, growth.net),
                        ratio_strike,
                        is_call ^ opposite,
                        u.vol_start_date,
                        u.vol_end_date,
                    )?;
                    adjusted_ratio = adj;
                    let option_rate = factor * unit;
                    if opposite {
                        let cash_strike = match self.strike_mode {
                            CpiCouponStrikeMode::CouponRate => k,
                            CpiCouponStrikeMode::IndexRatio => alpha.mul_add(k, spread),
                        };
                        anchor = Some((cash_strike, adj, option_rate, cap));
                        let gap = if adj.same_value_and_risk(&raw_ratio) {
                            growth.strike_gap(ratio_strike, ratio_strike - 1.)
                        } else {
                            adj - ratio_strike
                        };
                        let signed_gap = if is_call { gap } else { -gap };
                        Ok(factor.mul_add(signed_gap, option_rate))
                    } else {
                        Ok(option_rate)
                    }
                };
                let caplet = option(self.cap, true)?;
                let floorlet = option(self.floor, false)?;
                if let Some((strike, forward, opposite, cap)) = anchor {
                    // A smile can give different convexity adjustments at the
                    // two strikes. Preserve the final quoted forward.
                    let residual = if cap {
                        floorlet - opposite
                    } else {
                        opposite - caplet
                    };
                    clamped = Some(alpha.mul_add(adjusted_ratio - forward, strike + residual));
                }
                (adjusted_ratio, caplet, floorlet)
            };

            let vanilla_rate = rate(fwd_ratio);
            let effective_rate =
                clamped.unwrap_or_else(|| vanilla_rate + floorlet_rate - caplet_rate);
            let vanilla_npv = cash(vanilla_rate);
            let npv = cash(effective_rate);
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
            let cash = |rate| coupon_cash(u.notional, df, u.accrual_fraction, rate);
            let stripped_rate = if self.is_collar() {
                f_rate - c_rate
            } else {
                f_rate + c_rate
            };
            let caplet_npv = cash(c_rate);
            let floorlet_npv = cash(f_rate);
            let npv = cash(stripped_rate);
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
        for coupon in &coupons {
            coupon.underlying.check_index(&index)?;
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
                    check_observation_order(start_obs, end_obs)?;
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
                        let (start, end) = resolve_levels(
                            p.base,
                            p.start_obs,
                            p.end_obs,
                            &self.index,
                            as_of,
                            history,
                            &mut forecast_cpi,
                        )?;
                        let growth = start.growth_to(end);
                        if p.growth_only {
                            growth.net
                        } else {
                            growth.gross
                        }
                    };
                    coupon_cash(p.notional, df, 1., factor)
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
