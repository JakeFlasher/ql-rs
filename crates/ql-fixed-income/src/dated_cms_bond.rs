//! Dated Constant-Maturity-Swap (CMS) rate bond and analytic CMS coupon pricers
//! (`QuantLib::CmsRateBond`, `AnalyticHaganPricer`, and `LinearTsrPricer`).
//!
//! Supports swap-indexed coupons (`gearing * S_cms + spread`, optional `cap` and `floor`,
//! fixing in advance or in arrears, ex-coupon dates, historical fixings), single- or
//! dual-curve forwarding and discounting, and Hagan analytic replication (`Standard`,
//! `ExactYield`, `ParallelShifts`, `NonParallelShifts`) plus `LinearTsr` (`mean_reversion`)
//! convexity adjustment under Normal (Bachelier) and Shifted-Lognormal swaption volatility
//! across `f64`, `Dual<N>`, and `Dual2<N>`.

use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{DatedPrincipal, IborCoupon, IborCouponConvention, IborCouponError};
use ql_math::brent_solve_ad;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, Schedule,
    ScheduleBuilder, TimeError,
};
use ql_vol::{bachelier_price, black76_with_difference};
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

/// Errors returned while constructing or pricing a [`DatedCmsRateBond`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DatedCmsBondError {
    #[error("invalid CMS bond or swap index terms: {0}")]
    InvalidTerms(&'static str),
    #[error("bond is not tradable at settlement {0}")]
    NotTradable(Date),
    #[error("missing historical swap fixing on {0}")]
    MissingFixing(Date),
    #[error("invalid swaption volatility input: {0}")]
    InvalidVolatility(&'static str),
    #[error("non-finite or non-positive discount factor or valuation")]
    NonFiniteValue,
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Ibor(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

/// Yield-curve shift model for Hagan's analytic CMS replication (`QuantLib::GFunctionFactory::YieldCurveModel`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum HaganYieldCurveModel<T: Real = f64> {
    #[default]
    Standard,
    ExactYield,
    ParallelShifts,
    NonParallelShifts {
        mean_reversion: T,
    },
}

/// Analytic CMS convexity-adjustment model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CmsPricerModel<T: Real = f64> {
    /// `QuantLib::AnalyticHaganPricer` under the selected yield-curve $G$-function.
    HaganAnalytic(HaganYieldCurveModel<T>),
    /// `QuantLib::LinearTsrPricer` with Hull–White / GSR mean reversion $a$.
    LinearTsr { mean_reversion: T },
}

impl<T: Real> Default for CmsPricerModel<T> {
    fn default() -> Self {
        Self::HaganAnalytic(HaganYieldCurveModel::Standard)
    }
}

/// Swaption volatility convention for CMS replication (`Normal` Bachelier or `ShiftedLognormal` Black).
#[derive(Debug, Clone, PartialEq)]
pub enum CmsSwaptionVol<T: Real = f64> {
    Normal {
        vol: T,
        day_counter: DayCounter,
    },
    ShiftedLognormal {
        vol: T,
        shift: T,
        day_counter: DayCounter,
    },
}

impl<T: Real> CmsSwaptionVol<T> {
    pub fn normal(vol: T, day_counter: DayCounter) -> Self {
        Self::Normal { vol, day_counter }
    }

    pub fn lognormal(vol: T, day_counter: DayCounter) -> Self {
        Self::ShiftedLognormal {
            vol,
            shift: T::zero(),
            day_counter,
        }
    }

    pub fn shifted_lognormal(vol: T, shift: T, day_counter: DayCounter) -> Self {
        Self::ShiftedLognormal {
            vol,
            shift,
            day_counter,
        }
    }

    pub fn day_counter(&self) -> &DayCounter {
        match self {
            Self::Normal { day_counter, .. } | Self::ShiftedLognormal { day_counter, .. } => {
                day_counter
            }
        }
    }

    fn validate(&self) -> Result<(), DatedCmsBondError> {
        match self {
            Self::Normal { vol, .. } => {
                if !vol.all_lanes_finite() || vol.val() < 0.0 {
                    return Err(DatedCmsBondError::InvalidVolatility(
                        "normal swaption volatility must be finite and non-negative",
                    ));
                }
            }
            Self::ShiftedLognormal { vol, shift, .. } => {
                if !vol.all_lanes_finite()
                    || vol.val() < 0.0
                    || !shift.all_lanes_finite()
                    || shift.val() < 0.0
                {
                    return Err(DatedCmsBondError::InvalidVolatility(
                        "shifted-lognormal vol and shift must be finite and non-negative",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Self-contained analytic CMS coupon pricer (`HaganAnalytic` and `LinearTsr`).
#[derive(Debug, Clone, PartialEq)]
pub struct CmsCouponPricer<T: Real = f64> {
    pub vol: CmsSwaptionVol<T>,
    pub model: CmsPricerModel<T>,
}

impl<T: Real> CmsCouponPricer<T> {
    pub fn new(vol: CmsSwaptionVol<T>, model: CmsPricerModel<T>) -> Self {
        Self { vol, model }
    }

    pub fn hagan_standard(vol: CmsSwaptionVol<T>) -> Self {
        Self {
            vol,
            model: CmsPricerModel::HaganAnalytic(HaganYieldCurveModel::Standard),
        }
    }

    pub fn hagan_exact_yield(vol: CmsSwaptionVol<T>) -> Self {
        Self {
            vol,
            model: CmsPricerModel::HaganAnalytic(HaganYieldCurveModel::ExactYield),
        }
    }

    pub fn linear_tsr(vol: CmsSwaptionVol<T>, mean_reversion: T) -> Self {
        Self {
            vol,
            model: CmsPricerModel::LinearTsr { mean_reversion },
        }
    }
}

/// Constant-maturity swap index specification (`QuantLib::SwapIndex`).
#[derive(Debug, Clone, PartialEq)]
pub struct CmsSwapIndex {
    family_name: String,
    swap_tenor: Period,
    settlement_days: u32,
    fixing_calendar: Arc<BitsetCalendar>,
    fixed_leg_tenor: Period,
    fixed_leg_convention: BusinessDayConvention,
    fixed_leg_day_counter: DayCounter,
    ibor_index: Option<Arc<RateIndex>>,
}

impl CmsSwapIndex {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        family_name: impl Into<String>,
        swap_tenor: Period,
        settlement_days: u32,
        fixing_calendar: Arc<BitsetCalendar>,
        fixed_leg_tenor: Period,
        fixed_leg_convention: BusinessDayConvention,
        fixed_leg_day_counter: DayCounter,
        ibor_index: Option<Arc<RateIndex>>,
    ) -> Result<Self, DatedCmsBondError> {
        let swap_months = period_to_months(swap_tenor).ok_or(DatedCmsBondError::InvalidTerms(
            "swap_tenor must be a positive month or year period",
        ))?;
        let fixed_months =
            period_to_months(fixed_leg_tenor).ok_or(DatedCmsBondError::InvalidTerms(
                "fixed_leg_tenor must be a positive month or year period",
            ))?;
        if swap_months <= 0 || fixed_months <= 0 || swap_months % fixed_months != 0 {
            return Err(DatedCmsBondError::InvalidTerms(
                "swap_tenor must be a positive multiple of fixed_leg_tenor",
            ));
        }
        if let Some(ibor) = &ibor_index
            && ibor.is_overnight()
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "ibor_index on CmsSwapIndex must be a term IBOR index",
            ));
        }
        Ok(Self {
            family_name: family_name.into(),
            swap_tenor,
            settlement_days,
            fixing_calendar,
            fixed_leg_tenor,
            fixed_leg_convention,
            fixed_leg_day_counter,
            ibor_index,
        })
    }

    /// Standard EUR ISDA Fix A swap index: 2 fixing days, annual `Thirty360Us` (`BondBasis`) ModifiedFollowing fixed leg.
    pub fn euribor_isda_fix_a(
        swap_tenor: Period,
        ibor_index: Arc<RateIndex>,
    ) -> Result<Self, DatedCmsBondError> {
        let cal = Arc::new(ibor_index.fixing_calendar().clone());
        Self::try_new(
            "EuriborSwapIsdaFixA",
            swap_tenor,
            2,
            cal,
            Period::Years(1),
            BusinessDayConvention::ModifiedFollowing,
            DayCounter::Thirty360Us,
            Some(ibor_index),
        )
    }

    /// Standard USD ISDA Fix AM swap index: 2 fixing days, semiannual `Thirty360Us` (`BondBasis`) ModifiedFollowing fixed leg.
    pub fn usd_isda_fix_am(
        swap_tenor: Period,
        ibor_index: Arc<RateIndex>,
    ) -> Result<Self, DatedCmsBondError> {
        let cal = Arc::new(ibor_index.fixing_calendar().clone());
        Self::try_new(
            "UsdLiborSwapIsdaFixAm",
            swap_tenor,
            2,
            cal,
            Period::Months(6),
            BusinessDayConvention::ModifiedFollowing,
            DayCounter::Thirty360Us,
            Some(ibor_index),
        )
    }

    pub fn family_name(&self) -> &str {
        &self.family_name
    }

    pub fn swap_tenor(&self) -> Period {
        self.swap_tenor
    }

    pub fn settlement_days(&self) -> u32 {
        self.settlement_days
    }

    pub fn fixing_calendar(&self) -> &BitsetCalendar {
        &self.fixing_calendar
    }

    pub fn fixed_leg_tenor(&self) -> Period {
        self.fixed_leg_tenor
    }

    pub fn fixed_leg_day_counter(&self) -> &DayCounter {
        &self.fixed_leg_day_counter
    }

    pub fn ibor_index(&self) -> Option<&Arc<RateIndex>> {
        self.ibor_index.as_ref()
    }

    pub fn value_date(&self, fixing_date: Date) -> Result<Date, DatedCmsBondError> {
        let lag = i32::try_from(self.settlement_days)
            .map_err(|_| DatedCmsBondError::InvalidTerms("settlement_days overflow"))?;
        let adjusted_fix = self
            .fixing_calendar
            .adjust(fixing_date, BusinessDayConvention::Following);
        Ok(self.fixing_calendar.try_advance(
            adjusted_fix,
            Period::Days(lag),
            BusinessDayConvention::Following,
            false,
        )?)
    }

    fn resolve_underlying_swap(
        &self,
        fixing_date: Date,
    ) -> Result<ResolvedUnderlyingSwap, DatedCmsBondError> {
        let start = self.value_date(fixing_date)?;
        let end = advance_period_unadjusted(start, self.swap_tenor)?;
        let fixed_sched = ScheduleBuilder::new(
            start,
            end,
            self.fixed_leg_tenor,
            self.fixing_calendar.clone(),
        )
        .convention(self.fixed_leg_convention)
        .termination_convention(self.fixed_leg_convention)
        .rule(DateGenerationRule::Backward)
        .try_build()?;

        let f_dates = fixed_sched.dates();
        if f_dates.len() < 2 {
            return Err(DatedCmsBondError::InvalidTerms(
                "underlying CMS swap fixed schedule has no periods",
            ));
        }
        let mut fixed_periods = Vec::with_capacity(f_dates.len() - 1);
        for w in f_dates.windows(2) {
            let tau = self
                .fixed_leg_day_counter
                .year_fraction(w[0], w[1], None, None);
            if !tau.is_finite() || tau <= 0.0 {
                return Err(DatedCmsBondError::InvalidTerms(
                    "non-positive CMS swap fixed accrual fraction",
                ));
            }
            fixed_periods.push((w[1], tau));
        }

        let float_coupons = if let Some(ibor) = &self.ibor_index {
            let float_sched = ScheduleBuilder::new(
                start,
                end,
                ibor.tenor(),
                Arc::new(ibor.fixing_calendar().clone()),
            )
            .convention(ibor.business_day_convention())
            .termination_convention(ibor.business_day_convention())
            .rule(DateGenerationRule::Backward)
            .end_of_month(ibor.end_of_month())
            .try_build()?;
            let fl_dates = float_sched.dates();
            let refs = float_sched
                .floating_coupon_reference_periods(ibor.tenor(), float_sched.convention)?;
            let mut coupons = Vec::with_capacity(fl_dates.len() - 1);
            for (w, rr) in fl_dates.windows(2).zip(refs) {
                coupons.push(IborCoupon::resolve(
                    ibor.clone(),
                    w[0],
                    w[1],
                    w[1],
                    ibor.day_counter().clone(),
                    Some(rr),
                    IborCouponConvention::default(),
                )?);
            }
            Some(coupons)
        } else {
            None
        };

        let fixed_freq = 12 / period_to_months(self.fixed_leg_tenor).unwrap_or(12).max(1);
        let swap_years = period_to_months(self.swap_tenor).unwrap_or(12) as f64 / 12.0;

        Ok(ResolvedUnderlyingSwap {
            start_date: f_dates[0],
            first_fixed_payment: f_dates[1],
            maturity_date: *f_dates.last().unwrap(),
            fixed_day_counter: self.fixed_leg_day_counter.clone(),
            fixed_periods,
            float_coupons,
            fixed_frequency: fixed_freq.max(1) as f64,
            swap_length_years: swap_years,
        })
    }

    /// Forecast the unadjusted forward swap rate $S_0$ on `(forward, swap_discount)`.
    pub fn forecast_swap_rate<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        fixing_date: Date,
        forward: &F,
        swap_discount: &D,
        curve_clock: &DayCounter,
    ) -> Result<T, DatedCmsBondError> {
        let swap = self.resolve_underlying_swap(fixing_date)?;
        Ok(swap.evaluate(forward, swap_discount, curve_clock)?.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ResolvedUnderlyingSwap {
    start_date: Date,
    first_fixed_payment: Date,
    maturity_date: Date,
    fixed_day_counter: DayCounter,
    fixed_periods: Vec<(Date, f64)>,
    float_coupons: Option<Vec<IborCoupon>>,
    fixed_frequency: f64,
    swap_length_years: f64,
}

impl ResolvedUnderlyingSwap {
    fn evaluate<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        forward: &F,
        swap_discount: &D,
        curve_clock: &DayCounter,
    ) -> Result<(T, T, Vec<T>, T), DatedCmsBondError> {
        let ref_disc = swap_discount.reference_date();
        let ref_fwd = forward.reference_date();
        if self.start_date < ref_disc || self.start_date < ref_fwd {
            return Err(DatedCmsBondError::InvalidTerms(
                "underlying swap start precedes curve reference date",
            ));
        }

        let df_disc = |d: Date| -> Result<T, DatedCmsBondError> {
            let t = curve_clock.year_fraction(ref_disc, d, None, None);
            let v = swap_discount.discount_factor(t);
            if !t.is_finite() || t < 0.0 || !v.all_lanes_finite() || v.val() <= 0.0 {
                return Err(DatedCmsBondError::NonFiniteValue);
            }
            Ok(v)
        };
        let df_fwd = |d: Date| -> Result<T, DatedCmsBondError> {
            let t = curve_clock.year_fraction(ref_fwd, d, None, None);
            let v = forward.discount_factor(t);
            if !t.is_finite() || t < 0.0 || !v.all_lanes_finite() || v.val() <= 0.0 {
                return Err(DatedCmsBondError::NonFiniteValue);
            }
            Ok(v)
        };

        let mut annuity = T::zero();
        let mut fixed_dfs = Vec::with_capacity(self.fixed_periods.len());
        for &(pay, tau) in &self.fixed_periods {
            let df = df_disc(pay)?;
            annuity += df * tau;
            fixed_dfs.push(df);
        }
        if !annuity.all_lanes_finite() || annuity.val() <= 0.0 {
            return Err(DatedCmsBondError::NonFiniteValue);
        }

        let start_disc = df_disc(self.start_date)?;
        let float_pv = if let Some(coupons) = &self.float_coupons {
            let mut pv = T::zero();
            for c in coupons {
                let d0 = df_fwd(c.fixing_value_date())?;
                let d1 = df_fwd(c.fixing_end_date())?;
                let forecast_tau = c.index().day_counter().year_fraction(
                    c.fixing_value_date(),
                    c.fixing_end_date(),
                    None,
                    None,
                );
                let fwd_rate = (d0 / d1 - T::one()) / forecast_tau;
                let pay_df = df_disc(c.payment_date())?;
                pv += fwd_rate * c.accrual_fraction() * pay_df;
            }
            pv
        } else {
            // Single-curve / generic swap index floating leg: sum_j (D_fwd(d_{j-1})/D_fwd(d_j) - 1) * D_disc(d_j).
            let mut pv = T::zero();
            let mut prev = self.start_date;
            for (&(pay, _), &pay_df) in self.fixed_periods.iter().zip(&fixed_dfs) {
                let f0 = df_fwd(prev)?;
                let f1 = df_fwd(pay)?;
                pv += (f0 / f1 - T::one()) * pay_df;
                prev = pay;
            }
            pv
        };

        let swap_rate = float_pv / annuity;
        if !swap_rate.all_lanes_finite() {
            return Err(DatedCmsBondError::NonFiniteValue);
        }
        Ok((swap_rate, annuity, fixed_dfs, start_disc))
    }
}

fn period_to_months(p: Period) -> Option<i32> {
    match p {
        Period::Months(m) if m > 0 => Some(m),
        Period::Years(y) if y > 0 => Some(12 * y),
        _ => None,
    }
}

fn advance_period_unadjusted(d: Date, p: Period) -> Result<Date, DatedCmsBondError> {
    let months = period_to_months(p).ok_or(DatedCmsBondError::InvalidTerms(
        "swap tenor must be positive months or years",
    ))?;
    Ok(d.add_months(months, false))
}

/// Resolved dated CMS coupon (`gearing * S_cms + spread`, optional `cap` and `floor`).
#[derive(Debug, Clone, PartialEq)]
pub struct DatedCmsBondCoupon {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub reference_start: Date,
    pub reference_end: Date,
    pub payment_date: Date,
    pub fixing_date: Date,
    pub ex_coupon_date: Option<Date>,
    pub notional: f64,
    pub accrual_fraction: f64,
    pub day_counter: DayCounter,
    pub gearing: f64,
    pub spread: f64,
    pub cap: Option<f64>,
    pub floor: Option<f64>,
    pub in_arrears: bool,
    underlying_swap: ResolvedUnderlyingSwap,
}

impl DatedCmsBondCoupon {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        swap_index: &CmsSwapIndex,
        accrual_start: Date,
        accrual_end: Date,
        reference_period: Option<(Date, Date)>,
        payment_date: Date,
        ex_coupon_date: Option<Date>,
        day_counter: DayCounter,
        fixing_days: Option<u32>,
        fixing_convention: BusinessDayConvention,
        notional: f64,
        gearing: f64,
        spread: f64,
        cap: Option<f64>,
        floor: Option<f64>,
        in_arrears: bool,
    ) -> Result<Self, DatedCmsBondError> {
        let (ref_start, ref_end) = reference_period.unwrap_or((accrual_start, accrual_end));
        if accrual_start >= accrual_end
            || payment_date < accrual_start
            || ref_start >= ref_end
            || ex_coupon_date.is_some_and(|ex| ex > payment_date)
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "invalid CMS coupon accrual, reference, or payment dates",
            ));
        }
        if !notional.is_finite()
            || notional <= 0.0
            || !gearing.is_finite()
            || !spread.is_finite()
            || cap.is_some_and(|c| !c.is_finite())
            || floor.is_some_and(|f| !f.is_finite())
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "non-finite or non-positive CMS coupon notional/gearing/spread/cap/floor",
            ));
        }
        if let (Some(c), Some(f)) = (cap, floor)
            && c < f
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "CMS coupon cap cannot be strictly below floor",
            ));
        }
        let accrual_fraction =
            day_counter.year_fraction(accrual_start, accrual_end, Some(ref_start), Some(ref_end));
        if !accrual_fraction.is_finite() || accrual_fraction <= 0.0 {
            return Err(DatedCmsBondError::InvalidTerms(
                "CMS coupon accrual fraction must be strictly positive",
            ));
        }

        let lag = i32::try_from(fixing_days.unwrap_or(swap_index.settlement_days()))
            .map_err(|_| DatedCmsBondError::InvalidTerms("fixing_days overflow"))?;
        let anchor = if in_arrears {
            accrual_end
        } else {
            accrual_start
        };
        let fixing_date = swap_index.fixing_calendar().try_advance(
            anchor,
            Period::Days(-lag),
            fixing_convention,
            false,
        )?;
        let underlying_swap = swap_index.resolve_underlying_swap(fixing_date)?;

        Ok(Self {
            accrual_start,
            accrual_end,
            reference_start: ref_start,
            reference_end: ref_end,
            payment_date,
            fixing_date,
            ex_coupon_date,
            notional,
            accrual_fraction,
            day_counter,
            gearing,
            spread,
            cap,
            floor,
            in_arrears,
            underlying_swap,
        })
    }

    pub fn accrued_period(&self, settlement: Date) -> f64 {
        if settlement <= self.accrual_start || settlement > self.payment_date {
            0.0
        } else if self.ex_coupon_date.is_some_and(|ex| settlement >= ex) {
            -self.day_counter.year_fraction(
                settlement,
                settlement.max(self.accrual_end),
                Some(self.reference_start),
                Some(self.reference_end),
            )
        } else {
            self.day_counter.year_fraction(
                self.accrual_start,
                settlement.min(self.accrual_end),
                Some(self.reference_start),
                Some(self.reference_end),
            )
        }
    }

    /// Evaluate unadjusted forward swap rate, convexity-adjusted swaplet rate, optionlet rates,
    /// effective capped/floored coupon rate, expected cash amount, and discounted PV on `npv_date`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        SD: YieldTermStructure<T> + ?Sized,
        CD: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        forward: &F,
        swap_discount: &SD,
        coupon_discount: &CD,
        curve_clock: &DayCounter,
        npv_date: Date,
        fixings: &BTreeMap<Date, f64>,
        pricer: &CmsCouponPricer<T>,
    ) -> Result<DatedCmsBondCouponValuation<T>, DatedCmsBondError> {
        pricer.vol.validate()?;
        let disc_helper = CashflowDiscount::new(coupon_discount, curve_clock, npv_date)?;
        let pay_df_npv = if self.payment_date >= coupon_discount.reference_date() {
            disc_helper.at(self.payment_date)?
        } else {
            T::one()
        };

        if self.fixing_date <= as_of {
            let raw_fix = if self.gearing == 0.0 {
                0.0
            } else {
                *fixings
                    .get(&self.fixing_date)
                    .ok_or(DatedCmsBondError::MissingFixing(self.fixing_date))?
            };
            if !raw_fix.is_finite() {
                return Err(DatedCmsBondError::NonFiniteValue);
            }
            let unfloored = self.gearing * raw_fix + self.spread;
            let eff_rate = clamp_coupon_rate(T::from_f64(unfloored), self.cap, self.floor);
            let amount = eff_rate * (self.notional * self.accrual_fraction);
            let pv = amount * pay_df_npv;
            return Ok(DatedCmsBondCouponValuation {
                fixing_date: self.fixing_date,
                payment_date: self.payment_date,
                forward_swap_rate: T::from_f64(raw_fix),
                convexity_adjustment: T::zero(),
                adjusted_swap_rate: T::from_f64(raw_fix),
                swaplet_rate: T::from_f64(unfloored),
                caplet_rate: T::from_f64((unfloored - eff_rate.val()).max(0.0)),
                floorlet_rate: T::from_f64((eff_rate.val() - unfloored).max(0.0)),
                coupon_rate: eff_rate,
                expected_amount: amount,
                discounted_pv: pv,
            });
        }

        let (s0, annuity, fixed_dfs, start_disc) =
            self.underlying_swap
                .evaluate(forward, swap_discount, curve_clock)?;

        let ref_swap_disc = swap_discount.reference_date();
        let t_pay_swap_disc =
            curve_clock.year_fraction(ref_swap_disc, self.payment_date, None, None);
        let p_pay_swap = swap_discount.discount_factor(t_pay_swap_disc);
        if !p_pay_swap.all_lanes_finite() || p_pay_swap.val() <= 0.0 {
            return Err(DatedCmsBondError::NonFiniteValue);
        }

        let t_fix_vol = pricer
            .vol
            .day_counter()
            .year_fraction(as_of, self.fixing_date, None, None);
        if !t_fix_vol.is_finite() || t_fix_vol < 0.0 {
            return Err(DatedCmsBondError::InvalidTerms(
                "fixing date precedes valuation as_of date",
            ));
        }

        // Linear replication slope `slope_coeff` in:
        // E^A[(S_T - K)_+ * P(T_f, T_p)/A(T_f)] = (P_swap(0, T_p)/A_0) * Option(K)
        //                                       + slope_coeff * E^A[(S_T - K)_+ * (S_T - S_0)].
        // Under Hagan: `slope_coeff = G'(S_0) * A_0 / P_swap(0, T_p)` multiplied by `P_swap(0, T_p)`:
        // unit coupon rate = S_0 + (slope_total / P_swap(0, T_p)) * Var^A(S_T).
        let slope_total = match pricer.model {
            CmsPricerModel::HaganAnalytic(yc_model) => {
                let g_prime =
                    self.hagan_g_prime(yc_model, s0, &fixed_dfs, start_disc, ref_swap_disc)?;
                g_prime * annuity
            }
            CmsPricerModel::LinearTsr { mean_reversion } => {
                if !mean_reversion.all_lanes_finite() {
                    return Err(DatedCmsBondError::InvalidTerms(
                        "LinearTsr mean_reversion must be finite",
                    ));
                }
                let gsr_g = |d: Date| -> T {
                    let yf =
                        pricer
                            .vol
                            .day_counter()
                            .year_fraction(self.fixing_date, d, None, None);
                    one_minus_exp_over_x(mean_reversion * yf) * yf
                };
                let mut gx = T::zero();
                for (&(d, tau), &df) in self.underlying_swap.fixed_periods.iter().zip(&fixed_dfs) {
                    gx += df * tau * gsr_g(d);
                }
                let gamma = gx / annuity;
                let last_d = self.underlying_swap.maturity_date;
                let last_df = *fixed_dfs.last().unwrap();
                let denom = last_df * gsr_g(last_d) + s0 * annuity * gamma;
                if !denom.all_lanes_finite() || denom.val() == 0.0 {
                    return Err(DatedCmsBondError::NonFiniteValue);
                }
                let a_tsr = p_pay_swap * (gamma - gsr_g(self.payment_date)) / denom;
                a_tsr * annuity
            }
        };

        let ratio = slope_total / p_pay_swap;
        let convexity_adj = match &pricer.vol {
            CmsSwaptionVol::Normal { vol, .. } => {
                let variance = *vol * *vol * t_fix_vol;
                ratio * variance
            }
            CmsSwaptionVol::ShiftedLognormal { vol, shift, .. } => {
                let s_shifted = s0 + *shift;
                if s_shifted.val() <= 0.0 {
                    return Err(DatedCmsBondError::InvalidVolatility(
                        "forward swap rate plus shift must be strictly positive for ShiftedLognormal",
                    ));
                }
                let variance = *vol * *vol * t_fix_vol;
                // exp(v) - 1 via accurate Taylor expansion when v is tiny.
                let exp_m1 = if variance.val().abs() < 1e-6 {
                    variance * (T::one() + variance * (T::from_f64(0.5) + variance / 6.0))
                } else {
                    variance.exp() - T::one()
                };
                ratio * s_shifted * s_shifted * exp_m1
            }
        };

        let adjusted_swap_rate = s0 + convexity_adj;
        let swaplet_rate = adjusted_swap_rate * self.gearing + self.spread;

        let unit_optionlet_rate = |strike: f64, is_call: bool| -> Result<T, DatedCmsBondError> {
            cms_unit_optionlet_rate(s0, strike, t_fix_vol, ratio, &pricer.vol, is_call)
        };

        let mut caplet_rate = T::zero();
        let mut floorlet_rate = T::zero();
        if self.gearing > 0.0 {
            if let Some(c) = self.cap {
                let eff_cap = (c - self.spread) / self.gearing;
                caplet_rate = unit_optionlet_rate(eff_cap, true)? * self.gearing;
            }
            if let Some(f) = self.floor {
                let eff_floor = (f - self.spread) / self.gearing;
                floorlet_rate = unit_optionlet_rate(eff_floor, false)? * self.gearing;
            }
        } else if self.gearing < 0.0 {
            // QuantLib CappedFlooredCoupon convention when gearing < 0:
            // capping g*S + s <= c <=> S >= (c - s)/g (put with negative gearing subtracts upside);
            // flooring g*S + s >= f <=> S <= (f - s)/g (call with negative gearing adds downside protection).
            if let Some(c) = self.cap {
                let eff_strike = (c - self.spread) / self.gearing;
                floorlet_rate = unit_optionlet_rate(eff_strike, false)? * self.gearing;
            }
            if let Some(f) = self.floor {
                let eff_strike = (f - self.spread) / self.gearing;
                caplet_rate = unit_optionlet_rate(eff_strike, true)? * self.gearing;
            }
        } else {
            let fixed_clamped = clamp_coupon_rate(T::from_f64(self.spread), self.cap, self.floor);
            let expected_amount = fixed_clamped * (self.notional * self.accrual_fraction);
            return Ok(DatedCmsBondCouponValuation {
                fixing_date: self.fixing_date,
                payment_date: self.payment_date,
                forward_swap_rate: s0,
                convexity_adjustment: convexity_adj,
                adjusted_swap_rate,
                swaplet_rate,
                caplet_rate: T::zero(),
                floorlet_rate: T::zero(),
                coupon_rate: fixed_clamped,
                expected_amount,
                discounted_pv: expected_amount * pay_df_npv,
            });
        }

        let coupon_rate = swaplet_rate + floorlet_rate - caplet_rate;
        let expected_amount = coupon_rate * (self.notional * self.accrual_fraction);
        let discounted_pv = expected_amount * pay_df_npv;

        if ![
            s0,
            convexity_adj,
            adjusted_swap_rate,
            swaplet_rate,
            caplet_rate,
            floorlet_rate,
            coupon_rate,
            expected_amount,
            discounted_pv,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(DatedCmsBondError::NonFiniteValue);
        }

        Ok(DatedCmsBondCouponValuation {
            fixing_date: self.fixing_date,
            payment_date: self.payment_date,
            forward_swap_rate: s0,
            convexity_adjustment: convexity_adj,
            adjusted_swap_rate,
            swaplet_rate,
            caplet_rate,
            floorlet_rate,
            coupon_rate,
            expected_amount,
            discounted_pv,
        })
    }

    fn hagan_g_prime<T: Real>(
        &self,
        yc_model: HaganYieldCurveModel<T>,
        s0: T,
        fixed_dfs: &[T],
        start_disc: T,
        ref_date: Date,
    ) -> Result<T, DatedCmsBondError> {
        let dc = &self.underlying_swap.fixed_day_counter;
        let swap_start_t = dc.year_fraction(ref_date, self.underlying_swap.start_date, None, None);
        let first_pay_t = dc.year_fraction(
            ref_date,
            self.underlying_swap.first_fixed_payment,
            None,
            None,
        );
        let pay_t = dc.year_fraction(ref_date, self.payment_date, None, None);
        let denom_dt = first_pay_t - swap_start_t;
        if !denom_dt.is_finite() || denom_dt <= 0.0 {
            return Err(DatedCmsBondError::InvalidTerms(
                "invalid underlying swap first coupon period",
            ));
        }
        let delta = (pay_t - swap_start_t) / denom_dt;

        match yc_model {
            HaganYieldCurveModel::Standard => {
                let q = self.underlying_swap.fixed_frequency;
                let n = self.underlying_swap.swap_length_years * q;
                let a = T::one() + s0 / q;
                if a.val() <= 0.0 {
                    return Err(DatedCmsBondError::NonFiniteValue);
                }
                let aa = a - s0 * (delta / q);
                let a_pow_n = a.powf(n);
                let denom = a_pow_n - T::one();
                let b = a.powf(n - delta - 1.0) / denom;
                let sec_num = s0 * n * a.powf(n - 1.0);
                let sec_den = a.powf(delta) * denom * denom * q;
                Ok(aa * b - sec_num / sec_den)
            }
            HaganYieldCurveModel::ExactYield => {
                let mut c = -T::one();
                let mut der_c = T::zero();
                let tau0 = self.underlying_swap.fixed_periods[0].1;
                let b0 = T::one() / (T::one() + s0 * tau0);
                for &(_, tau) in &self.underlying_swap.fixed_periods {
                    let temp = T::one() / (T::one() + s0 * tau);
                    c *= temp;
                    der_c += temp * tau;
                }
                c = T::one() / (c + T::one());
                der_c *= c - c * c;
                let b0_d = b0.powf(delta);
                Ok(-b0_d * b0 * s0 * c * (delta * tau0) + b0_d * c + b0_d * s0 * der_c)
            }
            HaganYieldCurveModel::ParallelShifts => {
                self.hagan_g_prime_shifts(T::zero(), s0, fixed_dfs, start_disc, ref_date)
            }
            HaganYieldCurveModel::NonParallelShifts { mean_reversion } => {
                if !mean_reversion.all_lanes_finite() {
                    return Err(DatedCmsBondError::InvalidTerms(
                        "NonParallelShifts mean_reversion must be finite",
                    ));
                }
                self.hagan_g_prime_shifts(mean_reversion, s0, fixed_dfs, start_disc, ref_date)
            }
        }
    }

    fn hagan_g_prime_shifts<T: Real>(
        &self,
        mean_reversion: T,
        s0: T,
        fixed_dfs: &[T],
        start_disc: T,
        ref_date: Date,
    ) -> Result<T, DatedCmsBondError> {
        let dc = &self.underlying_swap.fixed_day_counter;
        let t_start = dc.year_fraction(ref_date, self.underlying_swap.start_date, None, None);
        let shape = |d: Date| -> T {
            let x = dc.year_fraction(ref_date, d, None, None) - t_start;
            one_minus_exp_over_x(mean_reversion * x) * x
        };
        let shaped_pay = shape(self.payment_date);
        let shaped_swap: Vec<T> = self
            .underlying_swap
            .fixed_periods
            .iter()
            .map(|&(d, _)| shape(d))
            .collect();
        let last_df = *fixed_dfs.last().unwrap();
        let last_shaped = *shaped_swap.last().unwrap();
        let discount_ratio = last_df / start_disc;

        // Solve sum_i s0 * tau_i * df_i * exp(-shaped_i * x) + df_N * exp(-shaped_N * x) - start_disc = 0.
        // For single-curve swaps this root is identically x = 0.
        let res_at_zero = {
            let mut sum = T::zero();
            for ((&(_, tau), &df), _) in self
                .underlying_swap
                .fixed_periods
                .iter()
                .zip(fixed_dfs)
                .zip(&shaped_swap)
            {
                sum += df * tau;
            }
            s0 * sum + last_df - start_disc
        };
        let x_shift =
            if res_at_zero.val().abs() <= 1e-14 && !res_at_zero.has_nonzero_derivative_lanes() {
                T::zero()
            } else {
                brent_solve_ad(
                    |x: T| {
                        let mut sum = T::zero();
                        for ((&(_, tau), &df), &sh) in self
                            .underlying_swap
                            .fixed_periods
                            .iter()
                            .zip(fixed_dfs)
                            .zip(&shaped_swap)
                        {
                            sum += df * tau * (-sh * x).exp();
                        }
                        s0 * sum + last_df * (-last_shaped * x).exp() - start_disc
                    },
                    -20.0,
                    20.0,
                    1e-13,
                    128,
                )
                .map_err(|_| DatedCmsBondError::NonFiniteValue)?
            };

        let exp_last = (-last_shaped * x_shift).exp();
        let exp_pay = (-shaped_pay * x_shift).exp();
        let z_den = T::one() - discount_ratio * exp_last;
        let func_z = exp_pay / z_den;
        let der_z = (-shaped_pay * exp_pay * z_den - last_shaped * exp_pay * (T::one() - z_den))
            / (z_den * z_den);

        let mut sqrt_den = T::zero();
        let mut der_sqrt_den = T::zero();
        for ((&(_, tau), &df), &sh) in self
            .underlying_swap
            .fixed_periods
            .iter()
            .zip(fixed_dfs)
            .zip(&shaped_swap)
        {
            let term = df * tau * (-sh * x_shift).exp();
            sqrt_den += term;
            der_sqrt_den -= sh * term;
        }
        let num_rs = last_shaped * last_df * exp_last * sqrt_den
            - (start_disc - last_df * exp_last) * der_sqrt_den;
        let der_rs = num_rs / (sqrt_den * sqrt_den);

        Ok(func_z + s0 * der_z / der_rs)
    }
}

fn one_minus_exp_over_x<T: Real>(x: T) -> T {
    if x.val().abs() < 0.5 {
        let mut term = T::one();
        let mut sum = term;
        for n in 1..=20 {
            term *= -x / (n + 1) as f64;
            sum += term;
        }
        sum
    } else {
        (T::one() - (-x).exp()) / x
    }
}

fn clamp_coupon_rate<T: Real>(mut r: T, cap: Option<f64>, floor: Option<f64>) -> T {
    if let Some(c) = cap {
        r = r.min_val(T::from_f64(c));
    }
    if let Some(f) = floor {
        r = r.max_val(T::from_f64(f));
    }
    r
}

fn cms_unit_optionlet_rate<T: Real>(
    s0: T,
    strike: f64,
    expiry: f64,
    slope_over_df: T,
    vol: &CmsSwaptionVol<T>,
    is_call: bool,
) -> Result<T, DatedCmsBondError> {
    let k = T::from_f64(strike);
    let sign = if is_call { 1.0 } else { -1.0 };

    match vol {
        CmsSwaptionVol::Normal { vol: sigma, .. } => {
            let t = T::from_f64(expiry);
            let vanilla = bachelier_price(s0, k, *sigma, t, T::one(), is_call);
            if expiry <= 0.0 || sigma.val() <= 0.0 {
                return Ok(vanilla);
            }
            let variance = *sigma * *sigma * expiry;
            let std_dev = *sigma * expiry.sqrt();
            let d = (s0 - k) / std_dev;
            let prob = (d * sign).norm_cdf();
            Ok(vanilla + slope_over_df * variance * prob * sign)
        }
        CmsSwaptionVol::ShiftedLognormal {
            vol: sigma, shift, ..
        } => {
            let s_tilde = s0 + *shift;
            let k_tilde = strike + shift.val();
            if s_tilde.val() <= 0.0 {
                return Err(DatedCmsBondError::InvalidVolatility(
                    "shifted forward swap rate must be strictly positive",
                ));
            }
            let variance = *sigma * *sigma * expiry;
            let exp_m1 = if variance.val().abs() < 1e-6 {
                variance * (T::one() + variance * (T::from_f64(0.5) + variance / 6.0))
            } else {
                variance.exp() - T::one()
            };

            // Strike at or below the displacement lower bound: S_T + shift > 0 almost surely.
            if k_tilde <= 0.0 {
                return if is_call {
                    Ok((s0 - strike) + slope_over_df * s_tilde * s_tilde * exp_m1)
                } else {
                    Ok(T::zero())
                };
            }

            let k_tilde_t = T::from_f64(strike) + *shift;
            let diff = s0 - strike;
            let vanilla = black76_with_difference(
                s_tilde,
                k_tilde_t,
                diff,
                *sigma,
                T::from_f64(expiry),
                is_call,
            );
            if expiry <= 0.0 || sigma.val() <= 0.0 {
                return Ok(vanilla);
            }

            let std_dev = *sigma * expiry.sqrt();
            let ln_ratio = (s_tilde / k_tilde_t).ln();
            let d32 = (ln_ratio + variance * 1.5) / std_dev;
            let d12 = (ln_ratio + variance * 0.5) / std_dev;
            let dm12 = (ln_ratio - variance * 0.5) / std_dev;

            let n32 = (d32 * sign).norm_cdf();
            let n12 = (d12 * sign).norm_cdf();
            let nm12 = (dm12 * sign).norm_cdf();

            let conv_term = s_tilde
                * (s_tilde * variance.exp() * n32 - (s_tilde + k_tilde_t) * n12 + k_tilde_t * nm12)
                * sign;
            Ok(vanilla + slope_over_df * conv_term)
        }
    }
}

/// Per-coupon diagnostic and valuation breakdown for a [`DatedCmsRateBond`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedCmsBondCouponValuation<T: Real = f64> {
    pub fixing_date: Date,
    pub payment_date: Date,
    pub forward_swap_rate: T,
    pub convexity_adjustment: T,
    pub adjusted_swap_rate: T,
    pub swaplet_rate: T,
    pub caplet_rate: T,
    pub floorlet_rate: T,
    pub coupon_rate: T,
    pub expected_amount: T,
    pub discounted_pv: T,
}

/// Schedule builder parameters for [`DatedCmsRateBond::from_schedule`] (`QuantLib::CmsRateBond`).
#[derive(Debug, Clone)]
pub struct DatedCmsBondTerms {
    pub issue_date: Date,
    pub face_amount: f64,
    pub swap_index: CmsSwapIndex,
    pub payment_day_counter: DayCounter,
    pub payment_convention: BusinessDayConvention,
    pub payment_lag_days: u32,
    pub fixing_days: Option<u32>,
    pub fixing_convention: BusinessDayConvention,
    pub gearings: Vec<f64>,
    pub spreads: Vec<f64>,
    pub caps: Vec<Option<f64>>,
    pub floors: Vec<Option<f64>>,
    pub in_arrears: bool,
    pub ex_coupon_days: Option<(Arc<BitsetCalendar>, u32)>,
    pub redemption_per_100: f64,
}

impl DatedCmsBondTerms {
    pub fn plain(
        issue_date: Date,
        face_amount: f64,
        swap_index: CmsSwapIndex,
        payment_day_counter: DayCounter,
    ) -> Self {
        Self {
            issue_date,
            face_amount,
            swap_index,
            payment_day_counter,
            payment_convention: BusinessDayConvention::Following,
            payment_lag_days: 0,
            fixing_days: None,
            fixing_convention: BusinessDayConvention::Preceding,
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: Vec::new(),
            floors: Vec::new(),
            in_arrears: false,
            ex_coupon_days: None,
            redemption_per_100: 100.0,
        }
    }
}

/// Full settlement-aware valuation of a [`DatedCmsRateBond`].
#[derive(Debug, Clone, PartialEq)]
pub struct DatedCmsBondValuation<T: Real = f64> {
    /// Currency present value discounted to `dates.npv_date`.
    pub npv: T,
    /// Currency present value compounded/discounted to `dates.settlement`.
    pub settlement_value: T,
    /// Accrued interest in currency units at `dates.settlement`.
    pub accrued_amount: T,
    /// Accrued interest per 100 remaining face at `dates.settlement` (`Bond::accruedAmount`).
    pub accrued_per_100: T,
    /// Dirty price per 100 remaining face at `dates.settlement`.
    pub dirty_price: T,
    /// Clean price per 100 remaining face at `dates.settlement` (`dirty_price - accrued_per_100`).
    pub clean_price: T,
    /// Entitled coupon valuation breakdown.
    pub coupon_valuations: Vec<DatedCmsBondCouponValuation<T>>,
}

/// Dated CMS-rate bond (`QuantLib::CmsRateBond`).
#[derive(Debug, Clone, PartialEq)]
pub struct DatedCmsRateBond {
    issue_date: Date,
    coupons: Vec<DatedCmsBondCoupon>,
    principal: Vec<DatedPrincipal>,
}

impl DatedCmsRateBond {
    pub fn try_new(
        issue_date: Date,
        coupons: Vec<DatedCmsBondCoupon>,
        principal: Vec<DatedPrincipal>,
    ) -> Result<Self, DatedCmsBondError> {
        let maturity = principal
            .last()
            .ok_or(DatedCmsBondError::InvalidTerms(
                "CMS bond requires at least one principal redemption",
            ))?
            .payment_date;
        if principal
            .windows(2)
            .any(|w| w[0].payment_date > w[1].payment_date)
            || coupons
                .windows(2)
                .any(|w| w[0].payment_date > w[1].payment_date)
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "CMS bond coupons and principal payments must be ordered by payment_date",
            ));
        }
        for p in &principal {
            if p.payment_date <= issue_date
                || !p.face_repaid.is_finite()
                || p.face_repaid <= 0.0
                || !p.amount.is_finite()
                || p.amount < 0.0
            {
                return Err(DatedCmsBondError::InvalidTerms(
                    "invalid CMS bond principal payment",
                ));
            }
        }
        for c in &coupons {
            if c.payment_date <= issue_date || c.payment_date > maturity {
                return Err(DatedCmsBondError::InvalidTerms(
                    "CMS coupon payment_date must lie in (issue_date, maturity]",
                ));
            }
        }
        Ok(Self {
            issue_date,
            coupons,
            principal,
        })
    }

    /// Build a bullet [`DatedCmsRateBond`] from an accrual schedule, matching `QuantLib::CmsRateBond`.
    pub fn from_schedule(
        schedule: &Schedule,
        coupon_tenor: Period,
        terms: DatedCmsBondTerms,
    ) -> Result<Self, DatedCmsBondError> {
        if !terms.face_amount.is_finite()
            || terms.face_amount <= 0.0
            || !terms.redemption_per_100.is_finite()
            || terms.redemption_per_100 < 0.0
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "face_amount must be positive and redemption_per_100 non-negative",
            ));
        }
        let dates = schedule.dates();
        if dates.len() < 2 {
            return Err(DatedCmsBondError::InvalidTerms(
                "CMS bond schedule requires at least two dates",
            ));
        }
        let references = schedule.coupon_reference_periods(coupon_tenor)?;
        let pay_lag = i32::try_from(terms.payment_lag_days)
            .map_err(|_| DatedCmsBondError::InvalidTerms("payment_lag_days overflow"))?;
        let n = dates.len() - 1;
        let mut coupons = Vec::with_capacity(n);

        for (i, w) in dates.windows(2).enumerate() {
            let pay_date = schedule.calendar.try_advance(
                w[1],
                Period::Days(pay_lag),
                terms.payment_convention,
                false,
            )?;
            let ex_date = match &terms.ex_coupon_days {
                Some((cal, days)) if *days > 0 => {
                    let ex_lag = i32::try_from(*days)
                        .map_err(|_| DatedCmsBondError::InvalidTerms("ex_coupon_days overflow"))?;
                    Some(cal.try_advance(
                        pay_date,
                        Period::Days(-ex_lag),
                        BusinessDayConvention::Preceding,
                        false,
                    )?)
                }
                _ => None,
            };
            let gearing = slice_or_last(&terms.gearings, i, 1.0);
            let spread = slice_or_last(&terms.spreads, i, 0.0);
            let cap = slice_or_last(&terms.caps, i, None);
            let floor = slice_or_last(&terms.floors, i, None);
            coupons.push(DatedCmsBondCoupon::try_new(
                &terms.swap_index,
                w[0],
                w[1],
                Some(references[i]),
                pay_date,
                ex_date,
                terms.payment_day_counter.clone(),
                terms.fixing_days,
                terms.fixing_convention,
                terms.face_amount,
                gearing,
                spread,
                cap,
                floor,
                terms.in_arrears,
            )?);
        }

        let redemption_date = coupons.last().unwrap().payment_date;
        let principal = vec![DatedPrincipal {
            payment_date: redemption_date,
            face_repaid: terms.face_amount,
            amount: terms.face_amount * (terms.redemption_per_100 / 100.0),
        }];
        Self::try_new(terms.issue_date, coupons, principal)
    }

    pub fn issue_date(&self) -> Date {
        self.issue_date
    }

    pub fn maturity_date(&self) -> Date {
        self.principal.last().unwrap().payment_date
    }

    pub fn cms_coupons(&self) -> &[DatedCmsBondCoupon] {
        &self.coupons
    }

    pub fn principal_payments(&self) -> &[DatedPrincipal] {
        &self.principal
    }

    pub fn outstanding_face(&self, settlement: Date) -> Result<f64, DatedCmsBondError> {
        let idx = self
            .principal
            .partition_point(|p| p.payment_date <= settlement);
        if settlement < self.issue_date || idx == self.principal.len() {
            return Err(DatedCmsBondError::NotTradable(settlement));
        }
        Ok(self.principal[idx..].iter().map(|p| p.face_repaid).sum())
    }

    /// Single-curve valuation where forwarding, swap discounting, and bond discounting share `curve`.
    pub fn value_single_curve<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        dates: SwapValuationDates,
        curve: &C,
        curve_clock: &DayCounter,
        fixings: &BTreeMap<Date, f64>,
        pricer: &CmsCouponPricer<T>,
    ) -> Result<DatedCmsBondValuation<T>, DatedCmsBondError> {
        self.value(
            as_of,
            dates,
            curve,
            curve,
            curve,
            curve_clock,
            fixings,
            pricer,
        )
    }

    /// Full multi-curve valuation (`forward`, `swap_discount`, `bond_discount`) with a constant/parametric [`CmsCouponPricer`].
    #[allow(clippy::too_many_arguments)]
    pub fn value<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        SD: YieldTermStructure<T> + ?Sized,
        BD: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        dates: SwapValuationDates,
        forward: &F,
        swap_discount: &SD,
        bond_discount: &BD,
        curve_clock: &DayCounter,
        fixings: &BTreeMap<Date, f64>,
        pricer: &CmsCouponPricer<T>,
    ) -> Result<DatedCmsBondValuation<T>, DatedCmsBondError> {
        self.value_with_pricer_fn(
            as_of,
            dates,
            forward,
            swap_discount,
            bond_discount,
            curve_clock,
            fixings,
            |_| pricer.clone(),
        )
    }

    /// Full multi-curve valuation allowing per-coupon swaption volatility lookup (e.g., from a swaption vol matrix).
    #[allow(clippy::too_many_arguments)]
    pub fn value_with_pricer_fn<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        SD: YieldTermStructure<T> + ?Sized,
        BD: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        dates: SwapValuationDates,
        forward: &F,
        swap_discount: &SD,
        bond_discount: &BD,
        curve_clock: &DayCounter,
        fixings: &BTreeMap<Date, f64>,
        mut pricer_for_coupon: impl FnMut(&DatedCmsBondCoupon) -> CmsCouponPricer<T>,
    ) -> Result<DatedCmsBondValuation<T>, DatedCmsBondError> {
        if !dates.valid(as_of, bond_discount.reference_date()) {
            return Err(DatedCmsBondError::InvalidTerms(
                "invalid SwapValuationDates relative to as_of or discount reference_date",
            ));
        }
        let face = self.outstanding_face(dates.settlement)?;
        let disc = CashflowDiscount::new(bond_discount, curve_clock, dates.npv_date)?;
        let settle_df = disc.at(dates.settlement)?;

        // Determine next cashflow payment date strictly after settlement (or >= settlement if included)
        // for QuantLib `CashFlows::accruedAmount`.
        let next_coupon_pay = self
            .coupons
            .iter()
            .map(|c| c.payment_date)
            .chain(self.principal.iter().map(|p| p.payment_date))
            .filter(|&d| dates.entitled(d))
            .min();

        let mut npv = T::zero();
        let mut accrued_amount = T::zero();
        let mut coupon_valuations = Vec::new();

        for c in &self.coupons {
            let entitled_date = dates.entitled(c.payment_date);
            let ex_detached = c.ex_coupon_date.is_some_and(|ex| dates.settlement >= ex);
            let is_next_pay = next_coupon_pay == Some(c.payment_date);
            let acc_period = if is_next_pay {
                c.accrued_period(dates.settlement)
            } else {
                0.0
            };

            if (!entitled_date || ex_detached) && acc_period == 0.0 {
                continue;
            }

            let pricer = pricer_for_coupon(c);
            let c_val = c.evaluate(
                as_of,
                forward,
                swap_discount,
                bond_discount,
                curve_clock,
                dates.npv_date,
                fixings,
                &pricer,
            )?;

            if acc_period != 0.0 {
                accrued_amount += c_val.coupon_rate * (c.notional * acc_period);
            }
            if entitled_date && !ex_detached {
                npv += c_val.discounted_pv;
                coupon_valuations.push(c_val);
            }
        }

        for p in &self.principal {
            if dates.entitled(p.payment_date) {
                npv += disc.at(p.payment_date)? * p.amount;
            }
        }

        let settlement_value = npv / settle_df;
        let accrued_per_100 = (accrued_amount / face) * 100.0;
        let dirty_price = (settlement_value / face) * 100.0;
        let clean_price = dirty_price - accrued_per_100;

        if ![
            npv,
            settlement_value,
            accrued_amount,
            accrued_per_100,
            dirty_price,
            clean_price,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(DatedCmsBondError::NonFiniteValue);
        }

        Ok(DatedCmsBondValuation {
            npv,
            settlement_value,
            accrued_amount,
            accrued_per_100,
            dirty_price,
            clean_price,
            coupon_valuations,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn accrued_amount<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        SD: YieldTermStructure<T> + ?Sized,
        BD: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        settlement: Date,
        forward: &F,
        swap_discount: &SD,
        bond_discount: &BD,
        curve_clock: &DayCounter,
        fixings: &BTreeMap<Date, f64>,
        pricer: &CmsCouponPricer<T>,
    ) -> Result<T, DatedCmsBondError> {
        Ok(self
            .value(
                as_of,
                SwapValuationDates {
                    settlement,
                    npv_date: as_of,
                    include_settlement_payments: false,
                },
                forward,
                swap_discount,
                bond_discount,
                curve_clock,
                fixings,
                pricer,
            )?
            .accrued_amount)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn accrued_per_100<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        SD: YieldTermStructure<T> + ?Sized,
        BD: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        settlement: Date,
        forward: &F,
        swap_discount: &SD,
        bond_discount: &BD,
        curve_clock: &DayCounter,
        fixings: &BTreeMap<Date, f64>,
        pricer: &CmsCouponPricer<T>,
    ) -> Result<T, DatedCmsBondError> {
        Ok(self
            .value(
                as_of,
                SwapValuationDates {
                    settlement,
                    npv_date: as_of,
                    include_settlement_payments: false,
                },
                forward,
                swap_discount,
                bond_discount,
                curve_clock,
                fixings,
                pricer,
            )?
            .accrued_per_100)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dirty_price<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        SD: YieldTermStructure<T> + ?Sized,
        BD: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        settlement: Date,
        forward: &F,
        swap_discount: &SD,
        bond_discount: &BD,
        curve_clock: &DayCounter,
        fixings: &BTreeMap<Date, f64>,
        pricer: &CmsCouponPricer<T>,
    ) -> Result<T, DatedCmsBondError> {
        Ok(self
            .value(
                as_of,
                SwapValuationDates {
                    settlement,
                    npv_date: as_of,
                    include_settlement_payments: false,
                },
                forward,
                swap_discount,
                bond_discount,
                curve_clock,
                fixings,
                pricer,
            )?
            .dirty_price)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clean_price<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        SD: YieldTermStructure<T> + ?Sized,
        BD: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        settlement: Date,
        forward: &F,
        swap_discount: &SD,
        bond_discount: &BD,
        curve_clock: &DayCounter,
        fixings: &BTreeMap<Date, f64>,
        pricer: &CmsCouponPricer<T>,
    ) -> Result<T, DatedCmsBondError> {
        Ok(self
            .value(
                as_of,
                SwapValuationDates {
                    settlement,
                    npv_date: as_of,
                    include_settlement_payments: false,
                },
                forward,
                swap_discount,
                bond_discount,
                curve_clock,
                fixings,
                pricer,
            )?
            .clean_price)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn npv<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        SD: YieldTermStructure<T> + ?Sized,
        BD: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        dates: SwapValuationDates,
        forward: &F,
        swap_discount: &SD,
        bond_discount: &BD,
        curve_clock: &DayCounter,
        fixings: &BTreeMap<Date, f64>,
        pricer: &CmsCouponPricer<T>,
    ) -> Result<T, DatedCmsBondError> {
        Ok(self
            .value(
                as_of,
                dates,
                forward,
                swap_discount,
                bond_discount,
                curve_clock,
                fixings,
                pricer,
            )?
            .npv)
    }
}

fn slice_or_last<V: Copy>(slice: &[V], idx: usize, default: V) -> V {
    if slice.is_empty() {
        default
    } else if idx < slice.len() {
        slice[idx]
    } else {
        *slice.last().unwrap()
    }
}
