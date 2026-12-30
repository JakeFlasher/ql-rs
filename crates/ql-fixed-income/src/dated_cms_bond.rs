//! Dated Constant-Maturity-Swap (CMS) rate bond and analytic CMS coupon pricers
//! (`QuantLib::CmsRateBond`, `AnalyticHaganPricer`, and `LinearTsrPricer`).
//!
//! Supports swap-indexed coupons (`gearing * S_cms + spread`, optional `cap` and `floor`,
//! fixing in advance or in arrears, ex-coupon dates, historical fixings), single- or
//! dual-curve forwarding and discounting, and Hagan analytic replication (`Standard`,
//! `ExactYield`, `ParallelShifts`, `NonParallelShifts`) plus `LinearTsr` (`mean_reversion`)
//! convexity adjustment under Normal (Bachelier) and Shifted-Lognormal swaption volatility
//! across `f64`, `Dual<N>`, `Dual2<N>`, and `TapeVar`.

use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, SwapValuationDates, YieldTermStructure,
    curve_time, ex_coupon_accrual_fraction,
};
use ql_instruments::{DatedPrincipal, IborCoupon, IborCouponConvention, IborCouponError};
use ql_math::brent_solve_ad_analytic;
use ql_math::ou_moments::{decay_moment2, decay_ratio};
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
            .try_adjust(fixing_date, BusinessDayConvention::Following)?;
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
        let end = self.fixing_calendar.try_advance(
            start,
            self.swap_tenor,
            BusinessDayConvention::Unadjusted,
            false,
        )?;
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

        let fixed_months = period_to_months(self.fixed_leg_tenor).expect("validated CMS tenor");

        Ok(ResolvedUnderlyingSwap {
            start_date: f_dates[0],
            first_fixed_payment: f_dates[1],
            maturity_date: *f_dates.last().unwrap(),
            fixed_day_counter: self.fixed_leg_day_counter.clone(),
            fixed_periods,
            float_coupons,
            fixed_frequency: 12. / f64::from(fixed_months),
            fixing_date,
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
        ql_ad::TapeScope::rollback_on_err(|| {
            Ok(swap.evaluate(forward, swap_discount, curve_clock)?.0)
        })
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
    fixing_date: Date,
}

fn discount_on<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    clock: &DayCounter,
    date: Date,
) -> Result<T, DatedCmsBondError> {
    let t = curve_time(clock, curve.reference_date(), date);
    if !t.is_finite() || t < 0. {
        return Err(DatedCmsBondError::NonFiniteValue);
    }
    let df = curve.discount_factor(t);
    (df.all_lanes_finite() && df.val() > 0.)
        .then_some(df)
        .ok_or(DatedCmsBondError::NonFiniteValue)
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

        let df_disc = |d| discount_on(swap_discount, curve_clock, d);
        let df_fwd = |d| discount_on(forward, curve_clock, d);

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
        Period::Years(y) if y > 0 => y.checked_mul(12),
        _ => None,
    }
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
        let accrual_fraction =
            day_counter.year_fraction(accrual_start, accrual_end, Some(ref_start), Some(ref_end));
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

        let coupon = Self {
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
        };
        coupon.validate()?;
        Ok(coupon)
    }

    fn validate(&self) -> Result<(), DatedCmsBondError> {
        if self.accrual_start >= self.accrual_end
            || self.payment_date < self.accrual_start
            || self.reference_start >= self.reference_end
            || self.fixing_date != self.underlying_swap.fixing_date
            || (self.gearing != 0. && self.fixing_date > self.payment_date)
            || self.ex_coupon_date.is_some_and(|ex| ex > self.payment_date)
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "invalid CMS coupon accrual, reference, or payment dates",
            ));
        }
        if !self.notional.is_finite()
            || self.notional <= 0.0
            || !self.gearing.is_finite()
            || !self.spread.is_finite()
            || self.cap.is_some_and(|c| !c.is_finite())
            || self.floor.is_some_and(|f| !f.is_finite())
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "invalid CMS coupon notional, gearing, spread, cap or floor",
            ));
        }
        if let (Some(c), Some(f)) = (self.cap, self.floor)
            && c < f
        {
            return Err(DatedCmsBondError::InvalidTerms(
                "CMS coupon cap cannot be strictly below floor",
            ));
        }
        if !self.accrual_fraction.is_finite() || self.accrual_fraction <= 0.0 {
            return Err(DatedCmsBondError::InvalidTerms(
                "CMS coupon accrual fraction must be strictly positive",
            ));
        }

        Ok(())
    }

    pub fn accrued_period(&self, settlement: Date) -> f64 {
        self.checked_accrued_period(settlement).unwrap_or(f64::NAN)
    }

    fn checked_accrued_period(&self, settlement: Date) -> Result<f64, DatedCmsBondError> {
        if settlement <= self.accrual_start || settlement > self.payment_date {
            return Ok(0.);
        }
        Ok(ex_coupon_accrual_fraction(
            settlement,
            self.accrual_start,
            self.accrual_end,
            self.payment_date,
            self.ex_coupon_date,
            &self.day_counter,
            (self.reference_start, self.reference_end),
        )?
        .unwrap_or(0.))
    }

    fn cash_amount<T: Real>(&self, rate: T, period: f64) -> T {
        let scale = ql_ad::ScaledJetCoeff::from_f64(self.notional) * period;
        T::sum_products(&[(scale, [rate])])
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
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            pricer.vol.validate()?;
            let disc_helper = CashflowDiscount::new(coupon_discount, curve_clock, npv_date)?;
            let pay_df_npv = if self.payment_date >= coupon_discount.reference_date() {
                disc_helper.at(self.payment_date)?
            } else {
                T::one()
            };

            let valuation = |s0: T,
                             convexity_adj: T,
                             adjusted_swap_rate: T,
                             swaplet_rate: T,
                             caplet_rate: T,
                             floorlet_rate: T,
                             coupon_rate: T| {
                let expected_amount = self.cash_amount(coupon_rate, self.accrual_fraction);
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
            };

            // Zero gearing is a fixed coupon, including before the scheduled reset.
            if self.gearing == 0. || self.fixing_date <= as_of {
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
                let fixing = T::from_f64(raw_fix);
                return valuation(
                    fixing,
                    T::zero(),
                    fixing,
                    T::from_f64(unfloored),
                    T::from_f64((unfloored - eff_rate.val()).max(0.0)),
                    T::from_f64((eff_rate.val() - unfloored).max(0.0)),
                    eff_rate,
                );
            }

            let (s0, annuity, fixed_dfs, start_disc) =
                self.underlying_swap
                    .evaluate(forward, swap_discount, curve_clock)?;

            let ref_swap_disc = swap_discount.reference_date();
            let p_pay_swap = discount_on(swap_discount, curve_clock, self.payment_date)?;

            let vol_clock = pricer.vol.day_counter();
            let t_fix_vol = curve_time(vol_clock, as_of, self.fixing_date);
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
                        let yf = curve_time(vol_clock, self.fixing_date, d);
                        decay_ratio(mean_reversion * yf) * yf
                    };
                    let mut gx = T::zero();
                    for (&(d, tau), &df) in
                        self.underlying_swap.fixed_periods.iter().zip(&fixed_dfs)
                    {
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
                    ratio * s_shifted * s_shifted * variance.exp_m1()
                }
            };

            let adjusted_swap_rate = s0 + convexity_adj;
            let swaplet_rate = adjusted_swap_rate * self.gearing + self.spread;

            let unit_optionlet_rate =
                |strike: f64, is_call: bool| -> Result<T, DatedCmsBondError> {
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
            }
            let coupon_rate = match (self.cap, self.floor) {
                (Some(cap), Some(floor)) if cap == floor => T::from_f64(cap),
                _ => swaplet_rate + floorlet_rate - caplet_rate,
            };
            valuation(
                s0,
                convexity_adj,
                adjusted_swap_rate,
                swaplet_rate,
                caplet_rate,
                floorlet_rate,
                coupon_rate,
            )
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
                let n = self.underlying_swap.fixed_periods.len() as f64;
                let z = s0 / q;
                if z.val() <= -1. {
                    return Err(DatedCmsBondError::NonFiniteValue);
                }
                // With y=log(1+S/q) and E(x)=∫exp(-xu)du on [0,1],
                // G = (q/n) exp(-δy) E(-y)/E(ny). Both ratios are regular at S=0.
                let y = z.ln_1p();
                let a = decay_ratio(-y);
                let b = decay_ratio(y * n);
                let mean_a = T::one() - decay_moment2(-y) / a;
                let mean_b = T::one() - decay_moment2(y * n) / b;
                let g = (-y * delta).exp() * (a / b) * (q / n);
                Ok(g * (mean_a + mean_b * n - delta) / ((T::one() + z) * q))
            }
            HaganYieldCurveModel::ExactYield => {
                // G is the payment discount divided by the cash annuity.
                let mut discount = T::one();
                let mut duration = T::zero();
                let mut annuity = T::zero();
                let mut weighted = T::zero();
                for &(_, tau) in &self.underlying_swap.fixed_periods {
                    let den = T::one() + s0 * tau;
                    if den.val() <= 0. {
                        return Err(DatedCmsBondError::NonFiniteValue);
                    }
                    discount /= den;
                    duration += T::from_f64(tau) / den;
                    let weight = discount * tau;
                    annuity += weight;
                    weighted += weight * duration;
                }
                let tau = self.underlying_swap.fixed_periods[0].1;
                let g = (-(s0 * tau).ln_1p() * delta).exp() / annuity;
                let pay_duration = T::from_f64(delta * tau) / (T::one() + s0 * tau);
                Ok(g * (weighted / annuity - pay_duration))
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
            decay_ratio(mean_reversion * x) * x
        };
        let shaped_pay = shape(self.payment_date);
        let fixed: Vec<_> = self
            .underlying_swap
            .fixed_periods
            .iter()
            .zip(fixed_dfs)
            .map(|(&(d, tau), &df)| (shape(d), df * tau))
            .collect();
        let last_df = *fixed_dfs.last().unwrap();
        let last_shape = fixed.last().unwrap().0;

        // F(x) = S A(x) + D_N(x) - D_0. Scale all terms by exp(anchor*x)
        // so neither endpoint of a long swap overflows the shift bracket.
        let moments = |x: T| {
            let anchor = if x.val() < 0. { last_shape } else { T::zero() };
            let mut a = T::zero();
            let mut da = T::zero();
            let mut dda = 0.;
            for &(h, weight) in &fixed {
                let b = anchor - h;
                let p = weight * (b * x).exp();
                a += p;
                da += b * p;
                dda += b.val().powi(2) * p.val();
            }
            let start = start_disc * (anchor * x).exp();
            let end_b = anchor - last_shape;
            let end = last_df * (end_b * x).exp();
            let f = s0 * a + end - start;
            let df = s0 * da + end_b * end - anchor * start;
            let ddf = s0.val() * dda + end_b.val().powi(2) * end.val()
                - anchor.val().powi(2) * start.val();
            (f, df, ddf, a, da, anchor)
        };
        let unshifted = ql_ad::TapeScope::probe(|| {
            let f = moments(T::zero()).0;
            f.val().abs() <= 1e-14 && !f.has_nonzero_derivative_lanes()
        });
        let x = if unshifted {
            T::zero()
        } else {
            brent_solve_ad_analytic(
                |x| moments(x).0,
                |x| {
                    let (_, slope, curvature, ..) = moments(T::from_f64(x));
                    (slope, curvature)
                },
                -20.,
                20.,
                1e-13,
                128,
            )
            .map_err(|_| DatedCmsBondError::NonFiniteValue)?
        };
        // At the root G(x) = D_pay(x)/A(x) and dS/dx = -F′(x)/A(x).
        let (_, slope, _, a, da, anchor) = moments(x);
        let b = anchor - shaped_pay;
        let pay = start_disc * (b * x).exp();
        Ok(pay * (da / a - b) / slope)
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
    let intrinsic_weight = || {
        let signed_gap = (s0.val() - strike) * sign;
        if signed_gap == 0. {
            0.5
        } else {
            f64::from(signed_gap > 0.)
        }
    };

    match vol {
        CmsSwaptionVol::Normal { vol: sigma, .. } => {
            let t = T::from_f64(expiry);
            let vanilla = bachelier_price(s0, k, *sigma, t, T::one(), is_call);
            let variance = *sigma * *sigma * expiry;
            let std_dev = *sigma * expiry.sqrt();
            let prob = if std_dev.val() == 0. {
                T::from_f64(intrinsic_weight())
            } else {
                ((s0 - k) / std_dev * sign).norm_cdf()
            };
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
            let exp_m1 = variance.exp_m1();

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
            let std_dev = *sigma * expiry.sqrt();
            if std_dev.val() == 0. {
                let adjustment = slope_over_df * s_tilde * s_tilde * exp_m1;
                return Ok(vanilla + adjustment * (sign * intrinsic_weight()));
            }
            let ln_ratio = if (diff.val() / k_tilde).abs() <= 0.5 {
                (diff / k_tilde_t).ln_1p()
            } else {
                (s_tilde / k_tilde_t).ln()
            };
            if std_dev.val() < 0.02 {
                // The correction is S times the option-price change when the
                // forward moves from S to S exp(v). Integrate delta directly
                // when subtracting the two truncated moments loses the change.
                let rule = ql_math::quadrature::gauss_legendre(16);
                let d = ln_ratio / std_dev;
                let mut integral = T::zero();
                for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                    let u = (1. + node) * 0.5;
                    let d1 = d + std_dev * (0.5 + u);
                    integral += (d1 * sign).norm_cdf() * (variance * u).exp() * (0.5 * weight);
                }
                let correction = s_tilde * s_tilde * variance * integral * sign;
                return Ok(vanilla + slope_over_df * correction);
            }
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

macro_rules! cms_settlement_getters {
    ($($name:ident),+ $(,)?) => {
        $(
            #[allow(clippy::too_many_arguments)]
            pub fn $name<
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
                    .settlement_valuation(
                        as_of,
                        settlement,
                        forward,
                        swap_discount,
                        bond_discount,
                        curve_clock,
                        fixings,
                        pricer,
                    )?
                    .$name)
            }
        )+
    };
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
        if !principal
            .iter()
            .map(|p| p.face_repaid)
            .sum::<f64>()
            .is_finite()
        {
            return Err(DatedCmsBondError::NonFiniteValue);
        }
        for c in &coupons {
            c.validate()?;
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
        self.face_for_settlement(settlement, false)
    }

    fn face_for_settlement(
        &self,
        settlement: Date,
        include_today: bool,
    ) -> Result<f64, DatedCmsBondError> {
        let idx = self.principal.partition_point(|p| {
            p.payment_date < settlement || (!include_today && p.payment_date == settlement)
        });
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
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, bond_discount.reference_date()) {
                return Err(DatedCmsBondError::InvalidTerms(
                    "invalid SwapValuationDates relative to as_of or discount reference_date",
                ));
            }
            let face =
                self.face_for_settlement(dates.settlement, dates.include_settlement_payments)?;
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
                    c.checked_accrued_period(dates.settlement)?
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
                    accrued_amount += c.cash_amount(c_val.coupon_rate, acc_period);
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
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn settlement_valuation<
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
    ) -> Result<DatedCmsBondValuation<T>, DatedCmsBondError> {
        self.value(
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
        )
    }

    cms_settlement_getters!(accrued_amount, accrued_per_100, dirty_price, clean_price);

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
