//! Domestic multi-curve floating-vs-floating basis swaps and single-curve calibration helpers
//! (`ql/experimental/termstructures/basisswapratehelpers.cpp`,
//! `ql/experimental/termstructures/overnightindexedfundingratehelper.cpp`).

mod overnight_and_funding;
pub use overnight_and_funding::*;

use crate::{
    IborCoupon, IborCouponConvention, IborCouponError, IndexMarket, OvernightAveraging,
    OvernightConvention, OvernightCoupon, OvernightCouponError, SwapPayment, SwapType,
    SwapValuationDates, resolve_ibor_leg,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixingPolicy, FrozenDiscount, IndexFixings, RateIndex,
    RateIndexError, YieldTermStructure,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Frequency,
    Period, Schedule, ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum DatedBasisSwapError {
    #[error("invalid basis swap schedule, coupon convention, or notional")]
    InvalidTerms,
    #[error("invalid market curve, discount factor, or non-finite basis swap value")]
    InvalidValue,
    #[error("no finite unique par basis spread in the positive-growth domain")]
    NoParSpread,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Ibor(#[from] IborCouponError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
}

impl From<DatedCashflowError> for DatedBasisSwapError {
    fn from(error: DatedCashflowError) -> Self {
        match error {
            DatedCashflowError::Terms => Self::InvalidTerms,
            DatedCashflowError::Value => Self::InvalidValue,
            DatedCashflowError::Calendar(e) => Self::Calendar(e),
        }
    }
}

impl From<crate::DatedIborError> for DatedBasisSwapError {
    fn from(error: crate::DatedIborError) -> Self {
        match error {
            crate::DatedIborError::InvalidTerms => Self::InvalidTerms,
            crate::DatedIborError::InvalidValue => Self::InvalidValue,
            crate::DatedIborError::Calendar(e) => Self::Calendar(e),
            crate::DatedIborError::Coupon(e) => Self::Ibor(e),
        }
    }
}

impl From<crate::DatedOisError> for DatedBasisSwapError {
    fn from(error: crate::DatedOisError) -> Self {
        match error {
            crate::DatedOisError::InvalidTerms => Self::InvalidTerms,
            crate::DatedOisError::InvalidValue => Self::InvalidValue,
            crate::DatedOisError::NoParSpread => Self::NoParSpread,
            crate::DatedOisError::Calendar(e) => Self::Calendar(e),
            crate::DatedOisError::Coupon(e) => Self::Overnight(e),
        }
    }
}

/// Which leg of a two-leg basis swap carries the quoted margin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BasisQuoteLeg {
    /// Margin quoted on the first (`base`) leg (`leg 0` in QuantLib).
    #[default]
    Base,
    /// Margin quoted on the second (`other`) leg (`leg 1` in QuantLib).
    Other,
}

pub(crate) fn spot_and_termination(
    as_of: Date,
    settlement_days: u32,
    tenor: Period,
    calendar: &BitsetCalendar,
) -> Result<(Date, Date), DatedBasisSwapError> {
    let lag = i32::try_from(settlement_days).map_err(|_| DatedBasisSwapError::InvalidTerms)?;
    let earliest = calendar.try_advance(as_of, Period::Days(lag), Bdc::Following, false)?;
    let termination = match tenor {
        Period::Days(n) | Period::Frequency(n, Frequency::Daily) => earliest
            .days()
            .checked_add(n)
            .map(Date::from_days)
            .ok_or(TimeError::OutOfRange)?,
        Period::Frequency(_, Frequency::Once | Frequency::NoFrequency) => {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        _ => calendar.try_advance(earliest, tenor, Bdc::Unadjusted, false)?,
    };
    if termination <= earliest {
        return Err(DatedBasisSwapError::InvalidTerms);
    }
    Ok((earliest, termination))
}

pub(crate) fn build_leg_schedule_with_tenor(
    earliest: Date,
    termination: Date,
    mut leg_tenor: Period,
    calendar: Arc<BitsetCalendar>,
    convention: Bdc,
    end_of_month: bool,
    rule: DateGenerationRule,
) -> Result<(Schedule, Period), DatedBasisSwapError> {
    let once = matches!(
        leg_tenor,
        Period::Frequency(n, Frequency::Once | Frequency::NoFrequency) if n >= 0
    );
    let zero = once || rule == DateGenerationRule::Zero;
    if !once
        && !leg_tenor
            .compare_length(Period::Days(0))
            .is_some_and(|o| o.is_gt())
    {
        return Err(DatedBasisSwapError::InvalidTerms);
    }
    let effective_rule = if zero { DateGenerationRule::Zero } else { rule };
    let schedule_tenor = if once {
        Period::Frequency(1, Frequency::Once)
    } else {
        leg_tenor
    };
    let schedule = ScheduleBuilder::new(earliest, termination, schedule_tenor, calendar)
        .convention(convention)
        .termination_convention(convention)
        .rule(effective_rule)
        .end_of_month(end_of_month && !zero)
        .try_build()?;
    if zero {
        let days = i64::from(schedule.dates()[1].days()) - i64::from(schedule.dates()[0].days());
        leg_tenor = Period::Days(i32::try_from(days).map_err(|_| TimeError::OutOfRange)?);
    }
    Ok((schedule, leg_tenor))
}

// ============================================================================
// 1. DatedIborBasisSwap & DatedIborBasisSwapRateHelper
// ============================================================================

pub struct DatedIborBasisSwapTerms<'a> {
    /// `Payer` pays the `base` leg and receives the `other` leg (`Swap(baseLeg, otherLeg)`).
    pub side: SwapType,
    pub notional: f64,
    pub base_index: Arc<RateIndex>,
    pub other_index: Arc<RateIndex>,
    pub base_tenor: Period,
    pub other_tenor: Period,
    pub base_clock: DayCounter,
    pub other_clock: DayCounter,
    pub base_payment: SwapPayment<'a>,
    pub other_payment: SwapPayment<'a>,
    pub base_convention: IborCouponConvention,
    pub other_convention: IborCouponConvention,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedIborBasisSwapValue<T: Real = f64> {
    pub npv: T,
    pub base_leg_npv: T,
    pub other_leg_npv: T,
    pub base_annuity: T,
    pub other_annuity: T,
    pub fair_base_spread: Option<T>,
    pub fair_other_spread: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedIborBasisSwap {
    side: SwapType,
    notional: f64,
    base_leg: Vec<IborCoupon>,
    other_leg: Vec<IborCoupon>,
    maturity: Date,
    last_payment: Date,
    latest: Date,
}

#[allow(clippy::too_many_arguments)]
fn eval_ibor_basis_leg<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    coupons: &[IborCoupon],
    notional: f64,
    mkt: &IndexMarket<'_, F>,
    disc: &CashflowDiscount<'_, T, D>,
    dates: SwapValuationDates,
    gearing: T,
    spread: T,
) -> Result<(T, T, T), DatedBasisSwapError> {
    let mut pure = T::zero();
    let mut annuity = T::zero();
    for c in coupons {
        if dates.entitled(c.payment_date())
            && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
        {
            let df = disc.at(c.payment_date())?;
            let pv01 = df * (c.accrual_fraction() * notional);
            if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
                let (_, adjusted) = c.fixings(mkt, || None)?;
                pure += (gearing * adjusted) * pv01;
            }
            annuity += pv01;
        }
    }
    let cash = pure + spread * annuity;
    Ok((pure, annuity, cash))
}

impl DatedIborBasisSwap {
    pub fn from_schedules(
        base_schedule: &Schedule,
        other_schedule: &Schedule,
        terms: DatedIborBasisSwapTerms<'_>,
    ) -> Result<Self, DatedBasisSwapError> {
        if !terms.notional.is_finite()
            || terms.notional <= 0.0
            || terms.base_index.is_overnight()
            || terms.other_index.is_overnight()
        {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        let base_leg = resolve_ibor_leg(
            base_schedule,
            terms.base_tenor,
            &terms.base_clock,
            terms.base_payment,
            terms.base_index,
            terms.base_convention,
        )?;
        let other_leg = resolve_ibor_leg(
            other_schedule,
            terms.other_tenor,
            &terms.other_clock,
            terms.other_payment,
            terms.other_index,
            terms.other_convention,
        )?;
        if base_leg.is_empty() || other_leg.is_empty() {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        let maturity = base_schedule
            .dates()
            .last()
            .zip(other_schedule.dates().last())
            .map(|(&a, &b)| a.max(b))
            .ok_or(DatedBasisSwapError::InvalidTerms)?;
        let mut last_payment = base_leg[0].payment_date();
        let mut latest = maturity;
        for c in base_leg.iter().chain(&other_leg) {
            last_payment = last_payment.max(c.payment_date());
            latest = latest.max(c.payment_date()).max(c.fixing_end_date());
        }
        Ok(Self {
            side: terms.side,
            notional: terms.notional,
            base_leg,
            other_leg,
            maturity,
            last_payment,
            latest,
        })
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn base_leg(&self) -> &[IborCoupon] {
        &self.base_leg
    }
    pub fn other_leg(&self) -> &[IborCoupon] {
        &self.other_leg
    }
    pub fn maturity_date(&self) -> Date {
        self.maturity
    }
    pub fn last_payment_date(&self) -> Date {
        self.last_payment
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        FB: YieldTermStructure<T> + ?Sized,
        FO: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        base_market: &IndexMarket<'_, FB>,
        other_market: &IndexMarket<'_, FO>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        base_spread: T,
        other_spread: T,
    ) -> Result<DatedIborBasisSwapValue<T>, DatedBasisSwapError> {
        self.price_full(
            base_market,
            other_market,
            discount,
            discount_clock,
            dates,
            T::one(),
            base_spread,
            T::one(),
            other_spread,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_full<
        T: Real,
        FB: YieldTermStructure<T> + ?Sized,
        FO: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        base_market: &IndexMarket<'_, FB>,
        other_market: &IndexMarket<'_, FO>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        base_gearing: T,
        base_spread: T,
        other_gearing: T,
        other_spread: T,
    ) -> Result<DatedIborBasisSwapValue<T>, DatedBasisSwapError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(base_market.as_of, discount.reference_date())
                || !dates.valid(other_market.as_of, discount.reference_date())
                || base_market.as_of != other_market.as_of
                || ![base_gearing, base_spread, other_gearing, other_spread]
                    .iter()
                    .all(|v| v.all_lanes_finite())
            {
                return Err(DatedBasisSwapError::InvalidTerms);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let (base_pure, base_annuity, base_cash) = eval_ibor_basis_leg(
                &self.base_leg,
                self.notional,
                base_market,
                &disc,
                dates,
                base_gearing,
                base_spread,
            )?;
            let (other_pure, other_annuity, other_cash) = eval_ibor_basis_leg(
                &self.other_leg,
                self.notional,
                other_market,
                &disc,
                dates,
                other_gearing,
                other_spread,
            )?;

            let sign = if self.side == SwapType::Payer {
                1.0
            } else {
                -1.0
            };
            let base_leg_npv = base_cash * (-sign);
            let other_leg_npv = other_cash * sign;
            let npv = (other_cash - base_cash) * sign;
            let fair_base_spread =
                (base_annuity.val() > 0.0).then(|| (other_cash - base_pure) / base_annuity);
            let fair_other_spread =
                (other_annuity.val() > 0.0).then(|| (base_cash - other_pure) / other_annuity);

            if ![
                npv,
                base_leg_npv,
                other_leg_npv,
                base_annuity,
                other_annuity,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
                || fair_base_spread.is_some_and(|v| !v.all_lanes_finite())
                || fair_other_spread.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(DatedBasisSwapError::InvalidValue);
            }
            Ok(DatedIborBasisSwapValue {
                npv,
                base_leg_npv,
                other_leg_npv,
                base_annuity,
                other_annuity,
                fair_base_spread,
                fair_other_spread,
            })
        })
    }
}

/// Selects which curve [`DatedIborBasisSwapRateHelper`] calibrates, holding the other two curves fixed.
#[derive(Clone)]
pub enum IborBasisTarget {
    /// Calibrate the `base` leg projection curve (`bootstrapBaseCurve = true` in QuantLib).
    BaseLeg {
        other_forward: Arc<dyn YieldTermStructure<f64>>,
        other_clock: DayCounter,
        discount: Arc<dyn YieldTermStructure<f64>>,
        discount_clock: DayCounter,
    },
    /// Calibrate the `other` leg projection curve (`bootstrapBaseCurve = false` in QuantLib).
    OtherLeg {
        base_forward: Arc<dyn YieldTermStructure<f64>>,
        base_clock: DayCounter,
        discount: Arc<dyn YieldTermStructure<f64>>,
        discount_clock: DayCounter,
    },
    /// Calibrate the collateral discount curve given both exogenous IBOR projection curves.
    DiscountCurve {
        base_forward: Arc<dyn YieldTermStructure<f64>>,
        base_clock: DayCounter,
        other_forward: Arc<dyn YieldTermStructure<f64>>,
        other_clock: DayCounter,
    },
}

/// Single-curve calibration helper for IBOR-vs-IBOR tenor basis swaps
/// (`QuantLib::IborIborBasisSwapRateHelper`).
#[derive(Clone)]
pub struct DatedIborBasisSwapRateHelper {
    swap: DatedIborBasisSwap,
    as_of: Date,
    base_history: IndexFixings,
    other_history: IndexFixings,
    policy: FixingPolicy,
    target: IborBasisTarget,
    trial_clock: DayCounter,
    basis_leg: BasisQuoteLeg,
    pillar_date: Date,
    quote: f64,
}

impl DatedIborBasisSwapRateHelper {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        swap: DatedIborBasisSwap,
        as_of: Date,
        base_history: IndexFixings,
        other_history: IndexFixings,
        policy: FixingPolicy,
        target: IborBasisTarget,
        trial_clock: DayCounter,
        quote: f64,
    ) -> Result<Self, DatedBasisSwapError> {
        if !quote.is_finite() {
            return Err(DatedBasisSwapError::InvalidValue);
        }
        if swap.base_leg[0].index() != base_history.index()
            || swap.other_leg[0].index() != other_history.index()
        {
            return Err(RateIndexError::WrongHistory.into());
        }
        let default_pillar = match &target {
            IborBasisTarget::BaseLeg { discount, .. }
            | IborBasisTarget::OtherLeg { discount, .. } => {
                if swap.last_payment_date() <= as_of.max(discount.reference_date()) {
                    return Err(DatedBasisSwapError::InvalidTerms);
                }
                swap.latest_relevant_date()
            }
            IborBasisTarget::DiscountCurve { .. } => {
                if swap.last_payment_date() <= as_of {
                    return Err(DatedBasisSwapError::InvalidTerms);
                }
                swap.last_payment_date().max(swap.maturity_date())
            }
        };
        Ok(Self {
            swap,
            as_of,
            base_history,
            other_history,
            policy,
            target,
            trial_clock,
            basis_leg: BasisQuoteLeg::Base,
            pillar_date: default_pillar,
            quote,
        })
    }

    /// Construct a spot-starting helper matching `QuantLib::IborIborBasisSwapRateHelper`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tenor(
        as_of: Date,
        quote: f64,
        tenor: Period,
        settlement_days: u32,
        calendar: Arc<BitsetCalendar>,
        convention: Bdc,
        end_of_month: bool,
        base_index: Arc<RateIndex>,
        other_index: Arc<RateIndex>,
        base_history: IndexFixings,
        other_history: IndexFixings,
        policy: FixingPolicy,
        target: IborBasisTarget,
        trial_clock: DayCounter,
        coupon_convention: IborCouponConvention,
        rule: DateGenerationRule,
        payment_lag: u32,
    ) -> Result<Self, DatedBasisSwapError> {
        let (earliest, termination) =
            spot_and_termination(as_of, settlement_days, tenor, &calendar)?;
        let (base_schedule, base_tenor) = build_leg_schedule_with_tenor(
            earliest,
            termination,
            base_index.tenor(),
            calendar.clone(),
            convention,
            end_of_month,
            rule,
        )?;
        let (other_schedule, other_tenor) = build_leg_schedule_with_tenor(
            earliest,
            termination,
            other_index.tenor(),
            calendar.clone(),
            convention,
            end_of_month,
            rule,
        )?;
        let pay = SwapPayment {
            calendar: &calendar,
            convention: Bdc::Following,
            lag_business_days: payment_lag,
        };
        let base_clock = base_index.day_counter().clone();
        let other_clock = other_index.day_counter().clone();
        let swap = DatedIborBasisSwap::from_schedules(
            &base_schedule,
            &other_schedule,
            DatedIborBasisSwapTerms {
                side: SwapType::Payer,
                notional: 100.0,
                base_index,
                other_index,
                base_tenor,
                other_tenor,
                base_clock,
                other_clock,
                base_payment: pay,
                other_payment: pay,
                base_convention: coupon_convention,
                other_convention: coupon_convention,
            },
        )?;
        Self::try_new(
            swap,
            as_of,
            base_history,
            other_history,
            policy,
            target,
            trial_clock,
            quote,
        )
    }

    pub fn with_basis_leg(mut self, basis_leg: BasisQuoteLeg) -> Self {
        self.basis_leg = basis_leg;
        self
    }

    pub fn with_pillar_date(mut self, pillar_date: Date) -> Result<Self, DatedBasisSwapError> {
        if pillar_date <= self.as_of {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        self.pillar_date = pillar_date;
        Ok(self)
    }

    pub fn with_quote(mut self, quote: f64) -> Result<Self, DatedBasisSwapError> {
        if !quote.is_finite() {
            return Err(DatedBasisSwapError::InvalidValue);
        }
        self.quote = quote;
        Ok(self)
    }

    pub fn swap(&self) -> &DatedIborBasisSwap {
        &self.swap
    }
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn quote(&self) -> f64 {
        self.quote
    }
    pub fn pillar_date(&self) -> Date {
        self.pillar_date
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.swap.latest_relevant_date()
    }

    pub fn implied_quote<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedBasisSwapError> {
        type CurvePair<'a, T> = (&'a dyn YieldTermStructure<T>, &'a DayCounter);
        ql_ad::TapeScope::rollback_on_err(|| {
            let f1;
            let f2;
            let ((base_fwd, base_dc), (other_fwd, other_dc), (disc, disc_dc)): (
                CurvePair<'_, T>,
                CurvePair<'_, T>,
                CurvePair<'_, T>,
            ) = match &self.target {
                IborBasisTarget::BaseLeg {
                    other_forward,
                    other_clock,
                    discount,
                    discount_clock,
                } => {
                    f1 = FrozenDiscount(other_forward.as_ref());
                    f2 = FrozenDiscount(discount.as_ref());
                    (
                        (trial, &self.trial_clock),
                        (&f1, other_clock),
                        (&f2, discount_clock),
                    )
                }
                IborBasisTarget::OtherLeg {
                    base_forward,
                    base_clock,
                    discount,
                    discount_clock,
                } => {
                    f1 = FrozenDiscount(base_forward.as_ref());
                    f2 = FrozenDiscount(discount.as_ref());
                    (
                        (&f1, base_clock),
                        (trial, &self.trial_clock),
                        (&f2, discount_clock),
                    )
                }
                IborBasisTarget::DiscountCurve {
                    base_forward,
                    base_clock,
                    other_forward,
                    other_clock,
                } => {
                    f1 = FrozenDiscount(base_forward.as_ref());
                    f2 = FrozenDiscount(other_forward.as_ref());
                    (
                        (&f1, base_clock),
                        (&f2, other_clock),
                        (trial, &self.trial_clock),
                    )
                }
            };
            let settlement = self.as_of.max(disc.reference_date());
            let npv_date = self
                .swap
                .base_leg
                .iter()
                .map(|c| c.payment_date())
                .chain(self.swap.other_leg.iter().map(|c| c.payment_date()))
                .filter(|&d| d > settlement)
                .min()
                .ok_or(DatedBasisSwapError::InvalidTerms)?;
            let base_mkt = IndexMarket {
                as_of: self.as_of,
                history: &self.base_history,
                policy: self.policy,
                forward: base_fwd,
                curve_clock: base_dc,
            };
            let other_mkt = IndexMarket {
                as_of: self.as_of,
                history: &self.other_history,
                policy: self.policy,
                forward: other_fwd,
                curve_clock: other_dc,
            };
            let val = self.swap.price(
                &base_mkt,
                &other_mkt,
                disc,
                disc_dc,
                SwapValuationDates {
                    npv_date,
                    ..SwapValuationDates::at(settlement)
                },
                T::zero(),
                T::zero(),
            )?;
            match self.basis_leg {
                BasisQuoteLeg::Base => val.fair_base_spread,
                BasisQuoteLeg::Other => val.fair_other_spread,
            }
            .ok_or(DatedBasisSwapError::InvalidTerms)
        })
    }

    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedBasisSwapError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let x = self.implied_quote(curve)? - self.quote;
            x.all_lanes_finite()
                .then_some(x)
                .ok_or(DatedBasisSwapError::InvalidValue)
        })
    }
}

crate::dated_swap_helper::impl_single_curve_helper!(
    DatedIborBasisSwapRateHelper,
    clock: trial_clock,
    pillar: |s| s.pillar_date
);

// ============================================================================
// 2. DatedOvernightIborBasisSwap & DatedOvernightIborBasisSwapRateHelper
// ============================================================================

pub struct DatedOvernightIborBasisSwapTerms<'a> {
    /// `Payer` pays the `overnight` (`base`) leg and receives the `ibor` (`other`) leg.
    pub side: SwapType,
    pub notional: f64,
    pub overnight_index: Arc<RateIndex>,
    pub ibor_index: Arc<RateIndex>,
    pub overnight_tenor: Period,
    pub ibor_tenor: Period,
    pub overnight_clock: DayCounter,
    pub ibor_clock: DayCounter,
    pub overnight_payment: SwapPayment<'a>,
    pub ibor_payment: SwapPayment<'a>,
    pub overnight_convention: OvernightConvention,
    pub ibor_convention: IborCouponConvention,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedOvernightIborBasisSwapValue<T: Real = f64> {
    pub npv: T,
    pub overnight_leg_npv: T,
    pub ibor_leg_npv: T,
    pub overnight_annuity: T,
    pub ibor_annuity: T,
    pub fair_overnight_spread: Option<T>,
    pub fair_ibor_spread: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedOvernightIborBasisSwap {
    side: SwapType,
    notional: f64,
    overnight_leg: Vec<OvernightCoupon>,
    ibor_leg: Vec<IborCoupon>,
    daily_spread: bool,
    maturity: Date,
    last_payment: Date,
    latest: Date,
}

impl DatedOvernightIborBasisSwap {
    pub fn from_schedules(
        overnight_schedule: &Schedule,
        ibor_schedule: &Schedule,
        terms: DatedOvernightIborBasisSwapTerms<'_>,
    ) -> Result<Self, DatedBasisSwapError> {
        if !terms.notional.is_finite()
            || terms.notional <= 0.0
            || !terms.overnight_index.is_overnight()
            || terms.ibor_index.is_overnight()
        {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        let on_refs = overnight_schedule.floating_coupon_reference_periods(
            terms.overnight_tenor,
            terms.overnight_payment.convention,
        )?;
        let mut overnight_leg = Vec::with_capacity(on_refs.len());
        for (w, reference) in overnight_schedule.dates().windows(2).zip(on_refs) {
            let pay = terms.overnight_payment.pay(w[1])?;
            overnight_leg.push(OvernightCoupon::resolve_with_periods(
                terms.overnight_index.clone(),
                w[0],
                w[1],
                pay,
                terms.overnight_clock.clone(),
                terms.overnight_convention,
                Some(reference),
                None,
            )?);
        }
        let ibor_leg = resolve_ibor_leg(
            ibor_schedule,
            terms.ibor_tenor,
            &terms.ibor_clock,
            terms.ibor_payment,
            terms.ibor_index,
            terms.ibor_convention,
        )?;
        if overnight_leg.is_empty() || ibor_leg.is_empty() {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        let maturity = overnight_schedule
            .dates()
            .last()
            .zip(ibor_schedule.dates().last())
            .map(|(&a, &b)| a.max(b))
            .ok_or(DatedBasisSwapError::InvalidTerms)?;
        let mut last_payment = overnight_leg[0].payment_date();
        let mut latest = maturity;
        for c in &overnight_leg {
            last_payment = last_payment.max(c.payment_date());
            latest = latest
                .max(c.payment_date())
                .max(c.latest_observation_maturity());
        }
        for c in &ibor_leg {
            last_payment = last_payment.max(c.payment_date());
            latest = latest.max(c.payment_date()).max(c.fixing_end_date());
        }
        Ok(Self {
            side: terms.side,
            notional: terms.notional,
            overnight_leg,
            ibor_leg,
            daily_spread: terms.overnight_convention.daily_spread,
            maturity,
            last_payment,
            latest,
        })
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn overnight_leg(&self) -> &[OvernightCoupon] {
        &self.overnight_leg
    }
    pub fn ibor_leg(&self) -> &[IborCoupon] {
        &self.ibor_leg
    }
    pub fn maturity_date(&self) -> Date {
        self.maturity
    }
    pub fn last_payment_date(&self) -> Date {
        self.last_payment
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        FO: YieldTermStructure<T> + ?Sized,
        FI: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        overnight_market: &IndexMarket<'_, FO>,
        ibor_market: &IndexMarket<'_, FI>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        overnight_spread: T,
        ibor_spread: T,
    ) -> Result<DatedOvernightIborBasisSwapValue<T>, DatedBasisSwapError> {
        self.price_full(
            overnight_market,
            ibor_market,
            discount,
            discount_clock,
            dates,
            T::one(),
            overnight_spread,
            T::one(),
            ibor_spread,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_full<
        T: Real,
        FO: YieldTermStructure<T> + ?Sized,
        FI: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        overnight_market: &IndexMarket<'_, FO>,
        ibor_market: &IndexMarket<'_, FI>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        overnight_gearing: T,
        overnight_spread: T,
        ibor_gearing: T,
        ibor_spread: T,
    ) -> Result<DatedOvernightIborBasisSwapValue<T>, DatedBasisSwapError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(overnight_market.as_of, discount.reference_date())
                || !dates.valid(ibor_market.as_of, discount.reference_date())
                || overnight_market.as_of != ibor_market.as_of
                || ![
                    overnight_gearing,
                    overnight_spread,
                    ibor_gearing,
                    ibor_spread,
                ]
                .iter()
                .all(|v| v.all_lanes_finite())
            {
                return Err(DatedBasisSwapError::InvalidTerms);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;

            let mut overnight_annuity = T::zero();
            let mut overnight_cash = T::zero();
            let mut overnight_without_spread = T::zero();
            let mut daily_periods = Vec::new();
            for c in &self.overnight_leg {
                if dates.entitled(c.payment_date())
                    && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
                {
                    let df = disc.at(c.payment_date())?;
                    let pv01 = df * (c.accrual_fraction() * self.notional);
                    overnight_annuity += pv01;
                    if overnight_gearing.val() != 0.0
                        || overnight_gearing.has_nonzero_derivative_lanes()
                    {
                        let val = c.value(
                            overnight_market,
                            self.notional,
                            overnight_gearing,
                            overnight_spread,
                        )?;
                        overnight_cash += val.amount * df;
                        if !self.daily_spread {
                            overnight_without_spread +=
                                (overnight_gearing * val.effective_index_rate) * pv01;
                        } else if overnight_gearing.val() != 0.0 {
                            daily_periods.push((df, c.daily_spread_accrual(overnight_market)?));
                        }
                    } else if !self.daily_spread {
                        overnight_cash += overnight_spread * pv01;
                    }
                }
            }

            let mut ibor_annuity = T::zero();
            let mut ibor_pure = T::zero();
            for c in &self.ibor_leg {
                if dates.entitled(c.payment_date())
                    && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
                {
                    let df = disc.at(c.payment_date())?;
                    let pv01 = df * (c.accrual_fraction() * self.notional);
                    if ibor_gearing.val() != 0.0 || ibor_gearing.has_nonzero_derivative_lanes() {
                        let (_, adjusted) = c.fixings(ibor_market, || None)?;
                        ibor_pure += (ibor_gearing * adjusted) * pv01;
                    }
                    ibor_annuity += pv01;
                }
            }
            let ibor_cash = ibor_pure + ibor_spread * ibor_annuity;

            let sign = if self.side == SwapType::Payer {
                1.0
            } else {
                -1.0
            };
            let overnight_leg_npv = overnight_cash * (-sign);
            let ibor_leg_npv = ibor_cash * sign;
            let npv = (ibor_cash - overnight_cash) * sign;

            let fair_overnight_spread = if !self.daily_spread {
                (overnight_annuity.val() > 0.0)
                    .then(|| (ibor_cash - overnight_without_spread) / overnight_annuity)
            } else if !daily_periods.is_empty() && overnight_gearing.val() != 0.0 {
                let target = ibor_cash / (overnight_gearing * self.notional);
                crate::implied_daily_spread(&daily_periods, target)?
            } else {
                None
            };
            let fair_ibor_spread =
                (ibor_annuity.val() > 0.0).then(|| (overnight_cash - ibor_pure) / ibor_annuity);

            if ![
                npv,
                overnight_leg_npv,
                ibor_leg_npv,
                overnight_annuity,
                ibor_annuity,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
                || fair_overnight_spread.is_some_and(|v| !v.all_lanes_finite())
                || fair_ibor_spread.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(DatedBasisSwapError::InvalidValue);
            }
            Ok(DatedOvernightIborBasisSwapValue {
                npv,
                overnight_leg_npv,
                ibor_leg_npv,
                overnight_annuity,
                ibor_annuity,
                fair_overnight_spread,
                fair_ibor_spread,
            })
        })
    }
}

/// Target curve selection for [`DatedOvernightIborBasisSwapRateHelper`].
#[derive(Clone)]
pub enum OvernightIborBasisTarget {
    /// Calibrate the IBOR projection curve given an exogenous OIS forward curve
    /// (`bootstrapBaseCurve = false` default in QuantLib).
    IborLeg {
        overnight_forward: Arc<dyn YieldTermStructure<f64>>,
        overnight_clock: DayCounter,
    },
    /// Calibrate the overnight projection curve given an exogenous IBOR forward curve
    /// (`bootstrapBaseCurve = true` in QuantLib).
    OvernightLeg {
        ibor_forward: Arc<dyn YieldTermStructure<f64>>,
        ibor_clock: DayCounter,
    },
    /// Calibrate the swap's discount curve given exogenous overnight and IBOR projection curves.
    DiscountCurve {
        overnight_forward: Arc<dyn YieldTermStructure<f64>>,
        overnight_clock: DayCounter,
        ibor_forward: Arc<dyn YieldTermStructure<f64>>,
        ibor_clock: DayCounter,
    },
}

/// Single-curve calibration helper for overnight-vs-IBOR basis swaps
/// (`QuantLib::OvernightIborBasisSwapRateHelper`).
///
/// Unless overridden via [`Self::with_discount_curve`], discounting uses the `trial` curve
/// being calibrated, matching QuantLib's default when `discountHandle` is empty.
#[derive(Clone)]
pub struct DatedOvernightIborBasisSwapRateHelper {
    swap: DatedOvernightIborBasisSwap,
    as_of: Date,
    overnight_history: IndexFixings,
    ibor_history: IndexFixings,
    policy: FixingPolicy,
    target: OvernightIborBasisTarget,
    trial_clock: DayCounter,
    discount: Option<(Arc<dyn YieldTermStructure<f64>>, DayCounter)>,
    basis_leg: BasisQuoteLeg,
    pillar_date: Date,
    quote: f64,
}

impl DatedOvernightIborBasisSwapRateHelper {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        swap: DatedOvernightIborBasisSwap,
        as_of: Date,
        overnight_history: IndexFixings,
        ibor_history: IndexFixings,
        policy: FixingPolicy,
        target: OvernightIborBasisTarget,
        trial_clock: DayCounter,
        quote: f64,
    ) -> Result<Self, DatedBasisSwapError> {
        if !quote.is_finite() {
            return Err(DatedBasisSwapError::InvalidValue);
        }
        if swap.overnight_leg[0].index() != overnight_history.index()
            || swap.ibor_leg[0].index() != ibor_history.index()
        {
            return Err(RateIndexError::WrongHistory.into());
        }
        if swap.last_payment_date() <= as_of {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        let pillar_date = match &target {
            OvernightIborBasisTarget::DiscountCurve { .. } => {
                swap.last_payment_date().max(swap.maturity_date())
            }
            _ => swap.latest_relevant_date(),
        };
        Ok(Self {
            swap,
            as_of,
            overnight_history,
            ibor_history,
            policy,
            target,
            trial_clock,
            discount: None,
            basis_leg: BasisQuoteLeg::Base,
            pillar_date,
            quote,
        })
    }

    /// Construct a spot-starting helper matching `QuantLib::OvernightIborBasisSwapRateHelper`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tenor(
        as_of: Date,
        quote: f64,
        tenor: Period,
        settlement_days: u32,
        calendar: Arc<BitsetCalendar>,
        convention: Bdc,
        end_of_month: bool,
        overnight_index: Arc<RateIndex>,
        ibor_index: Arc<RateIndex>,
        overnight_history: IndexFixings,
        ibor_history: IndexFixings,
        policy: FixingPolicy,
        target: OvernightIborBasisTarget,
        trial_clock: DayCounter,
        payment_lag: u32,
        overnight_payment_frequency: Option<Frequency>,
        averaging: OvernightAveraging,
        ibor_convention: IborCouponConvention,
        rule: DateGenerationRule,
        basis_on_ibor_leg: bool,
    ) -> Result<Self, DatedBasisSwapError> {
        let (earliest, termination) =
            spot_and_termination(as_of, settlement_days, tenor, &calendar)?;
        let raw_on_tenor = match overnight_payment_frequency {
            Some(f) => Period::Frequency(1, f),
            None => ibor_index.tenor(),
        };
        let (overnight_schedule, overnight_tenor) = build_leg_schedule_with_tenor(
            earliest,
            termination,
            raw_on_tenor,
            calendar.clone(),
            convention,
            end_of_month,
            rule,
        )?;
        let (ibor_schedule, ibor_tenor) = build_leg_schedule_with_tenor(
            earliest,
            termination,
            ibor_index.tenor(),
            calendar.clone(),
            convention,
            end_of_month,
            rule,
        )?;
        let pay = SwapPayment {
            calendar: &calendar,
            convention: Bdc::Following,
            lag_business_days: payment_lag,
        };
        let overnight_clock = overnight_index.day_counter().clone();
        let ibor_clock = ibor_index.day_counter().clone();
        let swap = DatedOvernightIborBasisSwap::from_schedules(
            &overnight_schedule,
            &ibor_schedule,
            DatedOvernightIborBasisSwapTerms {
                side: SwapType::Payer,
                notional: 100.0,
                overnight_index,
                ibor_index,
                overnight_tenor,
                ibor_tenor,
                overnight_clock,
                ibor_clock,
                overnight_payment: pay,
                ibor_payment: pay,
                overnight_convention: OvernightConvention {
                    averaging,
                    ..Default::default()
                },
                ibor_convention,
            },
        )?;
        let helper = Self::try_new(
            swap,
            as_of,
            overnight_history,
            ibor_history,
            policy,
            target,
            trial_clock,
            quote,
        )?;
        Ok(if basis_on_ibor_leg {
            helper.with_basis_leg(BasisQuoteLeg::Other)
        } else {
            helper
        })
    }

    pub fn with_discount_curve(
        mut self,
        curve: Arc<dyn YieldTermStructure<f64>>,
        clock: DayCounter,
    ) -> Result<Self, DatedBasisSwapError> {
        if matches!(self.target, OvernightIborBasisTarget::DiscountCurve { .. })
            || self.swap.last_payment_date() <= curve.reference_date()
        {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        self.discount = Some((curve, clock));
        Ok(self)
    }

    pub fn with_basis_leg(mut self, basis_leg: BasisQuoteLeg) -> Self {
        self.basis_leg = basis_leg;
        self
    }

    pub fn with_pillar_date(mut self, pillar_date: Date) -> Result<Self, DatedBasisSwapError> {
        if pillar_date <= self.as_of {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        self.pillar_date = pillar_date;
        Ok(self)
    }

    pub fn with_quote(mut self, quote: f64) -> Result<Self, DatedBasisSwapError> {
        if !quote.is_finite() {
            return Err(DatedBasisSwapError::InvalidValue);
        }
        self.quote = quote;
        Ok(self)
    }

    pub fn swap(&self) -> &DatedOvernightIborBasisSwap {
        &self.swap
    }
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn quote(&self) -> f64 {
        self.quote
    }
    pub fn pillar_date(&self) -> Date {
        self.pillar_date
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.swap.latest_relevant_date()
    }

    pub fn implied_quote<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedBasisSwapError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let f_on;
            let f_ibor;
            let f_disc;
            let (on_fwd, on_dc, ibor_fwd, ibor_dc): (
                &dyn YieldTermStructure<T>,
                &DayCounter,
                &dyn YieldTermStructure<T>,
                &DayCounter,
            ) = match &self.target {
                OvernightIborBasisTarget::IborLeg {
                    overnight_forward,
                    overnight_clock,
                } => {
                    f_on = FrozenDiscount(overnight_forward.as_ref());
                    (&f_on, overnight_clock, trial, &self.trial_clock)
                }
                OvernightIborBasisTarget::OvernightLeg {
                    ibor_forward,
                    ibor_clock,
                } => {
                    f_ibor = FrozenDiscount(ibor_forward.as_ref());
                    (trial, &self.trial_clock, &f_ibor, ibor_clock)
                }
                OvernightIborBasisTarget::DiscountCurve {
                    overnight_forward,
                    overnight_clock,
                    ibor_forward,
                    ibor_clock,
                } => {
                    f_on = FrozenDiscount(overnight_forward.as_ref());
                    f_ibor = FrozenDiscount(ibor_forward.as_ref());
                    (&f_on, overnight_clock, &f_ibor, ibor_clock)
                }
            };
            let (disc, disc_dc): (&dyn YieldTermStructure<T>, &DayCounter) = match &self.discount {
                Some((curve, clock)) => {
                    f_disc = FrozenDiscount(curve.as_ref());
                    (&f_disc, clock)
                }
                None => (trial, &self.trial_clock),
            };
            let settlement = self.as_of.max(disc.reference_date());
            let npv_date = self
                .swap
                .overnight_leg
                .iter()
                .map(|c| c.payment_date())
                .chain(self.swap.ibor_leg.iter().map(|c| c.payment_date()))
                .filter(|&d| d > settlement)
                .min()
                .ok_or(DatedBasisSwapError::InvalidTerms)?;
            let on_mkt = IndexMarket {
                as_of: self.as_of,
                history: &self.overnight_history,
                policy: self.policy,
                forward: on_fwd,
                curve_clock: on_dc,
            };
            let ibor_mkt = IndexMarket {
                as_of: self.as_of,
                history: &self.ibor_history,
                policy: self.policy,
                forward: ibor_fwd,
                curve_clock: ibor_dc,
            };
            let val = self.swap.price(
                &on_mkt,
                &ibor_mkt,
                disc,
                disc_dc,
                SwapValuationDates {
                    npv_date,
                    ..SwapValuationDates::at(settlement)
                },
                T::zero(),
                T::zero(),
            )?;
            match self.basis_leg {
                BasisQuoteLeg::Base => val.fair_overnight_spread,
                BasisQuoteLeg::Other => val.fair_ibor_spread,
            }
            .ok_or(DatedBasisSwapError::InvalidTerms)
        })
    }

    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedBasisSwapError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let x = self.implied_quote(curve)? - self.quote;
            x.all_lanes_finite()
                .then_some(x)
                .ok_or(DatedBasisSwapError::InvalidValue)
        })
    }
}

crate::dated_swap_helper::impl_single_curve_helper!(
    DatedOvernightIborBasisSwapRateHelper,
    clock: trial_clock,
    pillar: |s| s.pillar_date
);
