//! Domestic multi-curve floating-vs-floating basis swaps and single-curve calibration helpers
//! (`ql/experimental/termstructures/basisswapratehelpers.cpp`,
//! `ql/experimental/termstructures/overnightindexedfundingratehelper.cpp`).

mod overnight_and_funding;
pub use overnight_and_funding::*;

use crate::dated_ois::resolve_overnight_leg;
use crate::dated_swap_helper::net_coupon_cash;
use crate::overnight_coupon::scaled_cash;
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

type KnownCurve = (Arc<dyn YieldTermStructure<f64>>, DayCounter);

#[derive(Clone)]
struct BasisMarket {
    as_of: Date,
    policy: FixingPolicy,
    base_history: IndexFixings,
    other_history: IndexFixings,
    // A missing projection or discount source denotes the same live trial curve.
    base: Option<KnownCurve>,
    other: Option<KnownCurve>,
    discount: Option<KnownCurve>,
}

impl BasisMarket {
    fn solves_discount(&self) -> bool {
        self.base.is_some() && self.other.is_some()
    }

    fn set_discount(
        &mut self,
        curve: KnownCurve,
        last_payment: Date,
    ) -> Result<(), DatedBasisSwapError> {
        if self.solves_discount() || last_payment <= curve.0.reference_date() {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        self.discount = Some(curve);
        Ok(())
    }

    fn quote<T: Real>(
        &self,
        trial: &dyn YieldTermStructure<T>,
        trial_clock: &DayCounter,
        payment_dates: impl Iterator<Item = Date>,
        price: impl FnOnce(
            &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
            &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
            &dyn YieldTermStructure<T>,
            &DayCounter,
            SwapValuationDates,
        ) -> Result<Option<T>, DatedBasisSwapError>,
    ) -> Result<T, DatedBasisSwapError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let curves = [&self.base, &self.other, &self.discount].map(|known| {
                known
                    .as_ref()
                    .map(|(curve, clock)| (FrozenDiscount(curve.as_ref()), clock))
            });
            let [
                (base, base_clock),
                (other, other_clock),
                (discount, discount_clock),
            ] = curves.each_ref().map(|known| match known {
                Some((curve, clock)) => (curve as &dyn YieldTermStructure<T>, *clock),
                None => (trial, trial_clock),
            });
            let settlement = self.as_of.max(discount.reference_date());
            let npv_date = payment_dates
                .filter(|&d| d > settlement)
                .min()
                .ok_or(DatedBasisSwapError::InvalidTerms)?;
            let base_market = IndexMarket {
                as_of: self.as_of,
                history: &self.base_history,
                policy: self.policy,
                forward: base,
                curve_clock: base_clock,
            };
            let other_market = IndexMarket {
                as_of: self.as_of,
                history: &self.other_history,
                policy: self.policy,
                forward: other,
                curve_clock: other_clock,
            };
            price(
                &base_market,
                &other_market,
                discount,
                discount_clock,
                SwapValuationDates {
                    npv_date,
                    ..SwapValuationDates::at(settlement)
                },
            )?
            .ok_or(DatedBasisSwapError::InvalidTerms)
        })
    }
}

macro_rules! basis_helper_methods {
    ($swap:ty, $base:ident, $other:ident, $fair_base:ident, $fair_other:ident) => {
        fn from_market(
            swap: $swap,
            market: BasisMarket,
            trial_clock: DayCounter,
            quote: f64,
        ) -> Result<Self, DatedBasisSwapError> {
            if !quote.is_finite() {
                return Err(DatedBasisSwapError::InvalidValue);
            }
            if swap.$base()[0].index() != market.base_history.index()
                || swap.$other()[0].index() != market.other_history.index()
            {
                return Err(RateIndexError::WrongHistory.into());
            }
            let last = swap.last_payment_date();
            if last <= market.as_of
                || market
                    .discount
                    .as_ref()
                    .is_some_and(|(curve, _)| last <= curve.reference_date())
            {
                return Err(DatedBasisSwapError::InvalidTerms);
            }
            let pillar_date = if market.solves_discount() {
                last.max(swap.maturity_date())
            } else {
                swap.latest_relevant_date()
            };
            Ok(Self {
                swap,
                market,
                trial_clock,
                basis_leg: BasisQuoteLeg::Base,
                pillar_date,
                quote,
            })
        }

        pub fn with_basis_leg(mut self, basis_leg: BasisQuoteLeg) -> Self {
            self.basis_leg = basis_leg;
            self
        }

        pub fn with_pillar_date(mut self, pillar_date: Date) -> Result<Self, DatedBasisSwapError> {
            if pillar_date <= self.market.as_of {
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

        pub fn swap(&self) -> &$swap {
            &self.swap
        }
        pub fn as_of(&self) -> Date {
            self.market.as_of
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
            let dates = self
                .swap
                .$base()
                .iter()
                .map(|c| c.payment_date())
                .chain(self.swap.$other().iter().map(|c| c.payment_date()));
            self.market.quote(
                trial,
                &self.trial_clock,
                dates,
                |base, other, disc, dc, dates| {
                    let value =
                        self.swap
                            .price(base, other, disc, dc, dates, T::zero(), T::zero())?;
                    Ok(match self.basis_leg {
                        BasisQuoteLeg::Base => value.$fair_base,
                        BasisQuoteLeg::Other => value.$fair_other,
                    })
                },
            )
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
    };
}
use basis_helper_methods;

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

struct BasisLegValue<T: Real> {
    annuity: T,
    cash: T,
    without_spread: T,
    spread: T,
    // None means an external spread. An empty daily leg has no identifiable spread.
    daily_periods: Option<Vec<(T, crate::DailySpreadAccrual<T>)>>,
}

impl<T: Real> BasisLegValue<T> {
    fn components(&self) -> (T, T, T) {
        if self.daily_periods.is_some() {
            (self.cash, T::zero(), T::zero())
        } else {
            (self.without_spread, self.spread, self.annuity)
        }
    }

    fn fair_spread(
        &self,
        target: (T, T, T),
        gearing: T,
        notional: f64,
    ) -> Result<Option<T>, DatedBasisSwapError> {
        match &self.daily_periods {
            None => Ok((self.annuity.val() > 0.).then(|| {
                net_coupon_cash(target, (self.without_spread, T::zero(), T::zero())) / self.annuity
            })),
            Some(periods) if !periods.is_empty() && gearing.val() != 0. => {
                let (base, rate, annuity) = target;
                let scale = ql_ad::ScaledJetCoeff::from_f64(1.) / notional;
                let unit = T::sum_products(&[(scale, [base, T::one()]), (scale, [rate, annuity])]);
                Ok(crate::implied_daily_spread(periods, unit / gearing)?)
            }
            Some(_) => Ok(None),
        }
    }
}

struct BasisLegMark<T> {
    npv: T,
    annuity: T,
    fair_spread: Option<T>,
}

fn basis_value<T: Real>(
    side: SwapType,
    notional: f64,
    base: BasisLegValue<T>,
    base_gearing: T,
    other: BasisLegValue<T>,
    other_gearing: T,
) -> Result<(T, BasisLegMark<T>, BasisLegMark<T>), DatedBasisSwapError> {
    let sign = if side == SwapType::Payer { 1. } else { -1. };
    let base_npv = base.cash * (-sign);
    let other_npv = other.cash * sign;
    let npv = net_coupon_cash(other.components(), base.components()) * sign;
    let fair_base = base.fair_spread(other.components(), base_gearing, notional)?;
    let fair_other = other.fair_spread(base.components(), other_gearing, notional)?;
    if ![npv, base_npv, other_npv, base.annuity, other.annuity]
        .iter()
        .all(|v| v.all_lanes_finite())
        || fair_base.is_some_and(|v| !v.all_lanes_finite())
        || fair_other.is_some_and(|v| !v.all_lanes_finite())
    {
        return Err(DatedBasisSwapError::InvalidValue);
    }
    Ok((
        npv,
        BasisLegMark {
            npv: base_npv,
            annuity: base.annuity,
            fair_spread: fair_base,
        },
        BasisLegMark {
            npv: other_npv,
            annuity: other.annuity,
            fair_spread: fair_other,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn eval_overnight_basis_leg<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    coupons: &[OvernightCoupon],
    notional: f64,
    mkt: &IndexMarket<'_, F>,
    disc: &CashflowDiscount<'_, T, D>,
    dates: SwapValuationDates,
    gearing: T,
    spread: T,
) -> Result<BasisLegValue<T>, DatedBasisSwapError> {
    let daily_spread = coupons
        .first()
        .ok_or(DatedBasisSwapError::InvalidTerms)?
        .convention()
        .daily_spread;
    let mut annuity = T::zero();
    let mut cash = T::zero();
    let mut without_spread = T::zero();
    let mut daily_periods = Vec::new();
    for c in coupons {
        if dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
            let df = disc.at(c.payment_date())?;
            let pv01 = scaled_cash(df, c.accrual_fraction(), notional);
            annuity += pv01;
            if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
                let val = c.value(mkt, notional, gearing, spread)?;
                cash += val.amount * df;
                if !daily_spread {
                    let geared_index = gearing * val.effective_index_rate;
                    without_spread += geared_index * pv01;
                } else if gearing.val() != 0.0 {
                    daily_periods.push((df, c.daily_spread_accrual(mkt)?));
                }
            } else if !daily_spread {
                cash += spread * pv01;
            }
        }
    }
    Ok(BasisLegValue {
        annuity,
        cash,
        without_spread,
        spread,
        daily_periods: daily_spread.then_some(daily_periods),
    })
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
) -> Result<BasisLegValue<T>, DatedBasisSwapError> {
    let (pure, annuity) = crate::dated_ibor_swap::ibor_leg_value(
        coupons,
        mkt,
        dates,
        gearing,
        |c| {
            Ok(scaled_cash(
                disc.at(c.payment_date())?,
                c.accrual_fraction(),
                notional,
            ))
        },
        |_| None,
    )?;
    let cash = pure + spread * annuity;
    Ok(BasisLegValue {
        annuity,
        cash,
        without_spread: pure,
        spread,
        daily_periods: None,
    })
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
            if base_market.as_of != other_market.as_of
                || !dates.valid(base_market.as_of, discount.reference_date())
                || ![base_gearing, base_spread, other_gearing, other_spread]
                    .iter()
                    .all(|v| v.all_lanes_finite())
            {
                return Err(DatedBasisSwapError::InvalidTerms);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let base = eval_ibor_basis_leg(
                &self.base_leg,
                self.notional,
                base_market,
                &disc,
                dates,
                base_gearing,
                base_spread,
            )?;
            let other = eval_ibor_basis_leg(
                &self.other_leg,
                self.notional,
                other_market,
                &disc,
                dates,
                other_gearing,
                other_spread,
            )?;
            let (npv, base, other) = basis_value(
                self.side,
                self.notional,
                base,
                base_gearing,
                other,
                other_gearing,
            )?;
            Ok(DatedIborBasisSwapValue {
                npv,
                base_leg_npv: base.npv,
                other_leg_npv: other.npv,
                base_annuity: base.annuity,
                other_annuity: other.annuity,
                fair_base_spread: base.fair_spread,
                fair_other_spread: other.fair_spread,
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
    market: BasisMarket,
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
        let (base, other, discount) = match target {
            IborBasisTarget::BaseLeg {
                other_forward,
                other_clock,
                discount,
                discount_clock,
            } => (
                None,
                Some((other_forward, other_clock)),
                Some((discount, discount_clock)),
            ),
            IborBasisTarget::OtherLeg {
                base_forward,
                base_clock,
                discount,
                discount_clock,
            } => (
                Some((base_forward, base_clock)),
                None,
                Some((discount, discount_clock)),
            ),
            IborBasisTarget::DiscountCurve {
                base_forward,
                base_clock,
                other_forward,
                other_clock,
            } => (
                Some((base_forward, base_clock)),
                Some((other_forward, other_clock)),
                None,
            ),
        };
        Self::from_market(
            swap,
            BasisMarket {
                as_of,
                policy,
                base_history,
                other_history,
                base,
                other,
                discount,
            },
            trial_clock,
            quote,
        )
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

    basis_helper_methods!(
        DatedIborBasisSwap,
        base_leg,
        other_leg,
        fair_base_spread,
        fair_other_spread
    );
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
        let overnight_leg = resolve_overnight_leg::<DatedBasisSwapError>(
            overnight_schedule,
            terms.overnight_tenor,
            &terms.overnight_clock,
            terms.overnight_payment,
            terms.overnight_index,
            terms.overnight_convention,
        )?;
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
            if overnight_market.as_of != ibor_market.as_of
                || !dates.valid(overnight_market.as_of, discount.reference_date())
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
            let overnight = eval_overnight_basis_leg(
                &self.overnight_leg,
                self.notional,
                overnight_market,
                &disc,
                dates,
                overnight_gearing,
                overnight_spread,
            )?;
            let ibor = eval_ibor_basis_leg(
                &self.ibor_leg,
                self.notional,
                ibor_market,
                &disc,
                dates,
                ibor_gearing,
                ibor_spread,
            )?;
            let (npv, overnight, ibor) = basis_value(
                self.side,
                self.notional,
                overnight,
                overnight_gearing,
                ibor,
                ibor_gearing,
            )?;
            Ok(DatedOvernightIborBasisSwapValue {
                npv,
                overnight_leg_npv: overnight.npv,
                ibor_leg_npv: ibor.npv,
                overnight_annuity: overnight.annuity,
                ibor_annuity: ibor.annuity,
                fair_overnight_spread: overnight.fair_spread,
                fair_ibor_spread: ibor.fair_spread,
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
    market: BasisMarket,
    trial_clock: DayCounter,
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
        let (base, other, discount) = match target {
            OvernightIborBasisTarget::OvernightLeg {
                ibor_forward,
                ibor_clock,
            } => (None, Some((ibor_forward, ibor_clock)), None),
            OvernightIborBasisTarget::IborLeg {
                overnight_forward,
                overnight_clock,
            } => (Some((overnight_forward, overnight_clock)), None, None),
            OvernightIborBasisTarget::DiscountCurve {
                overnight_forward,
                overnight_clock,
                ibor_forward,
                ibor_clock,
            } => (
                Some((overnight_forward, overnight_clock)),
                Some((ibor_forward, ibor_clock)),
                None,
            ),
        };
        Self::from_market(
            swap,
            BasisMarket {
                as_of,
                policy,
                base_history: overnight_history,
                other_history: ibor_history,
                base,
                other,
                discount,
            },
            trial_clock,
            quote,
        )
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
        self.market
            .set_discount((curve, clock), self.swap.last_payment_date())?;
        Ok(self)
    }

    basis_helper_methods!(
        DatedOvernightIborBasisSwap,
        overnight_leg,
        ibor_leg,
        fair_overnight_spread,
        fair_ibor_spread
    );
}

crate::dated_swap_helper::impl_single_curve_helper!(
    DatedOvernightIborBasisSwapRateHelper,
    clock: trial_clock,
    pillar: |s| s.pillar_date
);
