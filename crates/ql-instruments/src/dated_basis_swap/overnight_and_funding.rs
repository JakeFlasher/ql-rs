//! Overnight-vs-overnight basis swaps and overnight-indexed funding margin helpers.

use super::{
    BasisMarket, BasisQuoteLeg, DatedBasisSwapError, basis_helper_methods, basis_value,
    build_leg_schedule_with_tenor, eval_overnight_basis_leg, resolve_overnight_leg,
    spot_and_termination,
};
use crate::{
    IndexMarket, OvernightAveraging, OvernightConvention, OvernightCoupon, SwapPayment, SwapType,
    SwapValuationDates,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, FixingPolicy, FrozenDiscount, IndexFixings, RateIndex, RateIndexError,
    YieldTermStructure,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Frequency,
    Period, Schedule,
};
use std::sync::Arc;

// ============================================================================
// 3. DatedOvernightBasisSwap & DatedOvernightBasisSwapRateHelper
// ============================================================================

pub struct DatedOvernightBasisSwapTerms<'a> {
    /// `Payer` pays the `base` overnight leg and receives the `other` overnight leg.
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
    pub base_convention: OvernightConvention,
    pub other_convention: OvernightConvention,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedOvernightBasisSwapValue<T: Real = f64> {
    pub npv: T,
    pub base_leg_npv: T,
    pub other_leg_npv: T,
    pub base_annuity: T,
    pub other_annuity: T,
    pub fair_base_spread: Option<T>,
    pub fair_other_spread: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedOvernightBasisSwap {
    side: SwapType,
    notional: f64,
    base_leg: Vec<OvernightCoupon>,
    other_leg: Vec<OvernightCoupon>,
    maturity: Date,
    last_payment: Date,
    latest: Date,
}

impl DatedOvernightBasisSwap {
    pub fn from_schedules(
        base_schedule: &Schedule,
        other_schedule: &Schedule,
        terms: DatedOvernightBasisSwapTerms<'_>,
    ) -> Result<Self, DatedBasisSwapError> {
        if !terms.notional.is_finite()
            || terms.notional <= 0.0
            || !terms.base_index.is_overnight()
            || !terms.other_index.is_overnight()
        {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        let base_leg = resolve_overnight_leg::<DatedBasisSwapError>(
            base_schedule,
            terms.base_tenor,
            &terms.base_clock,
            terms.base_payment,
            terms.base_index,
            terms.base_convention,
        )?;
        let other_leg = resolve_overnight_leg::<DatedBasisSwapError>(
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
            latest = latest
                .max(c.payment_date())
                .max(c.latest_observation_maturity());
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
    pub fn base_leg(&self) -> &[OvernightCoupon] {
        &self.base_leg
    }
    pub fn other_leg(&self) -> &[OvernightCoupon] {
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
    ) -> Result<DatedOvernightBasisSwapValue<T>, DatedBasisSwapError> {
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
    ) -> Result<DatedOvernightBasisSwapValue<T>, DatedBasisSwapError> {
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
            let base = eval_overnight_basis_leg(
                &self.base_leg,
                self.notional,
                base_market,
                &disc,
                dates,
                base_gearing,
                base_spread,
            )?;
            let other = eval_overnight_basis_leg(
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
            Ok(DatedOvernightBasisSwapValue {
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

/// Target curve selection for [`DatedOvernightBasisSwapRateHelper`].
#[derive(Clone)]
pub enum OvernightBasisTarget {
    /// Calibrate the `other` overnight projection curve (`bootstrapBaseCurve = false` default in QuantLib).
    OtherLeg {
        base_forward: Arc<dyn YieldTermStructure<f64>>,
        base_clock: DayCounter,
    },
    /// Calibrate the `base` overnight projection curve (`bootstrapBaseCurve = true` in QuantLib).
    BaseLeg {
        other_forward: Arc<dyn YieldTermStructure<f64>>,
        other_clock: DayCounter,
    },
    /// Calibrate the swap's discount curve given both exogenous overnight projection curves.
    DiscountCurve {
        base_forward: Arc<dyn YieldTermStructure<f64>>,
        base_clock: DayCounter,
        other_forward: Arc<dyn YieldTermStructure<f64>>,
        other_clock: DayCounter,
    },
}

/// Single-curve calibration helper for overnight-vs-overnight basis swaps
/// (`QuantLib::OvernightOvernightBasisSwapRateHelper`), e.g. arithmetic FedFunds vs compounded SOFR.
#[derive(Clone)]
pub struct DatedOvernightBasisSwapRateHelper {
    swap: DatedOvernightBasisSwap,
    market: BasisMarket,
    trial_clock: DayCounter,
    basis_leg: BasisQuoteLeg,
    pillar_date: Date,
    quote: f64,
}

impl DatedOvernightBasisSwapRateHelper {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        swap: DatedOvernightBasisSwap,
        as_of: Date,
        base_history: IndexFixings,
        other_history: IndexFixings,
        policy: FixingPolicy,
        target: OvernightBasisTarget,
        trial_clock: DayCounter,
        quote: f64,
    ) -> Result<Self, DatedBasisSwapError> {
        let (base, other, discount) = match target {
            OvernightBasisTarget::BaseLeg {
                other_forward,
                other_clock,
            } => (None, Some((other_forward, other_clock)), None),
            OvernightBasisTarget::OtherLeg {
                base_forward,
                base_clock,
            } => (Some((base_forward, base_clock)), None, None),
            OvernightBasisTarget::DiscountCurve {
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

    /// Construct a spot-starting helper matching `QuantLib::OvernightOvernightBasisSwapRateHelper`.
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
        target: OvernightBasisTarget,
        trial_clock: DayCounter,
        payment_lag: u32,
        payment_frequency: Frequency,
        base_averaging: OvernightAveraging,
        other_averaging: OvernightAveraging,
        rule: DateGenerationRule,
    ) -> Result<Self, DatedBasisSwapError> {
        let (earliest, termination) =
            spot_and_termination(as_of, settlement_days, tenor, &calendar)?;
        let (schedule, leg_tenor) = build_leg_schedule_with_tenor(
            earliest,
            termination,
            Period::Frequency(1, payment_frequency),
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
        let swap = DatedOvernightBasisSwap::from_schedules(
            &schedule,
            &schedule,
            DatedOvernightBasisSwapTerms {
                side: SwapType::Payer,
                notional: 100.0,
                base_index,
                other_index,
                base_tenor: leg_tenor,
                other_tenor: leg_tenor,
                base_clock,
                other_clock,
                base_payment: pay,
                other_payment: pay,
                base_convention: OvernightConvention {
                    averaging: base_averaging,
                    ..Default::default()
                },
                other_convention: OvernightConvention {
                    averaging: other_averaging,
                    ..Default::default()
                },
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
        DatedOvernightBasisSwap,
        base_leg,
        other_leg,
        fair_base_spread,
        fair_other_spread
    );
}

crate::dated_swap_helper::impl_single_curve_helper!(
    DatedOvernightBasisSwapRateHelper,
    clock: trial_clock,
    pillar: |s| s.pillar_date
);

// ============================================================================
// 4. DatedOvernightIndexedFundingSwap & DatedOvernightIndexedFundingRateHelper
// ============================================================================

/// Pillar selection for [`DatedOvernightIndexedFundingRateHelper`]
/// (`QuantLib::Pillar::Choice`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FundingPillarChoice {
    #[default]
    LastRelevantDate,
    MaturityDate,
    CustomDate(Date),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedOvernightIndexedFundingValue<T: Real = f64> {
    pub npv: T,
    pub overnight_leg_npv: T,
    pub exchange_leg_npv: T,
    pub overnight_annuity: T,
    pub fair_margin: Option<T>,
}

/// Principal-exchanging overnight funding swap underlying
/// [`DatedOvernightIndexedFundingRateHelper`]: receives `+notional` on
/// `initial_payment_date`, pays compounded/averaged overnight + `margin` on each coupon
/// payment date, and repays `-notional` on `final_payment_date`.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedOvernightIndexedFundingSwap {
    notional: f64,
    earliest_date: Date,
    maturity_date: Date,
    initial_payment_date: Date,
    final_payment_date: Date,
    overnight_leg: Vec<OvernightCoupon>,
    latest: Date,
}

impl DatedOvernightIndexedFundingSwap {
    pub fn from_schedule(
        schedule: &Schedule,
        notional: f64,
        overnight_index: Arc<RateIndex>,
        payment_tenor: Period,
        payment_clock: DayCounter,
        payment: SwapPayment<'_>,
        overnight_convention: OvernightConvention,
    ) -> Result<Self, DatedBasisSwapError> {
        if !notional.is_finite() || notional <= 0.0 || !overnight_index.is_overnight() {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        let overnight_leg = resolve_overnight_leg::<DatedBasisSwapError>(
            schedule,
            payment_tenor,
            &payment_clock,
            payment,
            overnight_index,
            overnight_convention,
        )?;
        let last_coupon = overnight_leg
            .last()
            .ok_or(DatedBasisSwapError::InvalidTerms)?;
        let earliest_date = schedule.dates()[0];
        let maturity_date = *schedule.dates().last().unwrap();
        let initial_payment_date = payment.pay(earliest_date)?;
        let final_payment_date = last_coupon.payment_date();
        let latest = final_payment_date
            .max(last_coupon.latest_observation_maturity())
            .max(maturity_date);
        Ok(Self {
            notional,
            earliest_date,
            maturity_date,
            initial_payment_date,
            final_payment_date,
            overnight_leg,
            latest,
        })
    }

    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn earliest_date(&self) -> Date {
        self.earliest_date
    }
    pub fn maturity_date(&self) -> Date {
        self.maturity_date
    }
    pub fn initial_payment_date(&self) -> Date {
        self.initial_payment_date
    }
    pub fn final_payment_date(&self) -> Date {
        self.final_payment_date
    }
    pub fn overnight_leg(&self) -> &[OvernightCoupon] {
        &self.overnight_leg
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        gearing: T,
        margin: T,
    ) -> Result<DatedOvernightIndexedFundingValue<T>, DatedBasisSwapError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(market.as_of, discount.reference_date())
                || !gearing.all_lanes_finite()
                || !margin.all_lanes_finite()
            {
                return Err(DatedBasisSwapError::InvalidTerms);
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;

            let exchange_leg_npv = if dates.entitled(self.initial_payment_date) {
                let initial = disc.at(self.initial_payment_date)?;
                let repayment = disc.at(self.final_payment_date)?;
                if (initial.val() - repayment.val()).abs() <= 1e-8 * repayment.val() {
                    // Preserve the exchange difference even when both principal
                    // discounts round to one.
                    let growth = ql_curves::forecast_log_growth(
                        self.initial_payment_date,
                        self.final_payment_date,
                        discount,
                        discount_clock,
                    )?;
                    growth.exp_m1() * repayment * self.notional
                } else if (initial.val().max(repayment.val()) * self.notional).is_finite() {
                    initial * self.notional - repayment * self.notional
                } else {
                    (initial - repayment) * self.notional
                }
            } else if dates.entitled(self.final_payment_date) {
                -disc.at(self.final_payment_date)? * self.notional
            } else {
                T::zero()
            };

            let leg = eval_overnight_basis_leg(
                &self.overnight_leg,
                self.notional,
                market,
                &disc,
                dates,
                gearing,
                margin,
            )?;
            let overnight_annuity = leg.annuity;
            let overnight_leg_npv = -leg.cash;
            let principal = (exchange_leg_npv, T::zero(), T::zero());
            let npv = crate::dated_swap_helper::net_coupon_cash(principal, leg.components());
            let fair_margin = leg.fair_spread(principal, gearing, self.notional)?;

            if ![npv, overnight_leg_npv, exchange_leg_npv, overnight_annuity]
                .iter()
                .all(|v| v.all_lanes_finite())
                || fair_margin.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(DatedBasisSwapError::InvalidValue);
            }
            Ok(DatedOvernightIndexedFundingValue {
                npv,
                overnight_leg_npv,
                exchange_leg_npv,
                overnight_annuity,
                fair_margin,
            })
        })
    }
}

/// Single-curve calibration helper for funding margins over a compounded overnight rate
/// (`QuantLib::OvernightIndexedFundingRateHelper`).
///
/// The overnight rate is projected from an exogenous curve (`overnight_forward`), while the
/// `trial` curve being calibrated discounts all coupon and principal-exchange cashflows.
#[derive(Clone)]
pub struct DatedOvernightIndexedFundingRateHelper {
    swap: DatedOvernightIndexedFundingSwap,
    as_of: Date,
    overnight_history: IndexFixings,
    policy: FixingPolicy,
    overnight_forward: Arc<dyn YieldTermStructure<f64>>,
    overnight_clock: DayCounter,
    discount_clock: DayCounter,
    pillar_choice: FundingPillarChoice,
    pillar_date: Date,
    quote: f64,
}

impl DatedOvernightIndexedFundingRateHelper {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        swap: DatedOvernightIndexedFundingSwap,
        as_of: Date,
        overnight_history: IndexFixings,
        policy: FixingPolicy,
        overnight_forward: Arc<dyn YieldTermStructure<f64>>,
        overnight_clock: DayCounter,
        discount_clock: DayCounter,
        pillar_choice: FundingPillarChoice,
        quote: f64,
    ) -> Result<Self, DatedBasisSwapError> {
        if !quote.is_finite() {
            return Err(DatedBasisSwapError::InvalidValue);
        }
        if swap.overnight_leg[0].index() != overnight_history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }
        let pillar_date = match pillar_choice {
            FundingPillarChoice::MaturityDate => swap.maturity_date(),
            FundingPillarChoice::LastRelevantDate => swap.latest_relevant_date(),
            FundingPillarChoice::CustomDate(d) => {
                if d < swap.earliest_date() || d > swap.latest_relevant_date() {
                    return Err(DatedBasisSwapError::InvalidTerms);
                }
                d
            }
        };
        if swap.final_payment_date() <= as_of || pillar_date <= as_of {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        Ok(Self {
            swap,
            as_of,
            overnight_history,
            policy,
            overnight_forward,
            overnight_clock,
            discount_clock,
            pillar_choice,
            pillar_date,
            quote,
        })
    }

    /// Spot-starting constructor matching `QuantLib::OvernightIndexedFundingRateHelper(margin, tenor, ...)`.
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
        overnight_history: IndexFixings,
        policy: FixingPolicy,
        overnight_forward: Arc<dyn YieldTermStructure<f64>>,
        overnight_clock: DayCounter,
        discount_clock: DayCounter,
        payment_tenor: Period,
        payment_clock: DayCounter,
        payment_lag: u32,
        rule: DateGenerationRule,
        pillar_choice: FundingPillarChoice,
    ) -> Result<Self, DatedBasisSwapError> {
        let (earliest, termination) =
            spot_and_termination(as_of, settlement_days, tenor, &calendar)?;
        Self::from_dates(
            as_of,
            quote,
            earliest,
            termination,
            calendar,
            convention,
            end_of_month,
            overnight_index,
            overnight_history,
            policy,
            overnight_forward,
            overnight_clock,
            discount_clock,
            payment_tenor,
            payment_clock,
            payment_lag,
            rule,
            pillar_choice,
        )
    }

    /// Dated constructor matching `QuantLib::OvernightIndexedFundingRateHelper(margin, startDate, endDate, ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dates(
        as_of: Date,
        quote: f64,
        start_date: Date,
        end_date: Date,
        calendar: Arc<BitsetCalendar>,
        convention: Bdc,
        end_of_month: bool,
        overnight_index: Arc<RateIndex>,
        overnight_history: IndexFixings,
        policy: FixingPolicy,
        overnight_forward: Arc<dyn YieldTermStructure<f64>>,
        overnight_clock: DayCounter,
        discount_clock: DayCounter,
        payment_tenor: Period,
        payment_clock: DayCounter,
        payment_lag: u32,
        rule: DateGenerationRule,
        pillar_choice: FundingPillarChoice,
    ) -> Result<Self, DatedBasisSwapError> {
        if start_date >= end_date
            || !payment_tenor
                .compare_length(Period::Days(0))
                .is_some_and(|o| o.is_gt())
        {
            return Err(DatedBasisSwapError::InvalidTerms);
        }
        let (schedule, resolved_tenor) = build_leg_schedule_with_tenor(
            start_date,
            end_date,
            payment_tenor,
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
        let swap = DatedOvernightIndexedFundingSwap::from_schedule(
            &schedule,
            100.0,
            overnight_index,
            resolved_tenor,
            payment_clock,
            pay,
            OvernightConvention::default(),
        )?;
        Self::try_new(
            swap,
            as_of,
            overnight_history,
            policy,
            overnight_forward,
            overnight_clock,
            discount_clock,
            pillar_choice,
            quote,
        )
    }

    pub fn with_quote(mut self, quote: f64) -> Result<Self, DatedBasisSwapError> {
        if !quote.is_finite() {
            return Err(DatedBasisSwapError::InvalidValue);
        }
        self.quote = quote;
        Ok(self)
    }

    pub fn swap(&self) -> &DatedOvernightIndexedFundingSwap {
        &self.swap
    }
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn quote(&self) -> f64 {
        self.quote
    }
    pub fn pillar_choice(&self) -> FundingPillarChoice {
        self.pillar_choice
    }
    pub fn maturity_date(&self) -> Date {
        self.swap.maturity_date()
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
            let settlement = self.as_of.max(trial.reference_date());
            if self.swap.final_payment_date() <= settlement {
                return Err(DatedBasisSwapError::InvalidTerms);
            }
            let frozen_on = FrozenDiscount(self.overnight_forward.as_ref());
            let market = IndexMarket {
                as_of: self.as_of,
                history: &self.overnight_history,
                policy: self.policy,
                forward: &frozen_on,
                curve_clock: &self.overnight_clock,
            };
            self.swap
                .price(
                    &market,
                    trial,
                    &self.discount_clock,
                    SwapValuationDates {
                        settlement,
                        npv_date: settlement,
                        include_settlement_payments: true,
                    },
                    T::one(),
                    T::zero(),
                )?
                .fair_margin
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
    DatedOvernightIndexedFundingRateHelper,
    clock: discount_clock,
    pillar: |s| s.pillar_date
);
