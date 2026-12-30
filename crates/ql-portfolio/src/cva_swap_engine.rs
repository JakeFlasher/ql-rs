//! Analytical unilateral and bilateral counterparty valuation adjustment (`CVA`, `DVA`, `BCVA`)
//! engine for dated fixed-vs-IBOR (`DatedIborSwap`) and fixed-vs-OIS (`DatedOisSwap`) swaps,
//! matching `QuantLib::CounterpartyAdjSwapEngine` (`ql/pricingengines/swap/cvaswapengine.{hpp,cpp}`)
//! at `156c70ecb` and generalizing to contractual multi-curve IBOR/OIS tails, wrong-way scalar
//! adjustments, and Black / Shifted-Black / Bachelier / 1F Hull–White / GSR swaptionlet models.

use ql_ad::{Real, TapeScope};
use ql_credit::{CreditError, DefaultProbabilityTermStructure};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixedCouponPeriod, RateIndex, SwapPayment,
    SwapValuationDates, YieldTermStructure, forecast_log_growth,
};
use ql_instruments::{
    BuiltOisSwap, DatedIborError, DatedIborSwap, DatedIborSwapTerms, DatedOisError, DatedOisSwap,
    IborCoupon, IborCouponConvention, IborCouponError, IndexMarket, OvernightCouponError,
    OvernightMarket, SwapType,
};
use ql_models::{HullWhite1F, HwBondOptionError};
use ql_rates::{
    DatedGsrError, DatedGsrModel, GsrSwaptionCashflows, OptionletError, OptionletModel,
};
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

/// Error returned by [`CounterpartyAdjSwapEngine`].
#[derive(Debug, Error)]
pub enum CvaSwapEngineError {
    #[error("invalid swap, recovery rate, wrong-way scale, volatility, or credit/discount dates")]
    InvalidInput,
    #[error("unrepresentable CVA/DVA swaptionlet value or root")]
    Numerical,
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Credit(#[from] CreditError),
    #[error(transparent)]
    IborSwap(#[from] DatedIborError),
    #[error(transparent)]
    IborCoupon(#[from] IborCouponError),
    #[error(transparent)]
    OisSwap(#[from] DatedOisError),
    #[error(transparent)]
    OvernightCoupon(#[from] OvernightCouponError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    BondOption(#[from] HwBondOptionError),
    #[error(transparent)]
    Gsr(#[from] DatedGsrError),
}

/// Residual swaptionlet construction convention across default-integration buckets.
#[derive(Clone, Debug)]
pub enum CvaSwapletConvention {
    /// Sorensen–Bollier (1994) / Brigo–Masetti (2005) exact contractual tail:
    /// truncates coupons starting before each exercise date while retaining the exact
    /// contractual schedules, day counters, gearing, floating spread, and strike.
    ContractualTail,
    /// Exact `QuantLib::CounterpartyAdjSwapEngine` (`cvaswapengine.cpp:154-202`) convention:
    /// iterates `nextFD` over fixed-leg payment dates `>= priceDate`, builds fresh
    /// `MakeVanillaSwap` swaptionlets on `[swapletStart, fixedPayDates.back()]` with
    /// `DateGenerationRule::Backward` and strike equal to `base_swap_fair_rate`.
    QuantLibMakeVanillaSwap {
        index: Arc<RateIndex>,
        fixed_tenor: Period,
        fixed_clock: DayCounter,
    },
}

impl CvaSwapletConvention {
    /// Construct `QuantLibMakeVanillaSwap` using QuantLib's `MakeVanillaSwap` currency defaults
    /// (`makevanillaswap.cpp:118-170`) for a swap of approximate length `swap_years`.
    pub fn quantlib_for_currency(
        index: Arc<RateIndex>,
        currency: [u8; 3],
        swap_years: i32,
    ) -> Result<Self, CvaSwapEngineError> {
        let (fixed_tenor, fixed_clock) = match &currency {
            b"EUR" | b"CHF" | b"SEK" => (
                Period::Years(1),
                DayCounter::Thirty360(ql_time::Thirty360Convention::BondBasis),
            ),
            b"USD" => (Period::Years(1), DayCounter::Act360),
            b"GBP" => {
                let tenor = if swap_years <= 1 {
                    Period::Years(1)
                } else {
                    Period::Months(6)
                };
                (tenor, DayCounter::Act365Fixed)
            }
            b"JPY" => (Period::Months(6), DayCounter::Act365Fixed),
            b"AUD" => {
                let tenor = if swap_years >= 4 {
                    Period::Months(6)
                } else {
                    Period::Months(3)
                };
                (tenor, DayCounter::Act365Fixed)
            }
            b"HKD" => (Period::Months(3), DayCounter::Act365Fixed),
            _ => return Err(CvaSwapEngineError::InvalidInput),
        };
        Ok(Self::QuantLibMakeVanillaSwap {
            index,
            fixed_tenor,
            fixed_clock,
        })
    }
}

/// European swaptionlet pricing model for residual exposure buckets.
#[derive(Clone, Debug)]
pub enum CvaSwaptionletModel<T: Real = f64> {
    /// Black-76 lognormal swaptionlet (`QuantLib::BlackSwaptionEngine`).
    /// When `vol_reference` is `None`, uses `market.as_of` (matching `ConstantSwaptionVolatility(0, NullCalendar(), ...)`).
    Black {
        volatility: T,
        vol_reference: Option<Date>,
        vol_clock: DayCounter,
    },
    /// Displaced (shifted-lognormal) Black-76 swaptionlet (`QuantLib::BlackSwaptionEngine` with displacement).
    ShiftedBlack {
        volatility: T,
        shift: T,
        vol_reference: Option<Date>,
        vol_clock: DayCounter,
    },
    /// Normal Bachelier swaptionlet (`QuantLib::BachelierSwaptionEngine`).
    Bachelier {
        volatility: T,
        vol_reference: Option<Date>,
        vol_clock: DayCounter,
    },
    /// Constant-parameter Gaussian swaptionlet. Integrates signed cash
    /// flows in the exercise-forward measure. Includes payment-delay
    /// covariance through the deposit fixings. Non-telescoping coupons
    /// (e.g. daily spreads and lockouts) apply their actual weights to
    /// conditional forwards, a projection of their future joint payoff.
    HullWhite1F {
        a: T,
        sigma: T,
        model_clock: Option<DayCounter>,
    },
    /// Piecewise-parameter 1-factor Gaussian short-rate (`DatedGsrModel`) swaptionlet.
    Gsr1F(DatedGsrModel<T>),
}

impl<T: Real> CvaSwaptionletModel<T> {
    pub fn black(volatility: T) -> Self {
        Self::Black {
            volatility,
            vol_reference: None,
            vol_clock: DayCounter::Act365Fixed,
        }
    }

    pub fn shifted_black(volatility: T, shift: T) -> Self {
        Self::ShiftedBlack {
            volatility,
            shift,
            vol_reference: None,
            vol_clock: DayCounter::Act365Fixed,
        }
    }

    pub fn bachelier(volatility: T) -> Self {
        Self::Bachelier {
            volatility,
            vol_reference: None,
            vol_clock: DayCounter::Act365Fixed,
        }
    }

    pub fn hull_white(a: T, sigma: T) -> Self {
        Self::HullWhite1F {
            a,
            sigma,
            model_clock: None,
        }
    }

    pub fn from_hull_white_model(hw: &HullWhite1F<T>, model_clock: Option<DayCounter>) -> Self {
        Self::HullWhite1F {
            a: hw.a,
            sigma: hw.sigma,
            model_clock,
        }
    }
}

/// Credit leg parameters for counterparty or investor default protection.
pub struct CvaCreditLeg<'a, T: Real, C: DefaultProbabilityTermStructure<T> + ?Sized> {
    pub curve: &'a C,
    pub clock: &'a DayCounter,
    pub recovery_rate: T,
    /// Multiplicative wrong-way-risk (WWR) exposure factor (`1.0` under rate/credit independence).
    pub wwr_scale: T,
}

impl<'a, T: Real, C: DefaultProbabilityTermStructure<T> + ?Sized> CvaCreditLeg<'a, T, C> {
    pub fn independent(curve: &'a C, clock: &'a DayCounter, recovery_rate: T) -> Self {
        Self {
            curve,
            clock,
            recovery_rate,
            wwr_scale: T::one(),
        }
    }

    pub fn with_wwr_scale(mut self, wwr_scale: T) -> Self {
        self.wwr_scale = wwr_scale;
        self
    }

    fn loss(&self, exposure: T) -> T {
        (T::one() - self.recovery_rate) * self.wwr_scale * exposure
    }

    fn validate(&self) -> Result<(), CvaSwapEngineError> {
        if !self.recovery_rate.all_lanes_finite()
            || !(0.0..=1.0).contains(&self.recovery_rate.val())
            || !self.wwr_scale.all_lanes_finite()
            || self.wwr_scale.val() < 0.0
        {
            return Err(CvaSwapEngineError::InvalidInput);
        }
        Ok(())
    }
}

/// Per-bucket exposure and default-probability contribution in [`CounterpartyAdjSwapResult`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CvaSwapBucket<T: Real = f64> {
    pub bucket_start: Date,
    pub bucket_end: Date,
    /// Discounted residual swaptionlet PV matching the swap holder's positive exposure (`EPE` proxy).
    pub ctpty_swaptionlet_npv: T,
    /// Discounted reversed-side residual swaptionlet PV matching the investor's negative exposure (`ENE` proxy).
    pub investor_swaptionlet_npv: T,
    pub ctpty_default_prob: T,
    pub investor_default_prob: T,
    /// Unsigned counterparty CVA contribution `(1 - R_c) * wwr_c * EPE * dPD_c` on this bucket.
    pub cva_increment: T,
    /// Unsigned investor DVA contribution `(1 - R_i) * wwr_i * ENE * dPD_i` on this bucket.
    pub dva_increment: T,
}

/// Complete risk-free and counterparty-adjusted swap valuation breakdown.
#[derive(Clone, Debug, PartialEq)]
pub struct CounterpartyAdjSwapResult<T: Real = f64> {
    /// Credit-adjusted swap NPV (`base_swap_npv - cva + dva`).
    pub npv: T,
    /// Risk-free swap NPV on `discount`.
    pub base_swap_npv: T,
    /// Risk-free signed fixed-leg NPV.
    pub base_fixed_leg_npv: T,
    /// Risk-free signed floating-leg NPV.
    pub base_floating_leg_npv: T,
    /// Risk-free unsigned fixed-leg PV01 annuity (`sum N * alpha_i * DF(T_i)`).
    pub base_fixed_annuity: T,
    /// Risk-free par fixed rate.
    pub base_fair_rate: T,
    /// Credit-adjusted fair fixed rate matching `QuantLib::CounterpartyAdjSwapEngine::calculate` (`results_.fairRate`).
    pub fair_rate: T,
    /// Unsigned unilateral Counterparty Valuation Adjustment (`>= 0`).
    pub cva: T,
    /// Unsigned unilateral Debit Valuation Adjustment (`>= 0`, identically `0` when unilateral).
    pub dva: T,
    /// Net Bilateral Counterparty Valuation Adjustment charge (`cva - dva`, subtracted from `base_swap_npv`).
    pub bcva: T,
    /// Unscaled cumulative counterparty option-weighted default integral (`cumOptVal` in QuantLib).
    pub cum_ctpty_exposure: T,
    /// Unscaled cumulative investor option-weighted default integral (`cumPutVal` in QuantLib).
    pub cum_investor_exposure: T,
    pub buckets: Vec<CvaSwapBucket<T>>,
}

/// Analytical unilateral & bilateral CVA/DVA swap pricing engine (`QuantLib::CounterpartyAdjSwapEngine`).
#[derive(Clone, Debug)]
pub struct CounterpartyAdjSwapEngine<T: Real = f64> {
    pub swaptionlet_model: CvaSwaptionletModel<T>,
    pub convention: CvaSwapletConvention,
    pub include_exercise_today: bool,
    /// Optional explicit default-integration / exercise grid. When `None`, uses the swap's fixed-leg schedule.
    pub exposure_dates: Option<Vec<Date>>,
}

impl<T: Real> CounterpartyAdjSwapEngine<T> {
    pub fn new(swaptionlet_model: CvaSwaptionletModel<T>) -> Self {
        Self {
            swaptionlet_model,
            convention: CvaSwapletConvention::ContractualTail,
            include_exercise_today: false,
            exposure_dates: None,
        }
    }

    pub fn with_convention(mut self, convention: CvaSwapletConvention) -> Self {
        self.convention = convention;
        self
    }

    pub fn with_include_exercise_today(mut self, include: bool) -> Self {
        self.include_exercise_today = include;
        self
    }

    pub fn with_exposure_dates(mut self, dates: Vec<Date>) -> Self {
        self.exposure_dates = Some(dates);
        self
    }

    /// Price a dated fixed-vs-IBOR swap with unilateral (`investor = None`) or bilateral
    /// (`investor = Some(...)`) counterparty credit adjustment.
    #[allow(clippy::too_many_arguments)]
    pub fn price_ibor_swap<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
        Cc: DefaultProbabilityTermStructure<T> + ?Sized,
        Ci: DefaultProbabilityTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
        counterparty: &CvaCreditLeg<'_, T, Cc>,
        investor: Option<&CvaCreditLeg<'_, T, Ci>>,
    ) -> Result<CounterpartyAdjSwapResult<T>, CvaSwapEngineError> {
        TapeScope::rollback_on_err(|| {
            counterparty.validate()?;
            if let Some(inv) = investor {
                inv.validate()?;
            }
            validate_swaptionlet_model(&self.swaptionlet_model)?;

            let base = swap.price(
                market,
                discount,
                discount_clock,
                dates,
                fixed_rate,
                gearing,
                spread,
            )?;
            let base_fair_rate = base
                .fair_fixed_rate
                .ok_or(CvaSwapEngineError::InvalidInput)?;

            let fixed_leg = swap.fixed_leg();
            let floating_leg = swap.floating_leg();
            let last_fixed = fixed_leg
                .last()
                .ok_or(CvaSwapEngineError::InvalidInput)?
                .payment_date;
            let term_date = match self.convention {
                CvaSwapletConvention::QuantLibMakeVanillaSwap { .. } => last_fixed,
                CvaSwapletConvention::ContractualTail => last_fixed.max(
                    floating_leg
                        .last()
                        .ok_or(CvaSwapEngineError::InvalidInput)?
                        .payment_date(),
                ),
            };
            let gsr_cache = build_gsr_model_if_needed(
                &self.swaptionlet_model,
                discount,
                discount_clock,
                swap.latest_relevant_date().max(term_date),
            )?;

            let is_payer = swap.side() == SwapType::Payer;
            let exposures = self.integrate_exposure(
                fixed_leg,
                term_date,
                market.as_of,
                counterparty,
                investor,
                |swaplet_start| {
                    Ok(match &self.convention {
                        CvaSwapletConvention::QuantLibMakeVanillaSwap {
                            index,
                            fixed_tenor,
                            fixed_clock,
                        } => {
                            if gearing.val() != 1.0
                                || gearing.has_nonzero_derivative_lanes()
                                || spread.val() != 0.0
                                || spread.has_nonzero_derivative_lanes()
                            {
                                return Err(CvaSwapEngineError::InvalidInput);
                            }
                            let make_swap = build_ql_make_vanilla_swap(
                                swap.notional(),
                                swap.side(),
                                index.clone(),
                                *fixed_tenor,
                                fixed_clock.clone(),
                                swaplet_start,
                                term_date,
                            )?;
                            price_ibor_tail_pair(
                                make_swap.notional(),
                                is_payer,
                                make_swap.fixed_leg(),
                                make_swap.floating_leg(),
                                swaplet_start,
                                dates.npv_date,
                                base_fair_rate,
                                T::one(),
                                T::zero(),
                                market,
                                discount,
                                discount_clock,
                                &self.swaptionlet_model,
                                gsr_cache.as_ref(),
                                investor.is_some(),
                            )?
                        }
                        CvaSwapletConvention::ContractualTail => {
                            let f_tail = tail_fixed_periods(fixed_leg, swaplet_start, dates);
                            let fl_tail = tail_ibor_coupons(floating_leg, swaplet_start, dates);
                            if f_tail.is_empty() || fl_tail.is_empty() {
                                (T::zero(), T::zero())
                            } else {
                                price_ibor_tail_pair(
                                    swap.notional(),
                                    is_payer,
                                    f_tail,
                                    fl_tail,
                                    swaplet_start,
                                    dates.npv_date,
                                    fixed_rate,
                                    gearing,
                                    spread,
                                    market,
                                    discount,
                                    discount_clock,
                                    &self.swaptionlet_model,
                                    gsr_cache.as_ref(),
                                    investor.is_some(),
                                )?
                            }
                        }
                    })
                },
            )?;
            finalize_cva_result(
                base.npv,
                base.fixed_leg_npv,
                base.floating_leg_npv,
                base.fixed_annuity,
                base_fair_rate,
                exposures,
                counterparty,
                investor,
                |bcva| Ok(base_fair_rate + if is_payer { -bcva } else { bcva } / base.fixed_annuity),
            )
        })
    }

    /// Unilateral convenience entry point on [`DatedIborSwap`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_ibor_swap_unilateral<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
        Cc: DefaultProbabilityTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
        counterparty: &CvaCreditLeg<'_, T, Cc>,
    ) -> Result<CounterpartyAdjSwapResult<T>, CvaSwapEngineError> {
        self.price_ibor_swap::<F, D, Cc, Cc>(
            swap,
            market,
            discount,
            discount_clock,
            dates,
            fixed_rate,
            gearing,
            spread,
            counterparty,
            None,
        )
    }

    /// Price a dated fixed-vs-OIS swap (`DatedOisSwap` or `BuiltOisSwap`) with unilateral or
    /// bilateral counterparty valuation adjustment.
    ///
    /// Optional `fixed_periods` must match the resolved fixed leg, including
    /// payment dates and day-count fractions. Pass `None` to use it directly.
    #[allow(clippy::too_many_arguments)]
    pub fn price_ois_swap<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
        Cc: DefaultProbabilityTermStructure<T> + ?Sized,
        Ci: DefaultProbabilityTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedOisSwap,
        fixed_periods: Option<&[FixedCouponPeriod]>,
        market: &OvernightMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
        counterparty: &CvaCreditLeg<'_, T, Cc>,
        investor: Option<&CvaCreditLeg<'_, T, Ci>>,
    ) -> Result<CounterpartyAdjSwapResult<T>, CvaSwapEngineError> {
        TapeScope::rollback_on_err(|| {
            counterparty.validate()?;
            if let Some(inv) = investor {
                inv.validate()?;
            }
            if matches!(
                self.convention,
                CvaSwapletConvention::QuantLibMakeVanillaSwap { .. }
            ) {
                return Err(CvaSwapEngineError::InvalidInput);
            }
            validate_swaptionlet_model(&self.swaptionlet_model)?;

            let base = swap.price(
                market,
                discount,
                discount_clock,
                dates,
                fixed_rate,
                gearing,
                spread,
            )?;
            let base_fair_rate = base
                .fair_fixed_rate
                .ok_or(CvaSwapEngineError::InvalidInput)?;

            let fixed_leg = swap.fixed_leg();
            // The risk-free price and exposure tails must describe the same
            // trade. The optional schedule is a resolved copy of its fixed leg.
            if fixed_periods.is_some_and(|p| p != fixed_leg) {
                return Err(CvaSwapEngineError::InvalidInput);
            }
            let overnight_leg = swap.overnight_leg();
            let last_fixed = fixed_leg
                .last()
                .ok_or(CvaSwapEngineError::InvalidInput)?
                .payment_date;
            let last_float = overnight_leg
                .last()
                .ok_or(CvaSwapEngineError::InvalidInput)?
                .payment_date();
            let term_date = last_fixed.max(last_float);
            let gsr = build_gsr_model_if_needed(
                &self.swaptionlet_model,
                discount,
                discount_clock,
                swap.latest_relevant_date().max(term_date),
            )?;
            let mut fixed = Vec::with_capacity(fixed_leg.len());
            for (i, p) in fixed_leg.iter().enumerate() {
                if dates.entitled(p.payment_date) {
                    fixed.push(OisFixedCash {
                        start: p.accrual_start,
                        pay: p.payment_date,
                        unit: swap.notional() * p.fraction,
                        amount: swap.fixed_coupon_amount(Some(fixed_leg), i, fixed_rate)?,
                    });
                }
            }
            let exposures = self.integrate_exposure(
                fixed_leg,
                term_date,
                market.as_of,
                counterparty,
                investor,
                |exercise| {
                    let fixed_tail = &fixed[fixed.partition_point(|p| p.start < exercise)..];
                    let overnight_tail = &overnight_leg[overnight_leg.partition_point(|c| {
                        c.accrual_start() < exercise
                            || !dates.entitled_coupon(c.payment_date(), c.ex_coupon_date())
                    })..];
                    if fixed_tail.is_empty() || overnight_tail.is_empty() {
                        return Ok((T::zero(), T::zero()));
                    }
                    price_ois_tail_pair(
                        swap.notional(),
                        swap.side() == SwapType::Payer,
                        fixed_tail,
                        overnight_tail,
                        exercise,
                        dates.npv_date,
                        gearing,
                        spread,
                        market,
                        discount,
                        discount_clock,
                        &self.swaptionlet_model,
                        gsr.as_ref(),
                        investor.is_some(),
                    )
                },
            )?;
            finalize_cva_result(
                base.npv,
                base.fixed_leg_npv,
                base.overnight_leg_npv,
                base.fixed_annuity,
                base_fair_rate,
                exposures,
                counterparty,
                investor,
                |bcva| {
                    Ok(swap.implied_fixed_rate(
                        discount,
                        discount_clock,
                        dates,
                        bcva - base.overnight_leg_npv,
                    )?)
                },
            )
        })
    }

    /// Convenience wrapper for [`BuiltOisSwap`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_built_ois_swap<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
        Cc: DefaultProbabilityTermStructure<T> + ?Sized,
        Ci: DefaultProbabilityTermStructure<T> + ?Sized,
    >(
        &self,
        built: &BuiltOisSwap,
        market: &OvernightMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
        counterparty: &CvaCreditLeg<'_, T, Cc>,
        investor: Option<&CvaCreditLeg<'_, T, Ci>>,
    ) -> Result<CounterpartyAdjSwapResult<T>, CvaSwapEngineError> {
        self.price_ois_swap(
            &built.swap,
            None,
            market,
            discount,
            discount_clock,
            dates,
            fixed_rate,
            gearing,
            spread,
            counterparty,
            investor,
        )
    }

    fn integrate_exposure<
        Cc: DefaultProbabilityTermStructure<T> + ?Sized,
        Ci: DefaultProbabilityTermStructure<T> + ?Sized,
    >(
        &self,
        fixed: &[FixedCouponPeriod],
        last_payment: Date,
        as_of: Date,
        counterparty: &CvaCreditLeg<'_, T, Cc>,
        investor: Option<&CvaCreditLeg<'_, T, Ci>>,
        mut tail: impl FnMut(Date) -> Result<(T, T), CvaSwapEngineError>,
    ) -> Result<Exposures<T>, CvaSwapEngineError> {
        let price_date = counterparty.curve.reference_date();
        if investor.is_some_and(|i| i.curve.reference_date() > price_date) {
            return Err(CvaSwapEngineError::InvalidInput);
        }
        let ends: Vec<_> = if let Some(grid) = &self.exposure_dates {
            if grid.windows(2).any(|w| w[0] >= w[1]) {
                return Err(CvaSwapEngineError::InvalidInput);
            }
            grid.clone()
        } else {
            match self.convention {
                CvaSwapletConvention::QuantLibMakeVanillaSwap { .. } => {
                    fixed.iter().map(|p| p.payment_date).collect()
                }
                CvaSwapletConvention::ContractualTail => fixed
                    .iter()
                    .skip(1)
                    .map(|p| p.accrual_start)
                    .chain([last_payment])
                    .collect(),
            }
        };
        let mut start = price_date;
        let mut out = Exposures {
            counterparty: T::zero(),
            investor: T::zero(),
            buckets: Vec::with_capacity(ends.len()),
        };
        for end in ends.into_iter().filter(|d| *d >= price_date) {
            if start >= last_payment {
                break;
            }
            let end = end.min(last_payment);
            let dp_c = default_prob_dates(counterparty.curve, counterparty.clock, start, end)?;
            let dp_i = match investor {
                Some(i) => default_prob_dates(i.curve, i.clock, start, end)?,
                None => T::zero(),
            };
            let (call, put) = if start < as_of || (start == as_of && !self.include_exercise_today) {
                (T::zero(), T::zero())
            } else {
                tail(start)?
            };
            let c = call * dp_c;
            let i = put * dp_i;
            out.counterparty += c;
            out.investor += i;
            let cva_increment = counterparty.loss(c);
            let dva_increment = investor.map_or(T::zero(), |leg| leg.loss(i));
            if ![call, put, cva_increment, dva_increment]
                .iter()
                .all(|x| x.all_lanes_finite())
            {
                return Err(CvaSwapEngineError::Numerical);
            }
            out.buckets.push(CvaSwapBucket {
                bucket_start: start,
                bucket_end: end,
                ctpty_swaptionlet_npv: call,
                investor_swaptionlet_npv: put,
                ctpty_default_prob: dp_c,
                investor_default_prob: dp_i,
                cva_increment,
                dva_increment,
            });
            start = end;
        }
        Ok(out)
    }
}

struct Exposures<T: Real> {
    counterparty: T,
    investor: T,
    buckets: Vec<CvaSwapBucket<T>>,
}

fn validate_swaptionlet_model<T: Real>(
    model: &CvaSwaptionletModel<T>,
) -> Result<(), CvaSwapEngineError> {
    match model {
        CvaSwaptionletModel::Black { volatility, .. }
        | CvaSwaptionletModel::Bachelier { volatility, .. } => {
            if !volatility.all_lanes_finite() || volatility.val() < 0.0 {
                return Err(CvaSwapEngineError::InvalidInput);
            }
        }
        CvaSwaptionletModel::ShiftedBlack {
            volatility, shift, ..
        } => {
            if !volatility.all_lanes_finite() || volatility.val() < 0.0 || !shift.all_lanes_finite()
            {
                return Err(CvaSwapEngineError::InvalidInput);
            }
        }
        CvaSwaptionletModel::HullWhite1F { a, sigma, .. } => {
            if !a.all_lanes_finite() || !sigma.all_lanes_finite() || sigma.val() < 0.0 {
                return Err(CvaSwapEngineError::InvalidInput);
            }
        }
        CvaSwaptionletModel::Gsr1F(gsr) => {
            if gsr
                .volatilities()
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
                || gsr.reversions().iter().any(|k| !k.all_lanes_finite())
            {
                return Err(CvaSwapEngineError::InvalidInput);
            }
        }
    }
    Ok(())
}

fn build_gsr_model_if_needed<T: Real, D: YieldTermStructure<T> + ?Sized>(
    model: &CvaSwaptionletModel<T>,
    discount: &D,
    discount_clock: &DayCounter,
    horizon_date: Date,
) -> Result<Option<DatedGsrModel<T>>, CvaSwapEngineError> {
    match model {
        CvaSwaptionletModel::HullWhite1F {
            a,
            sigma,
            model_clock,
        } => {
            let origin = discount.reference_date();
            let clk = model_clock
                .clone()
                .unwrap_or_else(|| discount_clock.clone());
            let t_star = clk.year_fraction(origin, horizon_date, None, None).max(1.0) + 1.0;
            Ok(Some(DatedGsrModel::constant(
                origin, clk, *a, *sigma, t_star,
            )?))
        }
        CvaSwaptionletModel::Gsr1F(gsr) => {
            if gsr.reference_date() != discount.reference_date() {
                return Err(CvaSwapEngineError::InvalidInput);
            }
            Ok(Some(gsr.clone()))
        }
        _ => Ok(None),
    }
}

fn default_prob_dates<T: Real, C: DefaultProbabilityTermStructure<T> + ?Sized>(
    credit: &C,
    clock: &DayCounter,
    d1: Date,
    d2: Date,
) -> Result<T, CvaSwapEngineError> {
    let origin = credit.reference_date();
    if d1 > d2 || d2 < origin {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    if d1 == d2 || d2 == origin {
        return Ok(T::zero());
    }
    let t1 = if d1 <= origin {
        0.0
    } else {
        clock.year_fraction(origin, d1, None, None)
    };
    let t2 = clock.year_fraction(origin, d2, None, None);
    if !t1.is_finite() || !t2.is_finite() || t1 < 0.0 || t2 < t1 {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    let dp = credit.default_probability(t1, t2);
    if !dp.all_lanes_finite() || dp.val() < -64.0 * f64::EPSILON {
        return Err(CvaSwapEngineError::Numerical);
    }
    Ok(dp.max_val(T::zero()))
}

fn build_ql_make_vanilla_swap(
    notional: f64,
    side: SwapType,
    index: Arc<RateIndex>,
    fixed_tenor: Period,
    fixed_clock: DayCounter,
    start_date: Date,
    end_date: Date,
) -> Result<DatedIborSwap, CvaSwapEngineError> {
    let cal = Arc::new(index.fixing_calendar().clone());
    let float_bdc = index.business_day_convention();
    let float_tenor = index.tenor();
    let float_clock = index.day_counter().clone();

    let fixed_sched = ScheduleBuilder::new(start_date, end_date, fixed_tenor, cal.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::ModifiedFollowing)
        .rule(DateGenerationRule::Backward)
        .end_of_month(false)
        .try_build()?;
    let float_sched = ScheduleBuilder::new(start_date, end_date, float_tenor, cal.clone())
        .convention(float_bdc)
        .termination_convention(float_bdc)
        .rule(DateGenerationRule::Backward)
        .end_of_month(false)
        .try_build()?;
    let fixed_pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::ModifiedFollowing,
        lag_business_days: 0,
    };
    let float_pay = SwapPayment {
        calendar: &cal,
        convention: float_bdc,
        lag_business_days: 0,
    };
    Ok(DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side,
            notional,
            index,
            fixed_tenor,
            float_tenor,
            fixed_clock,
            float_clock,
            fixed_payment: fixed_pay,
            float_payment: float_pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )?)
}

fn tail_fixed_periods(
    fixed: &[FixedCouponPeriod],
    exercise: Date,
    dates: SwapValuationDates,
) -> &[FixedCouponPeriod] {
    let idx =
        fixed.partition_point(|p| p.accrual_start < exercise || !dates.entitled(p.payment_date));
    &fixed[idx..]
}

fn tail_ibor_coupons(
    floating: &[IborCoupon],
    exercise: Date,
    dates: SwapValuationDates,
) -> &[IborCoupon] {
    let idx = floating.partition_point(|c| {
        c.accrual_start() < exercise || !dates.entitled_coupon(c.payment_date(), c.ex_coupon_date())
    });
    &floating[idx..]
}

#[allow(clippy::too_many_arguments)]
fn price_black_or_bachelier_pair<T: Real>(
    forward: T,
    adj_strike: T,
    annuity: T,
    is_payer: bool,
    exercise: Date,
    as_of: Date,
    model: &CvaSwaptionletModel<T>,
    need_investor: bool,
) -> Result<(T, T), CvaSwapEngineError> {
    let (opt_model, vol, vol_ref, vol_clk) = match model {
        CvaSwaptionletModel::Black {
            volatility,
            vol_reference,
            vol_clock,
        } => (
            OptionletModel::ShiftedLognormal { shift: T::zero() },
            *volatility,
            vol_reference.unwrap_or(as_of),
            vol_clock,
        ),
        CvaSwaptionletModel::ShiftedBlack {
            volatility,
            shift,
            vol_reference,
            vol_clock,
        } => (
            OptionletModel::ShiftedLognormal { shift: *shift },
            *volatility,
            vol_reference.unwrap_or(as_of),
            vol_clock,
        ),
        CvaSwaptionletModel::Bachelier {
            volatility,
            vol_reference,
            vol_clock,
        } => (
            OptionletModel::Normal,
            *volatility,
            vol_reference.unwrap_or(as_of),
            vol_clock,
        ),
        _ => unreachable!(),
    };

    if exercise < vol_ref {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    let t = if exercise == vol_ref {
        0.0
    } else {
        vol_clk.year_fraction(vol_ref, exercise, None, None)
    };
    if !t.is_finite() || t < 0.0 {
        return Err(CvaSwapEngineError::InvalidInput);
    }

    let eval_side = |call: bool| -> Result<T, CvaSwapEngineError> {
        if t == 0.0 || vol.val() == 0.0 {
            let sign = if call { 1.0 } else { -1.0 };
            Ok(((forward - adj_strike) * sign).max_val(T::zero()) * annuity)
        } else {
            Ok(opt_model.unit_price(forward, adj_strike, t, vol, call)? * annuity)
        }
    };

    let ctpty = eval_side(is_payer)?;
    let inv = if need_investor {
        eval_side(!is_payer)?
    } else {
        T::zero()
    };
    Ok((ctpty, inv))
}

#[allow(clippy::too_many_arguments)]
fn price_ibor_tail_pair<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    notional: f64,
    is_payer: bool,
    fixed_tail: &[FixedCouponPeriod],
    float_tail: &[IborCoupon],
    exercise: Date,
    npv_date: Date,
    strike: T,
    gearing: T,
    spread: T,
    market: &IndexMarket<'_, F>,
    discount: &D,
    discount_clock: &DayCounter,
    model: &CvaSwaptionletModel<T>,
    gsr: Option<&DatedGsrModel<T>>,
    need_investor: bool,
) -> Result<(T, T), CvaSwapEngineError> {
    let origin = discount.reference_date();
    if exercise < origin {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    let disc_d = CashflowDiscount::new(discount, discount_clock, npv_date)?;

    if let Some(gsr_model) = gsr {
        return price_ibor_tail_gsr_pair(
            notional,
            is_payer,
            fixed_tail,
            float_tail,
            exercise,
            strike,
            gearing,
            spread,
            market,
            &disc_d,
            gsr_model,
            need_investor,
        );
    }

    let mut fixed_annuity = T::zero();
    for p in fixed_tail {
        fixed_annuity += disc_d.at(p.payment_date)? * (notional * p.fraction);
    }
    if !fixed_annuity.all_lanes_finite() || fixed_annuity.val() <= 0.0 {
        return Err(CvaSwapEngineError::Numerical);
    }

    let mut floating_annuity = T::zero();
    let mut float_base = T::zero();
    for c in float_tail {
        let pv01 = disc_d.at(c.payment_date())? * (notional * c.accrual_fraction());
        if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
            let adj = c.value(market, 1.0, T::one(), T::zero())?.adjusted_fixing;
            float_base += (gearing * adj) * pv01;
        }
        floating_annuity += pv01;
    }

    let forward = float_base / fixed_annuity;
    let spread_corr = spread * (floating_annuity / fixed_annuity);
    let adj_strike = strike - spread_corr;
    price_black_or_bachelier_pair(
        forward,
        adj_strike,
        fixed_annuity,
        is_payer,
        exercise,
        market.as_of,
        model,
        need_investor,
    )
}

#[allow(clippy::too_many_arguments)]
fn price_ibor_tail_gsr_pair<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    notional: f64,
    is_payer: bool,
    fixed_tail: &[FixedCouponPeriod],
    float_tail: &[IborCoupon],
    exercise: Date,
    strike: T,
    gearing: T,
    spread: T,
    market: &IndexMarket<'_, F>,
    disc_d: &CashflowDiscount<'_, T, D>,
    gsr: &DatedGsrModel<T>,
    need_investor: bool,
) -> Result<(T, T), CvaSwapEngineError> {
    let expiry = gsr.time_from_reference(exercise)?;
    let mut flows = GsrSwaptionCashflows::default();
    for f in fixed_tail {
        let pv = -strike * (notional * f.fraction) * disc_d.at(f.payment_date)?;
        flows.payment(pv, gsr.time_from_reference(f.payment_date)?);
    }
    for c in float_tail {
        let payment = gsr.time_from_reference(c.payment_date())?;
        let annuity = disc_d.at(c.payment_date())? * (notional * c.accrual_fraction());
        if spread.val() != 0. || spread.has_nonzero_derivative_lanes() {
            flows.payment(spread * annuity, payment);
        }
        if gearing.val() == 0. && !gearing.has_nonzero_derivative_lanes() {
            continue;
        }
        // A published fixing is cash even when the deposit starts after exercise.
        let known = c
            .index()
            .historical_fixing(c.fixing_date(), market.as_of, market.policy, market.history)
            .map_err(IborCouponError::from)?;
        let start = c.fixing_value_date();
        let end = c.fixing_end_date();
        if let Some(rate) = known {
            flows.payment(gearing * rate * annuity, payment);
        } else if start < exercise {
            let rate = c.value(market, 1., T::one(), T::zero())?.adjusted_fixing;
            flows.payment(gearing * rate * annuity, payment);
        } else {
            let tau = c
                .index()
                .day_counter()
                .year_fraction(start, end, None, None);
            if !tau.is_finite() || tau <= 0. {
                return Err(CvaSwapEngineError::InvalidInput);
            }
            let growth = forecast_log_growth(start, end, market.forward, market.curve_clock)
                .map_err(IborCouponError::from)?;
            flows.deposit(
                gearing * (annuity / tau),
                growth,
                gsr.time_from_reference(c.fixing_date().max(exercise))?,
                gsr.time_from_reference(start)?,
                gsr.time_from_reference(end)?,
                payment,
            );
        }
    }
    exposure_sides(flows.exposure_pair(gsr, expiry), is_payer, need_investor)
}

struct OisFixedCash<T> {
    start: Date,
    pay: Date,
    unit: f64,
    amount: T,
}

#[allow(clippy::too_many_arguments)]
fn price_ois_tail_pair<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    notional: f64,
    is_payer: bool,
    fixed_tail: &[OisFixedCash<T>],
    overnight_tail: &[ql_instruments::OvernightCoupon],
    exercise: Date,
    npv_date: Date,
    gearing: T,
    spread: T,
    market: &OvernightMarket<'_, F>,
    discount: &D,
    discount_clock: &DayCounter,
    model: &CvaSwaptionletModel<T>,
    gsr: Option<&DatedGsrModel<T>>,
    need_investor: bool,
) -> Result<(T, T), CvaSwapEngineError> {
    let origin = discount.reference_date();
    if exercise < origin {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    let disc_d = CashflowDiscount::new(discount, discount_clock, npv_date)?;

    let live_gearing = gearing.val() != 0. || gearing.has_nonzero_derivative_lanes();
    if let Some(gsr_model) = gsr {
        let t_exp = gsr_model.time_from_reference(exercise)?;
        let sd = gsr_model.deviation(0., t_exp);
        if !sd.all_lanes_finite() {
            return Err(CvaSwapEngineError::Numerical);
        }
        let needs_resets = live_gearing
            && overnight_tail.iter().any(|c| {
                c.projected_growth_dates(market.as_of)
                    .is_none_or(|(s, _)| s < exercise)
            });
        if needs_resets {
            let mut exposure = OvernightExposure {
                sd,
                notional,
                gearing,
                fixed: Vec::with_capacity(fixed_tail.len()),
                floating: Vec::with_capacity(overnight_tail.len()),
            };
            let loading = |date| -> Result<T, CvaSwapEngineError> {
                let t = gsr_model.time_from_reference(date)?;
                if t < t_exp {
                    return Err(CvaSwapEngineError::InvalidInput);
                }
                Ok(gsr_model.g_factor(t_exp, t) * sd)
            };
            for p in fixed_tail {
                exposure
                    .fixed
                    .push((-p.amount * disc_d.at(p.pay)?, loading(p.pay)?));
            }
            for c in overnight_tail {
                let pay = c.payment_date();
                let df = disc_d.at(pay)?;
                let w = loading(pay)?;
                let daily = c.convention().daily_spread;
                if !daily && (spread.val() != 0. || spread.has_nonzero_derivative_lanes()) {
                    exposure
                        .fixed
                        .push((spread * (notional * c.accrual_fraction()) * df, w));
                }
                let plan = gsr_model.overnight_projection(c, market, exercise, true)?;
                exposure.floating.push(ProjectedOvernightCash {
                    plan,
                    discount: df,
                    loading: w,
                    daily_spread: if daily { spread } else { T::zero() },
                });
            }
            let (call, put) = exposure.integrate()?;
            let (c, i) = if is_payer { (call, put) } else { (put, call) };
            return Ok((c, if need_investor { i } else { T::zero() }));
        }
        let mut flows = GsrSwaptionCashflows::default();
        for p in fixed_tail {
            flows.payment(
                -p.amount * disc_d.at(p.pay)?,
                gsr_model.time_from_reference(p.pay)?,
            );
        }
        for c in overnight_tail {
            let tp = gsr_model.time_from_reference(c.payment_date())?;
            let annuity = disc_d.at(c.payment_date())? * (notional * c.accrual_fraction());
            if !c.convention().daily_spread
                && (spread.val() != 0. || spread.has_nonzero_derivative_lanes())
            {
                flows.payment(spread * annuity, tp);
            }
            if live_gearing {
                let (start, end) = c
                    .projected_growth_dates(market.as_of)
                    .ok_or(CvaSwapEngineError::InvalidInput)?;
                let growth = forecast_log_growth(start, end, market.forward, market.curve_clock)
                    .map_err(OvernightCouponError::from)?;
                // The exchange accounts for covariance up to exercise.
                // Subsequent fixings still have exposure to payment lag.
                let delay = gsr_model.overnight_payment_delay(c, exercise, start, end)?;
                flows.deposit(
                    gearing * (annuity / c.compounding_fraction()?),
                    growth + delay,
                    t_exp,
                    gsr_model.time_from_reference(start)?,
                    gsr_model.time_from_reference(end)?,
                    tp,
                );
            }
        }
        return exposure_sides(
            flows.exposure_pair(gsr_model, t_exp),
            is_payer,
            need_investor,
        );
    }

    let mut fixed_annuity = T::zero();
    let mut fixed_pv = T::zero();
    for p in fixed_tail {
        let df = disc_d.at(p.pay)?;
        fixed_annuity += df * p.unit;
        fixed_pv += p.amount * df;
    }
    if !fixed_annuity.all_lanes_finite() || fixed_annuity.val() <= 0.0 {
        return Err(CvaSwapEngineError::Numerical);
    }

    let mut float_base = T::zero();
    let mut spread_pv = T::zero();
    for c in overnight_tail {
        let dp = disc_d.at(c.payment_date())?;
        let daily = c.convention().daily_spread;
        if live_gearing {
            let inside = if daily { spread } else { T::zero() };
            float_base += c.value(market, notional, gearing, inside)?.amount * dp;
        }
        if !daily {
            spread_pv += spread * (notional * c.accrual_fraction()) * dp;
        }
    }
    let forward = float_base / fixed_annuity;
    let adj_strike = (fixed_pv - spread_pv) / fixed_annuity;
    price_black_or_bachelier_pair(
        forward,
        adj_strike,
        fixed_annuity,
        is_payer,
        exercise,
        market.as_of,
        model,
        need_investor,
    )
}

// Daily spreads, arithmetic averages, lockouts and known fixings require a
// full coupon calculation. Prepare the dated coefficients once, then use
// the same calculation for the mark and for its Gaussian state derivative.
struct ProjectedOvernightCash<'a, T: Real> {
    plan: ql_instruments::OvernightProjection<'a, (T, T)>,
    discount: T,
    loading: T,
    daily_spread: T,
}

struct OvernightExposure<'a, T: Real> {
    fixed: Vec<(T, T)>,
    floating: Vec<ProjectedOvernightCash<'a, T>>,
    sd: T,
    notional: f64,
    gearing: T,
}

impl<T: Real> OvernightExposure<'_, T> {
    fn mark<U: Real>(&self, z: U, cast: impl Fn(T) -> U) -> Result<U, CvaSwapEngineError> {
        let mut pv = ql_math::sample_moments::OrderedRiskSum::default();
        let state = z * cast(self.sd);
        let exponent = |w: T| -cast(w) * (z + cast(w) * 0.5);
        for &(amount, w) in &self.fixed {
            let e = exponent(w);
            if e.val().abs() < 0.25 {
                pv.add(cast(amount));
                pv.add(cast(amount) * e.exp_m1());
            } else {
                pv.add(cast(amount) * e.exp());
            }
        }
        for c in &self.floating {
            let cash = c.plan.value(
                self.notional,
                cast(self.gearing),
                cast(c.daily_spread),
                |(base, dg)| cast(dg).mul_add(state, cast(base)),
            )?;
            pv.add(cash.amount * cast(c.discount) * exponent(c.loading).exp());
        }
        let value = pv.value();
        value
            .all_lanes_finite()
            .then_some(value)
            .ok_or(CvaSwapEngineError::Numerical)
    }

    fn slope(&self, z: f64) -> Result<f64, CvaSwapEngineError> {
        use ql_ad::Dual;
        Ok(self
            .mark(Dual::<1>::variable(z, 0), |x| Dual::from_value(x.val()))?
            .d[0])
    }

    fn crossings(&self) -> Result<Vec<f64>, CvaSwapEngineError> {
        // Bracket local extrema too. Two crossings in the same panel
        // can enclose a short exercise window with matching endpoint signs.
        let error = |_| CvaSwapEngineError::Numerical;
        let mut grid = vec![-40.];
        let mut left = self.slope(-40.)?;
        for i in -39..=40 {
            let b = f64::from(i);
            let right = self.slope(b)?;
            if left != 0. && right != 0. && left.is_sign_positive() != right.is_sign_positive() {
                let x = ql_math::try_brent_solve(|z| self.slope(z), b - 1., b, 1e-13, 100, error)?;
                if x > b - 1. && x < b {
                    grid.push(x)
                }
            }
            grid.push(b);
            left = right;
        }
        let mark = |z| self.mark(z, |x| x.val());
        let mut roots = Vec::new();
        let mut a = grid[0];
        let mut fa = mark(a)?;
        for &b in &grid[1..] {
            let fb = mark(b)?;
            if fa == 0. && self.slope(a)? != 0. {
                roots.push(a);
            } else if fa != 0. && fb != 0. && fa.is_sign_positive() != fb.is_sign_positive() {
                roots.push(ql_math::try_brent_solve(mark, a, b, 1e-14, 100, error)?);
            }
            a = b;
            fa = fb;
        }
        Ok(roots)
    }

    fn integrate(&self) -> Result<(T, T), CvaSwapEngineError> {
        use ql_ad::ScaledJetCoeff as Wide;
        if self.sd.val() == 0. {
            let mark = self.mark(T::zero(), std::convert::identity)?;
            return Ok((mark.max_val(T::zero()), (-mark).max_val(T::zero())));
        }
        let roots = self.crossings()?;
        // At fixed integration limits the first boundary term vanishes.
        // Both positive parts have the same second derivative contribution
        // phi(z) dV dV' / |V_z|, including a root exactly on a panel edge.
        let mut convexity = T::zero();
        if T::needs_second_order() {
            for &z in &roots {
                let p = self.mark(T::from_f64(z), std::convert::identity)?;
                if p.has_nonzero_derivative_lanes() {
                    let slope = self.slope(z)?.abs();
                    if slope == 0. {
                        return Err(CvaSwapEngineError::Numerical);
                    }
                    let gamma =
                        Wide::from_log_product(1. / std::f64::consts::TAU.sqrt(), -0.5 * z * z)
                            / Wide::from_f64(slope);
                    convexity += T::lift_jet2_fn(&[p], 0., |_| Wide::ZERO, |_, _| gamma);
                }
            }
        }
        let rule = ql_math::quadrature::gauss_legendre(24);
        let mut cuts: Vec<_> = (-10..=10).map(|k| f64::from(4 * k)).collect();
        cuts.extend(roots);
        cuts.sort_unstable_by(f64::total_cmp);
        cuts.dedup();
        let mut positive = Vec::new();
        let mut negative = Vec::new();
        for interval in cuts.windows(2) {
            let h = (interval[1] - interval[0]) * 0.5;
            let mid = interval[0] + h;
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let z = h.mul_add(x, mid);
                let value = self.mark(T::from_f64(z), std::convert::identity)?;
                let weight =
                    Wide::from_log_product(h * w / std::f64::consts::TAU.sqrt(), -0.5 * z * z);
                if value.val() >= 0. {
                    positive.push((weight, [value]));
                } else {
                    negative.push((-weight, [value]));
                }
            }
        }
        Ok((
            T::sum_products(&positive) + convexity,
            T::sum_products(&negative) + convexity,
        ))
    }
}

fn exposure_sides<T: Real>(
    pair: Result<(T, T), DatedGsrError>,
    payer: bool,
    need_investor: bool,
) -> Result<(T, T), CvaSwapEngineError> {
    let (call, put) = pair.map_err(|e| match e {
        DatedGsrError::BondOption(error) => CvaSwapEngineError::BondOption(error),
        error => CvaSwapEngineError::Gsr(error),
    })?;
    let (c, i) = if payer { (call, put) } else { (put, call) };
    Ok((c, if need_investor { i } else { T::zero() }))
}

#[allow(clippy::too_many_arguments)]
fn finalize_cva_result<
    T: Real,
    Cc: DefaultProbabilityTermStructure<T> + ?Sized,
    Ci: DefaultProbabilityTermStructure<T> + ?Sized,
>(
    base_swap_npv: T,
    base_fixed_leg_npv: T,
    base_floating_leg_npv: T,
    base_fixed_annuity: T,
    base_fair_rate: T,
    exposures: Exposures<T>,
    counterparty: &CvaCreditLeg<'_, T, Cc>,
    investor: Option<&CvaCreditLeg<'_, T, Ci>>,
    adjusted_rate: impl FnOnce(T) -> Result<T, CvaSwapEngineError>,
) -> Result<CounterpartyAdjSwapResult<T>, CvaSwapEngineError> {
    let Exposures {
        counterparty: cum_ctpty_exposure,
        investor: cum_investor_exposure,
        buckets,
    } = exposures;
    let cva = counterparty.loss(cum_ctpty_exposure);
    let dva = investor.map_or(T::zero(), |leg| leg.loss(cum_investor_exposure));
    let bcva = cva - dva;
    let npv = base_swap_npv - bcva;
    let fair_rate = adjusted_rate(bcva)?;

    if ![
        npv,
        base_swap_npv,
        base_fixed_leg_npv,
        base_floating_leg_npv,
        base_fixed_annuity,
        base_fair_rate,
        fair_rate,
        cva,
        dva,
        bcva,
        cum_ctpty_exposure,
        cum_investor_exposure,
    ]
    .iter()
    .all(|v| v.all_lanes_finite())
    {
        return Err(CvaSwapEngineError::Numerical);
    }

    Ok(CounterpartyAdjSwapResult {
        npv,
        base_swap_npv,
        base_fixed_leg_npv,
        base_floating_leg_npv,
        base_fixed_annuity,
        base_fair_rate,
        fair_rate,
        cva,
        dva,
        bcva,
        cum_ctpty_exposure,
        cum_investor_exposure,
        buckets,
    })
}
