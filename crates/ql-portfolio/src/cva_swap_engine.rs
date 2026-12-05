//! Analytical unilateral and bilateral counterparty valuation adjustment (`CVA`, `DVA`, `BCVA`)
//! engine for dated fixed-vs-IBOR (`DatedIborSwap`) and fixed-vs-OIS (`DatedOisSwap`) swaps,
//! matching `QuantLib::CounterpartyAdjSwapEngine` (`ql/pricingengines/swap/cvaswapengine.{hpp,cpp}`)
//! at `156c70ecb` and generalizing to contractual multi-curve IBOR/OIS tails, wrong-way scalar
//! adjustments, and Black / Shifted-Black / Bachelier / 1F Hull–White / GSR swaptionlet models.

use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_credit::{CreditError, DefaultProbabilityTermStructure};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixedCouponPeriod, RateIndex, SwapPayment,
    SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{
    BuiltOisSwap, DatedIborError, DatedIborSwap, DatedIborSwapTerms, DatedOisError, DatedOisSwap,
    IborCoupon, IborCouponConvention, IborCouponError, IndexMarket, OvernightCouponError,
    OvernightMarket, SwapType,
};
use ql_math::brent_solve;
use ql_models::hull_white::forward_bond_option::CashSum;
use ql_models::{HullWhite1F, HwBondCashflow, HwBondOptionError};
use ql_rates::{DatedGsrError, DatedGsrModel, OptionletError, OptionletModel};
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
    /// Constant-parameter 1-factor Hull–White Gaussian short-rate swaptionlet
    /// (`QuantLib::JamshidianSwaptionEngine` on single-curve telescoping swaps, and exact
    /// $Q^{t_e}$-forward Gaussian 1D integration on multi-curve/spreaded/OIS swaps).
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

            let price_date = counterparty.curve.reference_date();
            if let Some(inv) = investor
                && inv.curve.reference_date() > price_date
            {
                return Err(CvaSwapEngineError::InvalidInput);
            }

            let fixed_leg = swap.fixed_leg();
            let floating_leg = swap.floating_leg();
            if fixed_leg.is_empty() || floating_leg.is_empty() {
                return Err(CvaSwapEngineError::InvalidInput);
            }

            let bucket_ends = self.resolve_ibor_bucket_ends(fixed_leg, price_date)?;
            let term_date = fixed_leg.last().unwrap().payment_date;
            let gsr_cache = build_gsr_model_if_needed(
                &self.swaptionlet_model,
                discount,
                discount_clock,
                swap.latest_relevant_date().max(term_date),
            )?;

            let mut swaplet_start = price_date;
            let mut cum_ctpty = T::zero();
            let mut cum_inv = T::zero();
            let mut buckets = Vec::with_capacity(bucket_ends.len());
            let is_payer = swap.side() == SwapType::Payer;

            for &next_fd in &bucket_ends {
                if next_fd < swaplet_start {
                    return Err(CvaSwapEngineError::InvalidInput);
                }
                let dp_c = default_prob_dates(
                    counterparty.curve,
                    counterparty.clock,
                    swaplet_start,
                    next_fd,
                )?;
                let dp_i = match investor {
                    Some(inv) => default_prob_dates(inv.curve, inv.clock, swaplet_start, next_fd)?,
                    None => T::zero(),
                };

                let expired = swaplet_start < market.as_of
                    || (swaplet_start == market.as_of && !self.include_exercise_today);
                let (ctpty_opt, inv_opt) = if expired || swaplet_start >= term_date {
                    (T::zero(), T::zero())
                } else {
                    match &self.convention {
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
                            let f_tail = tail_fixed_periods(fixed_leg, swaplet_start);
                            let fl_tail = tail_ibor_coupons(floating_leg, swaplet_start);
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
                    }
                };

                cum_ctpty += ctpty_opt * dp_c;
                cum_inv += inv_opt * dp_i;
                let cva_inc = (T::one() - counterparty.recovery_rate)
                    * counterparty.wwr_scale
                    * ctpty_opt
                    * dp_c;
                let dva_inc = match investor {
                    Some(inv) => (T::one() - inv.recovery_rate) * inv.wwr_scale * inv_opt * dp_i,
                    None => T::zero(),
                };
                buckets.push(CvaSwapBucket {
                    bucket_start: swaplet_start,
                    bucket_end: next_fd,
                    ctpty_swaptionlet_npv: ctpty_opt,
                    investor_swaptionlet_npv: inv_opt,
                    ctpty_default_prob: dp_c,
                    investor_default_prob: dp_i,
                    cva_increment: cva_inc,
                    dva_increment: dva_inc,
                });
                swaplet_start = next_fd;
            }

            finalize_cva_result(
                is_payer,
                base.npv,
                base.fixed_leg_npv,
                base.floating_leg_npv,
                base.fixed_annuity,
                base_fair_rate,
                cum_ctpty,
                cum_inv,
                counterparty,
                investor,
                buckets,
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
    /// Accepts optional explicit `fixed_periods` (`None` recovers exact fixed payment dates and
    /// unit coupon amounts directly from `swap`).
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

            // Determine Payer vs Receiver direction from a unit-rate, zero-gearing probe on `swap`.
            let probe = swap.price(
                market,
                discount,
                discount_clock,
                dates,
                T::one(),
                T::zero(),
                T::zero(),
            )?;
            let is_payer = probe.fixed_leg_npv.val() < 0.0;

            let overnight_leg = swap.overnight_leg();
            if overnight_leg.is_empty() {
                return Err(CvaSwapEngineError::InvalidInput);
            }

            let price_date = counterparty.curve.reference_date();
            if let Some(inv) = investor
                && inv.curve.reference_date() > price_date
            {
                return Err(CvaSwapEngineError::InvalidInput);
            }

            // Extract `(accrual_start_lb, payment_date, notional_times_fraction)` on the fixed leg.
            let unit_fixed_flows = match fixed_periods {
                Some(fp) => {
                    if fp.is_empty() {
                        return Err(CvaSwapEngineError::InvalidInput);
                    }
                    // Recover notional from total undiscounted unit fixed cashflows.
                    let notional = infer_ois_notional(swap, market, fp)?;
                    fp.iter()
                        .map(|p| (Some(p.accrual_start), p.payment_date, notional * p.fraction))
                        .collect::<Vec<_>>()
                }
                None => recover_ois_unit_fixed_flows(swap, market)?,
            };
            if unit_fixed_flows.is_empty() {
                return Err(CvaSwapEngineError::InvalidInput);
            }
            let inferred_notional =
                infer_ois_notional_from_overnight(swap, market, discount, discount_clock, dates)?;

            // Build exposure grid: use explicit `exposure_dates`, else overnight accrual boundaries
            // `>= price_date` (so payment-lagged OIS swaps exercise cleanly on reset boundaries!).
            let bucket_ends: Vec<Date> = if let Some(custom) = &self.exposure_dates {
                custom
                    .iter()
                    .copied()
                    .filter(|&d| d >= price_date)
                    .collect()
            } else {
                let mut bounds: Vec<Date> = overnight_leg
                    .iter()
                    .skip(1)
                    .map(|c| c.accrual_start())
                    .filter(|&d| d >= price_date)
                    .collect();
                let last_end = overnight_leg.last().unwrap().accrual_end();
                if last_end >= price_date && bounds.last().copied() != Some(last_end) {
                    bounds.push(last_end);
                }
                bounds
            };

            let horizon = swap.latest_relevant_date();
            let gsr_cache = build_gsr_model_if_needed(
                &self.swaptionlet_model,
                discount,
                discount_clock,
                horizon,
            )?;

            let mut swaplet_start = price_date;
            let mut cum_ctpty = T::zero();
            let mut cum_inv = T::zero();
            let mut buckets = Vec::with_capacity(bucket_ends.len());
            let last_boundary = overnight_leg.last().unwrap().accrual_end();

            for &next_d in &bucket_ends {
                if next_d < swaplet_start {
                    return Err(CvaSwapEngineError::InvalidInput);
                }
                let dp_c = default_prob_dates(
                    counterparty.curve,
                    counterparty.clock,
                    swaplet_start,
                    next_d,
                )?;
                let dp_i = match investor {
                    Some(inv) => default_prob_dates(inv.curve, inv.clock, swaplet_start, next_d)?,
                    None => T::zero(),
                };

                let expired = swaplet_start < market.as_of
                    || (swaplet_start == market.as_of && !self.include_exercise_today);
                let (ctpty_opt, inv_opt) = if expired || swaplet_start >= last_boundary {
                    (T::zero(), T::zero())
                } else {
                    let prev_on_pay = overnight_leg
                        .iter()
                        .rfind(|c| c.accrual_start() < swaplet_start)
                        .map(|c| c.payment_date());
                    let on_tail: Vec<_> = overnight_leg
                        .iter()
                        .filter(|c| c.accrual_start() >= swaplet_start)
                        .collect();
                    let f_tail: Vec<(Date, f64)> = unit_fixed_flows
                        .iter()
                        .filter(|&&(opt_s, pay, _)| match opt_s {
                            Some(s) => s >= swaplet_start,
                            None => pay > prev_on_pay.unwrap_or(swaplet_start),
                        })
                        .map(|&(_, pay, unit_amt)| (pay, unit_amt))
                        .collect();
                    if on_tail.is_empty() || f_tail.is_empty() {
                        (T::zero(), T::zero())
                    } else {
                        price_ois_tail_pair(
                            inferred_notional,
                            is_payer,
                            &f_tail,
                            &on_tail,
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
                };

                cum_ctpty += ctpty_opt * dp_c;
                cum_inv += inv_opt * dp_i;
                let cva_inc = (T::one() - counterparty.recovery_rate)
                    * counterparty.wwr_scale
                    * ctpty_opt
                    * dp_c;
                let dva_inc = match investor {
                    Some(inv) => (T::one() - inv.recovery_rate) * inv.wwr_scale * inv_opt * dp_i,
                    None => T::zero(),
                };
                buckets.push(CvaSwapBucket {
                    bucket_start: swaplet_start,
                    bucket_end: next_d,
                    ctpty_swaptionlet_npv: ctpty_opt,
                    investor_swaptionlet_npv: inv_opt,
                    ctpty_default_prob: dp_c,
                    investor_default_prob: dp_i,
                    cva_increment: cva_inc,
                    dva_increment: dva_inc,
                });
                swaplet_start = next_d;
            }

            finalize_cva_result(
                is_payer,
                base.npv,
                base.fixed_leg_npv,
                base.overnight_leg_npv,
                base.fixed_annuity,
                base_fair_rate,
                cum_ctpty,
                cum_inv,
                counterparty,
                investor,
                buckets,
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

    fn resolve_ibor_bucket_ends(
        &self,
        fixed_leg: &[FixedCouponPeriod],
        price_date: Date,
    ) -> Result<Vec<Date>, CvaSwapEngineError> {
        let ends: Vec<Date> = if let Some(custom) = &self.exposure_dates {
            for w in custom.windows(2) {
                if w[1] <= w[0] {
                    return Err(CvaSwapEngineError::InvalidInput);
                }
            }
            custom
                .iter()
                .copied()
                .filter(|&d| d >= price_date)
                .collect()
        } else {
            match &self.convention {
                CvaSwapletConvention::QuantLibMakeVanillaSwap { .. } => fixed_leg
                    .iter()
                    .map(|p| p.payment_date)
                    .filter(|&d| d >= price_date)
                    .collect(),
                CvaSwapletConvention::ContractualTail => {
                    // Use reset boundaries `fixed_leg[1..].accrual_start` + final `payment_date`
                    // (which equal `fixedPayDates` when payment lag is 0, and stay aligned with
                    // coupon starts when payment lag > 0).
                    let mut v: Vec<Date> = fixed_leg
                        .iter()
                        .skip(1)
                        .map(|p| p.accrual_start)
                        .filter(|&d| d >= price_date)
                        .collect();
                    let last_pay = fixed_leg.last().unwrap().payment_date;
                    if last_pay >= price_date && v.last().copied() != Some(last_pay) {
                        v.push(last_pay);
                    }
                    v
                }
            }
        };
        Ok(ends)
    }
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

fn tail_fixed_periods(fixed: &[FixedCouponPeriod], exercise: Date) -> &[FixedCouponPeriod] {
    let idx = fixed.partition_point(|p| p.accrual_start < exercise);
    &fixed[idx..]
}

fn tail_ibor_coupons(floating: &[IborCoupon], exercise: Date) -> &[IborCoupon] {
    let idx = floating.partition_point(|c| c.accrual_start() < exercise);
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
            npv_date,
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
    npv_date: Date,
    strike: T,
    gearing: T,
    spread: T,
    market: &IndexMarket<'_, F>,
    disc_d: &CashflowDiscount<'_, T, D>,
    gsr: &DatedGsrModel<T>,
    need_investor: bool,
) -> Result<(T, T), CvaSwapEngineError> {
    let disc_f = CashflowDiscount::new(
        market.forward,
        market.curve_clock,
        npv_date.max(market.forward.reference_date()),
    )?;
    let start = fixed_tail[0]
        .accrual_start
        .min(float_tail[0].accrual_start());
    let end = fixed_tail
        .last()
        .unwrap()
        .payment_date
        .max(float_tail.last().unwrap().payment_date());
    if start < exercise || end <= start {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    let t_exp = gsr.time_from_reference(exercise)?;
    let t_start = gsr.time_from_reference(start)?;

    // Check single-curve Jamshidian bond-option equivalence (`JamshidianSwaptionEngine`).
    let unit_gearing =
        (gearing.val() - 1.0).abs() <= 1e-15 && !gearing.has_nonzero_derivative_lanes();
    let zero_spread = spread.val() == 0.0 && !spread.has_nonzero_derivative_lanes();
    let mut telescopes = unit_gearing
        && zero_spread
        && fixed_tail[0].accrual_start == start
        && fixed_tail.last().unwrap().payment_date == end
        && float_tail[0].fixing_value_date() == start;

    let mut cursor = start;
    for c in float_tail {
        if !telescopes {
            break;
        }
        let s = c.fixing_value_date();
        let e = c.fixing_end_date();
        let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
        let ds_f = disc_f.at(s)?;
        let de_f = disc_f.at(e)?;
        let ds_d = disc_d.at(s)?;
        let de_d = disc_d.at(e)?;
        let ratio_diff = ds_f * de_d - ds_d * de_f;
        let same_curve =
            ratio_diff.val().abs() <= 1e-15 && !ratio_diff.has_nonzero_derivative_lanes();
        if s != cursor
            || e != c.payment_date()
            || (c.accrual_fraction() - tau_idx).abs() > 1e-15
            || !same_curve
        {
            telescopes = false;
        }
        cursor = e;
    }
    if cursor != end {
        telescopes = false;
    }

    if telescopes {
        let mut flows = Vec::with_capacity(fixed_tail.len());
        let last_i = fixed_tail.len() - 1;
        let mut all_nonneg = true;
        for (i, f) in fixed_tail.iter().enumerate() {
            let amt = strike * f.fraction + if i == last_i { T::one() } else { T::zero() };
            if !amt.all_lanes_finite() || amt.val() < 0.0 {
                all_nonneg = false;
                break;
            }
            flows.push(HwBondCashflow {
                payment_time: gsr.time_from_reference(f.payment_date)?,
                discount: disc_d.at(f.payment_date)?,
                amount: amt,
            });
        }
        if all_nonneg {
            let start_df = disc_d.at(start)?;
            let ctpty = gsr.forward_coupon_bond_option(
                t_exp,
                t_start,
                start_df,
                &flows,
                T::one(),
                !is_payer,
            )? * notional;
            let inv = if need_investor {
                gsr.forward_coupon_bond_option(
                    t_exp,
                    t_start,
                    start_df,
                    &flows,
                    T::one(),
                    is_payer,
                )? * notional
            } else {
                T::zero()
            };
            return Ok((ctpty, inv));
        }
    }

    // General multi-curve / spreaded / non-telescoping Gaussian 1D Q^{t_exp} valuation.
    let mut payer_terms: Vec<GsrPayerTerm<T>> =
        Vec::with_capacity(fixed_tail.len() + 2 * float_tail.len());
    for f in fixed_tail {
        let tp = gsr.time_from_reference(f.payment_date)?;
        let pv = -strike * (notional * f.fraction) * disc_d.at(f.payment_date)?;
        payer_terms.push((pv, None, tp));
    }
    for c in float_tail {
        let s = c.fixing_value_date();
        let e = c.fixing_end_date();
        let p = c.payment_date();
        let tp = gsr.time_from_reference(p)?;
        let dp = disc_d.at(p)?;
        if spread.val() != 0.0 || spread.has_nonzero_derivative_lanes() {
            payer_terms.push((spread * (notional * c.accrual_fraction()) * dp, None, tp));
        }
        if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
            if s < exercise {
                let adj = c.value(market, 1.0, T::one(), T::zero())?.adjusted_fixing;
                payer_terms.push((
                    gearing * adj * (notional * c.accrual_fraction()) * dp,
                    None,
                    tp,
                ));
            } else {
                let ts = gsr.time_from_reference(s)?;
                let te = gsr.time_from_reference(e)?;
                let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
                if !tau_idx.is_finite() || tau_idx <= 0.0 {
                    return Err(CvaSwapEngineError::InvalidInput);
                }
                let scale = gearing * (notional * c.accrual_fraction() / tau_idx);
                let ratio_f = disc_f.at(s)? / disc_f.at(e)?;
                if p == e {
                    payer_terms.push((scale * ratio_f * dp, None, ts));
                    payer_terms.push((-scale * dp, None, te));
                } else {
                    payer_terms.push((scale * ratio_f * dp, Some((ts, te)), tp));
                    payer_terms.push((-scale * dp, None, tp));
                }
            }
        }
    }

    let ctpty = price_general_gsr_terms(gsr, t_exp, t_start, &payer_terms, is_payer)?;
    let inv = if need_investor {
        price_general_gsr_terms(gsr, t_exp, t_start, &payer_terms, !is_payer)?
    } else {
        T::zero()
    };
    Ok((ctpty, inv))
}

#[allow(clippy::too_many_arguments)]
fn price_ois_tail_pair<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    notional: f64,
    is_payer: bool,
    fixed_tail: &[(Date, f64)],
    overnight_tail: &[&ql_instruments::OvernightCoupon],
    exercise: Date,
    npv_date: Date,
    strike: T,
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

    if let Some(gsr_model) = gsr {
        let disc_f = CashflowDiscount::new(
            market.forward,
            market.curve_clock,
            npv_date.max(market.forward.reference_date()),
        )?;
        let t_exp = gsr_model.time_from_reference(exercise)?;
        let start = overnight_tail[0].accrual_start().max(exercise);
        let t_start = gsr_model.time_from_reference(start)?;
        let mut payer_terms: Vec<GsrPayerTerm<T>> =
            Vec::with_capacity(fixed_tail.len() + 2 * overnight_tail.len());
        for &(pay, unit_amt) in fixed_tail {
            let tp = gsr_model.time_from_reference(pay)?;
            payer_terms.push((-strike * unit_amt * disc_d.at(pay)?, None, tp));
        }
        for c in overnight_tail {
            let resets = c.resets();
            let first = resets.first().ok_or(CvaSwapEngineError::InvalidInput)?;
            let last = resets.last().unwrap();
            let shift_obs =
                c.convention().observation_shift && c.convention().lookback_days.unwrap_or(0) > 0;
            let rate_start = if shift_obs {
                first.observation.value_date
            } else {
                first.interest_start
            };
            let rate_end = if shift_obs {
                last.observation.maturity_date
            } else {
                last.interest_end
            };
            let pay = c.payment_date();
            let tp = gsr_model.time_from_reference(pay)?;
            let dp = disc_d.at(pay)?;
            if spread.val() != 0.0 || spread.has_nonzero_derivative_lanes() {
                payer_terms.push((spread * (notional * c.accrual_fraction()) * dp, None, tp));
            }
            if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
                let tau_comp = c.compounding_fraction()?;
                let scale = gearing * (notional * c.accrual_fraction() / tau_comp);
                let ts = gsr_model.time_from_reference(rate_start.max(exercise))?;
                let te = gsr_model.time_from_reference(rate_end)?;
                let ratio_f = disc_f.at(rate_start)? / disc_f.at(rate_end)?;
                if pay == rate_end && rate_start >= exercise {
                    payer_terms.push((scale * ratio_f * dp, None, ts));
                    payer_terms.push((-scale * dp, None, te));
                } else {
                    payer_terms.push((scale * ratio_f * dp, Some((ts, te)), tp));
                    payer_terms.push((-scale * dp, None, tp));
                }
            }
        }
        let ctpty = price_general_gsr_terms(gsr_model, t_exp, t_start, &payer_terms, is_payer)?;
        let inv = if need_investor {
            price_general_gsr_terms(gsr_model, t_exp, t_start, &payer_terms, !is_payer)?
        } else {
            T::zero()
        };
        return Ok((ctpty, inv));
    }

    let mut fixed_annuity = T::zero();
    for &(pay, unit_amt) in fixed_tail {
        fixed_annuity += disc_d.at(pay)? * unit_amt;
    }
    if !fixed_annuity.all_lanes_finite() || fixed_annuity.val() <= 0.0 {
        return Err(CvaSwapEngineError::Numerical);
    }

    let mut float_base = T::zero();
    let mut spread_annuity = T::zero();
    for c in overnight_tail {
        let dp = disc_d.at(c.payment_date())?;
        if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
            let cv = c.value(market, notional, gearing, T::zero())?;
            float_base += cv.amount * dp;
        }
        spread_annuity += dp * (notional * c.accrual_fraction());
    }

    let forward = float_base / fixed_annuity;
    let spread_corr = spread * (spread_annuity / fixed_annuity);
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

type GsrPayerTerm<T> = (T, Option<(f64, f64)>, f64);

fn price_general_gsr_terms<T: Real>(
    model: &DatedGsrModel<T>,
    t_exp: f64,
    t_start: f64,
    payer_terms: &[GsrPayerTerm<T>],
    payer: bool,
) -> Result<T, CvaSwapEngineError> {
    let y_e = model.state_variance(t_exp);
    let sign = if payer { 1.0 } else { -1.0 };
    let sd = if y_e.val() <= 0.0 {
        T::zero()
    } else {
        y_e.sqrt()
    };

    #[derive(Clone, Copy)]
    struct ExpTerm<U: Real> {
        w: U,
        alpha: U,
    }
    let mut pieces = Vec::with_capacity(payer_terms.len());
    let mut net = CashSum::new(T::zero());
    for &(pv, ratio_times, tp) in payer_terms {
        let gp = model.g_factor(t_exp, tp);
        let (g_load, convexity) = if let Some((ts, t_end)) = ratio_times {
            let gs = model.g_factor(t_exp, ts);
            let ge = model.g_factor(t_exp, t_end);
            let gl = gs - ge + gp;
            let g2 = gs * gs - ge * ge + gp * gp;
            (gl, (gl * gl - g2) * y_e * 0.5)
        } else {
            (gp, T::zero())
        };
        let w = pv * sign * convexity.exp();
        let alpha = g_load * sd;
        net.add(w);
        pieces.push(ExpTerm { w, alpha });
    }
    let diff = net.value();
    if sd.val() <= 0.0 || pieces.iter().all(|p| p.alpha.val() == 0.0) {
        return Ok(diff.max_val(T::zero()));
    }

    let alpha0 = model.g_factor(t_exp, t_start) * sd;
    let eval_u = |z: f64| -> f64 {
        let mut val = 0.0;
        for p in &pieces {
            let da = p.alpha.val() - alpha0.val();
            let arg = -da * z - 0.5 * (p.alpha.val().powi(2) - alpha0.val().powi(2));
            val += p.w.val() * arg.clamp(-700.0, 700.0).exp();
        }
        val
    };

    let mut crossings = Vec::new();
    let n_scan = 64;
    let mut prev_z = -12.0;
    let mut prev_v = eval_u(prev_z);
    for k in 1..=n_scan {
        let z = -12.0 + 24.0 * (k as f64) / (n_scan as f64);
        let v = eval_u(z);
        if ((prev_v <= 0.0 && v >= 0.0) || (prev_v >= 0.0 && v <= 0.0)) && prev_v != v {
            crossings.push((prev_z, z, prev_v));
        }
        prev_z = z;
        prev_v = v;
    }

    if crossings.is_empty() {
        return if eval_u(0.0) > 0.0 {
            Ok(diff.max_val(T::zero()))
        } else {
            Ok(T::zero())
        };
    }

    if crossings.len() == 1 {
        let (a, b, fa) = crossings[0];
        let upper_tail = fa < 0.0;
        let root =
            brent_solve(eval_u, a, b, 1e-14, 200).map_err(|_| CvaSwapEngineError::Numerical)?;
        let mut slope = T::zero();
        let mut curv = 0.0;
        for p in &pieces {
            let da = p.alpha - alpha0;
            let arg = -da * root - (p.alpha * p.alpha - alpha0 * alpha0) * 0.5;
            let term = p.w * arg.exp();
            slope -= term * da;
            curv += term.val() * da.val().powi(2);
        }
        let z_star = try_ift_lift_1d(
            root,
            |z| {
                pieces.iter().fold(T::zero(), |acc, p| {
                    let da = p.alpha - alpha0;
                    let arg = -da * z - (p.alpha * p.alpha - alpha0 * alpha0) * 0.5;
                    acc + p.w * arg.exp()
                })
            },
            slope,
            curv,
        )
        .map_err(|_| CvaSwapEngineError::Numerical)?;

        let mut total = T::zero();
        for p in &pieces {
            let prob = if upper_tail {
                (-z_star - p.alpha).norm_cdf()
            } else {
                (z_star + p.alpha).norm_cdf()
            };
            total += p.w * prob;
        }
        return Ok(total.max_val(T::zero()));
    }

    // Fallback composite Simpson quadrature on [-10, 10] when multiple crossings exist.
    let n_quad = 200usize;
    let z_lo = -10.0;
    let z_hi = 10.0;
    let dz = (z_hi - z_lo) / (n_quad as f64);
    let inv_sqrt_2pi = std::f64::consts::TAU.sqrt().recip();
    let mut sum = T::zero();
    for i in 0..=n_quad {
        let z = z_lo + (i as f64) * dz;
        let weight = if i == 0 || i == n_quad {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let phi = inv_sqrt_2pi * (-0.5 * z * z).exp();
        let mut v_z = T::zero();
        for p in &pieces {
            v_z += p.w * (-p.alpha * z - p.alpha * p.alpha * 0.5).exp();
        }
        sum += v_z.max_val(T::zero()) * (phi * weight * dz / 3.0);
    }
    Ok(sum)
}

#[allow(clippy::too_many_arguments)]
fn finalize_cva_result<
    T: Real,
    Cc: DefaultProbabilityTermStructure<T> + ?Sized,
    Ci: DefaultProbabilityTermStructure<T> + ?Sized,
>(
    is_payer: bool,
    base_swap_npv: T,
    base_fixed_leg_npv: T,
    base_floating_leg_npv: T,
    base_fixed_annuity: T,
    base_fair_rate: T,
    cum_ctpty_exposure: T,
    cum_investor_exposure: T,
    counterparty: &CvaCreditLeg<'_, T, Cc>,
    investor: Option<&CvaCreditLeg<'_, T, Ci>>,
    buckets: Vec<CvaSwapBucket<T>>,
) -> Result<CounterpartyAdjSwapResult<T>, CvaSwapEngineError> {
    let cva = (T::one() - counterparty.recovery_rate) * counterparty.wwr_scale * cum_ctpty_exposure;
    let dva = match investor {
        Some(inv) => (T::one() - inv.recovery_rate) * inv.wwr_scale * cum_investor_exposure,
        None => T::zero(),
    };
    let bcva = cva - dva;
    let npv = base_swap_npv - bcva;
    let sign = if is_payer { 1.0 } else { -1.0 };
    let fair_rate = base_fair_rate + (-bcva * sign) / base_fixed_annuity;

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

fn infer_ois_notional<T: Real, F: YieldTermStructure<T> + ?Sized>(
    swap: &DatedOisSwap,
    market: &OvernightMarket<'_, F>,
    fixed_periods: &[FixedCouponPeriod],
) -> Result<f64, CvaSwapEngineError> {
    let flat_unit = ql_curves::FlatForwardCurve::new(market.as_of, T::zero());
    let mut include_today = false;
    let mut sum_frac: f64 = fixed_periods
        .iter()
        .filter(|p| p.payment_date > market.as_of)
        .map(|p| p.fraction)
        .sum();
    if sum_frac <= 0.0 {
        include_today = true;
        sum_frac = fixed_periods
            .iter()
            .filter(|p| p.payment_date >= market.as_of)
            .map(|p| p.fraction)
            .sum();
    }
    if sum_frac <= 0.0 {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    let val = swap.price(
        market,
        &flat_unit,
        &DayCounter::Act365Fixed,
        SwapValuationDates {
            settlement: market.as_of,
            npv_date: market.as_of,
            include_settlement_payments: include_today,
        },
        T::one(),
        T::zero(),
        T::zero(),
    )?;
    if !val.fixed_annuity.val().is_finite() || val.fixed_annuity.val() <= 0.0 {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    Ok(val.fixed_annuity.val() / sum_frac)
}

fn infer_ois_notional_from_overnight<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    swap: &DatedOisSwap,
    market: &OvernightMarket<'_, F>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
) -> Result<f64, CvaSwapEngineError> {
    // Evaluate with `gearing = 0, spread = 1`: for external-spread OIS, `overnight_leg_npv = sign * N * sum DF * alpha`.
    let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
    let sum_unit_on: f64 = swap
        .overnight_leg()
        .iter()
        .filter(|c| {
            dates.entitled(c.payment_date())
                && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
        })
        .map(|c| {
            disc.at(c.payment_date())
                .map(|df| df.val() * c.accrual_fraction())
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum();
    if sum_unit_on <= 0.0 {
        return Err(CvaSwapEngineError::InvalidInput);
    }
    let val_g1 = swap.price(
        market,
        discount,
        discount_clock,
        dates,
        T::zero(),
        T::one(),
        T::zero(),
    )?;
    let sum_unit_g1: f64 = swap
        .overnight_leg()
        .iter()
        .filter(|c| {
            dates.entitled(c.payment_date())
                && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
        })
        .map(|c| {
            let cv = c.value(market, 1.0, T::one(), T::zero())?;
            let df = disc.at(c.payment_date())?;
            Ok::<f64, CvaSwapEngineError>(cv.amount.val() * df.val())
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum();
    if sum_unit_g1.abs() > 1e-14 {
        return Ok((val_g1.overnight_leg_npv.val() / sum_unit_g1).abs());
    }
    let val_sp1 = swap.price(
        market,
        discount,
        discount_clock,
        dates,
        T::zero(),
        T::zero(),
        T::one(),
    )?;
    Ok((val_sp1.overnight_leg_npv.val() / sum_unit_on).abs())
}

/// Recover `(None, payment_date, notional * fraction)` for every fixed-leg payment on `swap`
/// in $O(K \log D)$ evaluations via binary search on undiscounted entitlement jumps.
fn recover_ois_unit_fixed_flows<T: Real, F: YieldTermStructure<T> + ?Sized>(
    swap: &DatedOisSwap,
    market: &OvernightMarket<'_, F>,
) -> Result<Vec<(Option<Date>, Date, f64)>, CvaSwapEngineError> {
    let origin = market.as_of;
    let last = swap.latest_relevant_date();
    if last < origin {
        return Ok(Vec::new());
    }
    let flat_unit = ql_curves::FlatForwardCurve::new(origin, T::zero());
    let clk = DayCounter::Act365Fixed;
    let rem_at = |d: Date, incl: bool| -> Result<f64, CvaSwapEngineError> {
        let v = swap.price(
            market,
            &flat_unit,
            &clk,
            SwapValuationDates {
                settlement: d,
                npv_date: origin,
                include_settlement_payments: incl,
            },
            T::zero(),
            T::zero(),
            T::zero(),
        )?;
        Ok(v.fixed_annuity.val())
    };

    let mut out = Vec::new();
    let mut lo_days = origin.days();
    let hi_max = last.days();
    let mut cur_rem = rem_at(origin, true)?;

    while cur_rem > 1e-12 && lo_days <= hi_max {
        // Find earliest date `d >= lo_days` where `rem_at(d, false) < cur_rem` (meaning `d` has a payment!).
        let mut a = lo_days;
        let mut b = hi_max;
        while a < b {
            let mid = a + (b - a) / 2;
            let r_after = rem_at(Date::from_days(mid), false)?;
            if (cur_rem - r_after) > 1e-12 {
                b = mid;
            } else {
                a = mid + 1;
            }
        }
        let pay_date = Date::from_days(a);
        let r_after = rem_at(pay_date, false)?;
        let jump = cur_rem - r_after;
        if jump <= 1e-12 {
            break;
        }
        out.push((None, pay_date, jump));
        cur_rem = r_after;
        lo_days = a.saturating_add(1);
    }
    Ok(out)
}
