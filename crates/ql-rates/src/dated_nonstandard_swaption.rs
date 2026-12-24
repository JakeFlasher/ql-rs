//! Nonstandard, float-float, and Hagan irregular swaptions under [`DatedGsrModel`]:
//! - [`DatedNonstandardSwap`] & [`DatedNonstandardSwaption`] (`Gaussian1dNonstandardSwaptionEngine`)
//! - [`generate_calibrating_swaption_basket`] (`BasketGeneratingEngine`: `Naive` and `MaturityStrikeByDeltaGamma`)
//! - [`DatedFloatFloatSwap`] & [`DatedFloatFloatSwaption`] (`Gaussian1dFloatFloatSwaptionEngine`)
//! - [`price_hagan_irregular_swaption`] (`HaganIrregularSwaptionEngine`)

pub mod float_float;
pub mod grid;
pub mod hagan_irregular;

pub use float_float::*;
pub use grid::*;
pub use hagan_irregular::*;

use crate::{
    DatedGsrError, DatedGsrModel, DatedSwapIndex, DatedSwaptionError, GsrSwaptionHelper,
    HwExerciseRight, SwaptionVolQuery, SwaptionVolQuote,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, RateIndexError, SwapValuationDates,
    YieldTermStructure, forecast_log_growth,
};
use ql_instruments::{
    DatedIborError, DatedIborSwap, IborCoupon, IborCouponConvention, IborCouponError, IndexMarket,
    SwapPayment, SwapType,
};
use ql_time::{Date, DayCounter, Period, Schedule, TimeError};
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DatedNonstandardSwaptionError {
    #[error("invalid nonstandard/float-float swap, exercise schedule, or basket terms")]
    InvalidTerms,
    #[error("invalid or nonmonotone model/discount date or clock")]
    InvalidClock,
    #[error("invalid Gaussian 1D state grid configuration")]
    InvalidGrid,
    #[error("fixing {0} is unknown at valuation and precedes notice {1}")]
    UnresolvedBeforeNotice(Date, Date),
    #[error("calibrating basket optimization failed to identify standard swaption parameters")]
    BasketCalibrationFailed,
    #[error("nonfinite swaption or swap value")]
    InvalidValue,
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    SwapIndex(#[from] crate::SwapIndexError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Swap(#[from] DatedIborError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Gsr(#[from] DatedGsrError),
    #[error(transparent)]
    Swaption(#[from] DatedSwaptionError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GsrProbabilityMode {
    None,
    /// Risk-neutral $T^*$-forward exercise probabilities.
    Naive,
    /// Present-value digital exercise indicators ($1 / (P(0, t_e) N(t_e, z))$).
    Digital,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExerciseRebate<T: Real = f64> {
    pub amount: T,
    pub payment_date: Date,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonstandardFixedFlow<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub accrual_fraction: f64,
    pub notional: f64,
    pub fixed_rate: T,
    /// `Some(amount)` when this entry represents a principal redemption flow.
    pub redemption: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NonstandardFloatingFlow<T: Real = f64> {
    pub coupon: IborCoupon,
    pub notional: f64,
    pub gearing: T,
    pub spread: T,
    /// `Some(amount)` when this entry represents a principal redemption flow.
    pub redemption: Option<f64>,
}

/// Dated fixed-vs-IBOR swap with period-dependent step-up/amortizing notionals, step-up fixed
/// rates, per-coupon gearings and spreads, and optional intermediate/final capital exchanges.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedNonstandardSwap<T: Real = f64> {
    side: SwapType,
    index: Arc<RateIndex>,
    fixed_leg: Vec<NonstandardFixedFlow<T>>,
    floating_leg: Vec<NonstandardFloatingFlow<T>>,
}

#[derive(Clone, Copy, Debug)]
pub struct NonstandardSwapScheduleTerms<'a, T: Real = f64> {
    pub side: SwapType,
    pub fixed_notionals: &'a [f64],
    pub fixed_rates: &'a [T],
    pub fixed_clock: &'a DayCounter,
    pub fixed_payment: SwapPayment<'a>,
    pub floating_notionals: &'a [f64],
    pub gearings: &'a [T],
    pub spreads: &'a [T],
    pub float_clock: &'a DayCounter,
    pub float_payment: SwapPayment<'a>,
    pub coupon_convention: IborCouponConvention,
    pub intermediate_capital_exchange: bool,
    pub final_capital_exchange: bool,
}

impl<T: Real> DatedNonstandardSwap<T> {
    pub fn new(
        side: SwapType,
        index: Arc<RateIndex>,
        fixed_leg: Vec<NonstandardFixedFlow<T>>,
        floating_leg: Vec<NonstandardFloatingFlow<T>>,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        if index.is_overnight() || fixed_leg.is_empty() || floating_leg.is_empty() {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        for f in &fixed_leg {
            if f.accrual_start > f.payment_date
                || !f.notional.is_finite()
                || !f.accrual_fraction.is_finite()
                || f.accrual_fraction < 0.0
                || !f.fixed_rate.all_lanes_finite()
                || f.redemption.is_some_and(|r| !r.is_finite())
            {
                return Err(DatedNonstandardSwaptionError::InvalidTerms);
            }
        }
        for c in &floating_leg {
            if *c.coupon.index() != *index
                || !c.notional.is_finite()
                || !c.gearing.all_lanes_finite()
                || !c.spread.all_lanes_finite()
                || c.redemption.is_some_and(|r| !r.is_finite())
            {
                return Err(DatedNonstandardSwaptionError::InvalidTerms);
            }
        }
        Ok(Self {
            side,
            index,
            fixed_leg,
            floating_leg,
        })
    }

    /// Build a `DatedNonstandardSwap` from fixed and floating schedules and per-period vectors,
    /// matching QuantLib `NonstandardSwap`.
    pub fn from_schedules(
        fixed_schedule: &Schedule,
        floating_schedule: &Schedule,
        index: Arc<RateIndex>,
        terms: NonstandardSwapScheduleTerms<'_, T>,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        let fd = &fixed_schedule.dates;
        let ld = &floating_schedule.dates;
        if fd.len() < 2 || ld.len() < 2 || index.is_overnight() {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        let n_fix = fd.len() - 1;
        let n_flt = ld.len() - 1;
        if terms.fixed_notionals.len() != n_fix
            || terms.fixed_rates.len() != n_fix
            || terms.floating_notionals.len() != n_flt
            || (terms.gearings.len() != 1 && terms.gearings.len() != n_flt)
            || (terms.spreads.len() != 1 && terms.spreads.len() != n_flt)
        {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }

        let mut fixed_leg = Vec::with_capacity(n_fix + 2);
        for i in 0..n_fix {
            let s = fd[i];
            let e = fd[i + 1];
            let tau = terms.fixed_clock.year_fraction(s, e, Some(s), Some(e));
            if s >= e || !tau.is_finite() || tau <= 0.0 || !terms.fixed_notionals[i].is_finite() {
                return Err(DatedNonstandardSwaptionError::InvalidTerms);
            }
            let pay = terms.fixed_payment.pay(e)?;
            fixed_leg.push(NonstandardFixedFlow {
                accrual_start: s,
                accrual_end: e,
                payment_date: pay,
                accrual_fraction: tau,
                notional: terms.fixed_notionals[i],
                fixed_rate: terms.fixed_rates[i],
                redemption: None,
            });
            if terms.intermediate_capital_exchange && i + 1 < n_fix {
                let cap = terms.fixed_notionals[i] - terms.fixed_notionals[i + 1];
                if cap.abs() > 0.0 {
                    fixed_leg.push(NonstandardFixedFlow {
                        accrual_start: s,
                        accrual_end: e,
                        payment_date: pay,
                        accrual_fraction: 0.0,
                        notional: terms.fixed_notionals[i],
                        fixed_rate: T::zero(),
                        redemption: Some(cap),
                    });
                }
            }
        }
        if terms.final_capital_exchange {
            let last = *fixed_leg.last().unwrap();
            let last_nom = *terms.fixed_notionals.last().unwrap();
            fixed_leg.push(NonstandardFixedFlow {
                accrual_start: last.accrual_start,
                accrual_end: last.accrual_end,
                payment_date: last.payment_date,
                accrual_fraction: 0.0,
                notional: last_nom,
                fixed_rate: T::zero(),
                redemption: Some(last_nom),
            });
        }

        let mut floating_leg = Vec::with_capacity(n_flt + 2);
        for i in 0..n_flt {
            let s = ld[i];
            let e = ld[i + 1];
            let pay = terms.float_payment.pay(e)?;
            let coupon = IborCoupon::resolve(
                index.clone(),
                s,
                e,
                pay,
                terms.float_clock.clone(),
                Some((s, e)),
                terms.coupon_convention,
            )?;
            let g = if terms.gearings.len() == 1 {
                terms.gearings[0]
            } else {
                terms.gearings[i]
            };
            let sp = if terms.spreads.len() == 1 {
                terms.spreads[0]
            } else {
                terms.spreads[i]
            };
            floating_leg.push(NonstandardFloatingFlow {
                coupon: coupon.clone(),
                notional: terms.floating_notionals[i],
                gearing: g,
                spread: sp,
                redemption: None,
            });
            if terms.intermediate_capital_exchange && i + 1 < n_flt {
                let cap = terms.floating_notionals[i] - terms.floating_notionals[i + 1];
                if cap.abs() > 0.0 {
                    floating_leg.push(NonstandardFloatingFlow {
                        coupon,
                        notional: terms.floating_notionals[i],
                        gearing: T::one(),
                        spread: T::zero(),
                        redemption: Some(cap),
                    });
                }
            }
        }
        if terms.final_capital_exchange {
            let last = floating_leg.last().unwrap().clone();
            let last_nom = *terms.floating_notionals.last().unwrap();
            floating_leg.push(NonstandardFloatingFlow {
                coupon: last.coupon,
                notional: last_nom,
                gearing: T::one(),
                spread: T::zero(),
                redemption: Some(last_nom),
            });
        }

        Self::new(terms.side, index, fixed_leg, floating_leg)
    }

    /// Lift a standard constant-notional [`DatedIborSwap`] into a `DatedNonstandardSwap`.
    pub fn from_vanilla(
        swap: &DatedIborSwap,
        fixed_rate: T,
        gearing: T,
        spread: T,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        let nom = swap.notional();
        let fixed_leg = swap
            .fixed_leg()
            .iter()
            .map(|p| NonstandardFixedFlow {
                accrual_start: p.accrual_start,
                accrual_end: p.accrual_end,
                payment_date: p.payment_date,
                accrual_fraction: p.fraction,
                notional: nom,
                fixed_rate,
                redemption: None,
            })
            .collect();
        let floating_leg = swap
            .floating_leg()
            .iter()
            .map(|c| NonstandardFloatingFlow {
                coupon: c.clone(),
                notional: nom,
                gearing,
                spread,
                redemption: None,
            })
            .collect();
        let index = Arc::new(
            swap.floating_leg()
                .first()
                .ok_or(DatedNonstandardSwaptionError::InvalidTerms)?
                .index()
                .clone(),
        );
        Self::new(swap.side(), index, fixed_leg, floating_leg)
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn index(&self) -> &Arc<RateIndex> {
        &self.index
    }
    pub fn fixed_leg(&self) -> &[NonstandardFixedFlow<T>] {
        &self.fixed_leg
    }
    pub fn floating_leg(&self) -> &[NonstandardFloatingFlow<T>] {
        &self.floating_leg
    }
    pub fn last_payment_date(&self) -> Date {
        let f_last = self.fixed_leg.last().unwrap().payment_date;
        let l_last = self.floating_leg.last().unwrap().coupon.payment_date();
        f_last.max(l_last)
    }

    /// Deterministic discounting NPV `(net_npv, fixed_leg_npv, floating_leg_npv)`.
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<(T, T, T), DatedNonstandardSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_inner(market, discount, discount_clock, dates)
        })
    }

    fn price_inner<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<(T, T, T), DatedNonstandardSwaptionError> {
        if !dates.valid(market.as_of, discount.reference_date()) {
            return Err(DatedNonstandardSwaptionError::InvalidClock);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        let mut fxd = T::zero();
        for f in &self.fixed_leg {
            if !dates.entitled(f.payment_date) {
                continue;
            }
            let amt = match f.redemption {
                Some(r) => T::from_f64(r),
                None => f.fixed_rate * (f.notional * f.accrual_fraction),
            };
            fxd += amt * disc.at(f.payment_date)?;
        }
        let mut flt = T::zero();
        for c in &self.floating_leg {
            let pay = c.coupon.payment_date();
            if !dates.entitled(pay)
                || c.coupon
                    .ex_coupon_date()
                    .is_some_and(|ex| ex <= dates.settlement)
            {
                continue;
            }
            let amt = match c.redemption {
                Some(r) => T::from_f64(r),
                None => {
                    c.coupon
                        .value(market, c.notional, c.gearing, c.spread)?
                        .amount
                }
            };
            flt += amt * disc.at(pay)?;
        }
        let net = if self.side == SwapType::Payer {
            flt - fxd
        } else {
            fxd - flt
        };
        Ok((net, fxd, flt))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedNonstandardSwaptionValue<T: Real = f64> {
    pub npv: T,
    pub probabilities: Option<Vec<T>>,
}

/// Physical Bermudan or European swaption on a [`DatedNonstandardSwap`] (`Gaussian1dNonstandardSwaptionEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedNonstandardSwaption<T: Real = f64> {
    swap: DatedNonstandardSwap<T>,
    rights: Vec<HwExerciseRight>,
    rebates: Option<Vec<ExerciseRebate<T>>>,
    oas: Option<T>,
    probabilities: GsrProbabilityMode,
    include_todays_exercise: bool,
    payment_delay_convexity: bool,
}

impl<T: Real> DatedNonstandardSwaption<T> {
    pub fn new(
        swap: DatedNonstandardSwap<T>,
        rights: Vec<HwExerciseRight>,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        if rights.is_empty()
            || rights.iter().any(|r| r.notice > r.effective)
            || rights
                .windows(2)
                .any(|w| w[0].notice >= w[1].notice || w[0].effective > w[1].effective)
        {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        Ok(Self {
            swap,
            rights,
            rebates: None,
            oas: None,
            probabilities: GsrProbabilityMode::None,
            include_todays_exercise: false,
            payment_delay_convexity: false,
        })
    }

    /// Convenience constructor from exercise dates (`notice = effective = d`, matching QuantLib `NonstandardSwaption`).
    pub fn from_exercise_dates(
        swap: DatedNonstandardSwap<T>,
        exercise_dates: Vec<Date>,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        let rights = exercise_dates
            .into_iter()
            .map(|d| HwExerciseRight {
                notice: d,
                effective: d,
            })
            .collect();
        Self::new(swap, rights)
    }

    pub fn with_rebates(
        mut self,
        rebates: Vec<ExerciseRebate<T>>,
    ) -> Result<Self, DatedNonstandardSwaptionError> {
        if rebates.len() != self.rights.len()
            || rebates
                .iter()
                .zip(&self.rights)
                .any(|(r, ex)| !r.amount.all_lanes_finite() || r.payment_date < ex.notice)
        {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        self.rebates = Some(rebates);
        Ok(self)
    }

    pub fn with_oas(mut self, oas: T) -> Result<Self, DatedNonstandardSwaptionError> {
        if !oas.all_lanes_finite() {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        self.oas = Some(oas);
        Ok(self)
    }

    pub fn with_probabilities(mut self, probabilities: GsrProbabilityMode) -> Self {
        self.probabilities = probabilities;
        self
    }

    /// Include same-day exercise right when `notice == as_of` (matching `DatedBermudanSwaption` when `true`,
    /// or QuantLib `Gaussian1dNonstandardSwaptionEngine` when `false`).
    pub fn with_include_todays_exercise(mut self, include: bool) -> Self {
        self.include_todays_exercise = include;
        self
    }

    /// Enable post-notice payment-delay convexity adjustment between `notice` and `fixing` when
    /// `payment_date != fixing_end_date` (matching `DatedBermudanSwaption`). Has zero effect on
    /// standard swaps where `payment_date == fixing_end_date`.
    pub fn with_payment_delay_convexity(mut self, enabled: bool) -> Self {
        self.payment_delay_convexity = enabled;
        self
    }

    pub fn swap(&self) -> &DatedNonstandardSwap<T> {
        &self.swap
    }
    pub fn rights(&self) -> &[HwExerciseRight] {
        &self.rights
    }
    pub fn rebates(&self) -> Option<&[ExerciseRebate<T>]> {
        self.rebates.as_deref()
    }
    pub fn oas(&self) -> Option<T> {
        self.oas
    }

    /// Conditional underlying swap NPV (in currency units at `right.notice`, NOT divided by numeraire)
    /// at standardized state `z` under `model`, matching `Gaussian1dNonstandardSwaptionEngine::underlyingNpv`.
    pub fn underlying_npv_at<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        right: HwExerciseRight,
        z: T,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, DatedNonstandardSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.underlying_npv_at_inner(right, z, model, market, discount, discount_clock)
        })
    }

    fn underlying_npv_at_inner<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        right: HwExerciseRight,
        z: T,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, DatedNonstandardSwaptionError> {
        let origin = model.reference_date();
        let expiry = right.notice;
        let t_exp = model.time_from_reference(expiry)?;
        let disc = CashflowDiscount::new(discount, discount_clock, origin)?;
        let p0_exp = disc.at(expiry)?;
        let y_exp = model.state_variance(t_exp);

        let mut fxd_npv = T::zero();
        for f in self
            .swap
            .fixed_leg
            .iter()
            .filter(|f| f.accrual_start >= right.effective && f.payment_date > right.effective)
        {
            let amt = match f.redemption {
                Some(r) => T::from_f64(r),
                None => f.fixed_rate * (f.notional * f.accrual_fraction),
            };
            let t_pay = model.time_from_reference(f.payment_date)?;
            let zb = model.zerobond_standardized(p0_exp, disc.at(f.payment_date)?, t_exp, t_pay, z);
            let z_df = match self.oas {
                Some(oas) => {
                    let dt = model
                        .model_clock()
                        .year_fraction(expiry, f.payment_date, None, None);
                    (-oas * dt).exp()
                }
                None => T::one(),
            };
            fxd_npv += amt * zb * z_df;
        }

        let mut flt_npv = T::zero();
        for c in self.swap.floating_leg.iter().filter(|c| {
            c.coupon.accrual_start() >= right.effective
                && c.coupon.payment_date() > right.effective
                && c.coupon
                    .ex_coupon_date()
                    .is_none_or(|ex| ex > right.effective)
        }) {
            let pay = c.coupon.payment_date();
            let t_pay = model.time_from_reference(pay)?;
            let zb_pay = model.zerobond_standardized(p0_exp, disc.at(pay)?, t_exp, t_pay, z);
            let z_df = match self.oas {
                Some(oas) => {
                    let dt = model.model_clock().year_fraction(expiry, pay, None, None);
                    (-oas * dt).exp()
                }
                None => T::one(),
            };
            let amt = if let Some(r) = c.redemption {
                T::from_f64(r)
            } else {
                let scale = c.notional * c.coupon.accrual_fraction();
                let mut base = c.spread * scale;
                if c.gearing.val() != 0.0 || c.gearing.has_nonzero_derivative_lanes() {
                    let fix = c.coupon.fixing_date();
                    if let Some(hist) = c.coupon.index().historical_fixing(
                        fix,
                        market.as_of,
                        market.policy,
                        market.history,
                    )? {
                        base += (c.gearing * hist) * scale;
                    } else {
                        if fix < expiry && (!model.is_deterministic() || fix < market.as_of) {
                            return Err(DatedNonstandardSwaptionError::UnresolvedBeforeNotice(
                                fix, expiry,
                            ));
                        }
                        let s = c.coupon.fixing_value_date();
                        let e = c.coupon.fixing_end_date();
                        let tau_idx = c
                            .coupon
                            .index()
                            .day_counter()
                            .year_fraction(s, e, None, None);
                        if !tau_idx.is_finite() || tau_idx <= 0.0 {
                            return Err(DatedNonstandardSwaptionError::InvalidTerms);
                        }
                        let mut log_g =
                            forecast_log_growth(s, e, market.forward, market.curve_clock)?;
                        if self.payment_delay_convexity && pay != e && !model.is_deterministic() {
                            let t_fix = model.time_from_reference(fix)?;
                            if t_fix > t_exp {
                                let ts = model.time_from_reference(s)?;
                                let te = model.time_from_reference(e)?;
                                let gf_e = model.g_factor(t_fix, te);
                                let v_step = model.conditional_variance(t_exp, t_fix);
                                log_g += v_step
                                    * (model.g_factor(t_fix, ts) - gf_e)
                                    * (model.g_factor(t_fix, t_pay) - gf_e);
                            }
                        }
                        let mult = c.gearing * (scale / tau_idx);
                        if t_exp <= 0.0 || y_exp.val() <= 0.0 {
                            base += mult * log_g.exp_m1();
                        } else {
                            let ts = model.time_from_reference(s)?;
                            let te = model.time_from_reference(e)?;
                            let gs = model.g_factor(t_exp, ts);
                            let ge = model.g_factor(t_exp, te);
                            let g_star = model.g_factor(t_exp, model.forward_measure_time());
                            let dg = ge - gs;
                            let exp_arg = log_g
                                + dg * y_exp.sqrt() * z
                                + (-dg * g_star + (ge * ge - gs * gs) * 0.5) * y_exp;
                            base += mult * exp_arg.exp_m1();
                        }
                    }
                }
                base
            };
            flt_npv += amt * zb_pay * z_df;
        }

        Ok(if self.swap.side == SwapType::Payer {
            flt_npv - fxd_npv
        } else {
            fxd_npv - flt_npv
        })
    }

    /// Value the Bermudan/European nonstandard swaption with optional exercise probabilities.
    pub fn price_with_details<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        grid: GsrSwaptionGrid,
    ) -> Result<DatedNonstandardSwaptionValue<T>, DatedNonstandardSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_with_details_inner(model, market, discount, discount_clock, grid)
        })
    }

    fn price_with_details_inner<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        grid: GsrSwaptionGrid,
    ) -> Result<DatedNonstandardSwaptionValue<T>, DatedNonstandardSwaptionError> {
        if !grid.valid() || model.has_zero_vol_with_nonzero_derivatives() {
            return Err(DatedNonstandardSwaptionError::InvalidGrid);
        }
        let origin = model.reference_date();
        if origin != market.as_of || discount.reference_date() != origin {
            return Err(DatedNonstandardSwaptionError::InvalidClock);
        }

        let min_idx_alive = if self.include_todays_exercise {
            self.rights.partition_point(|r| r.notice < origin)
        } else {
            self.rights.partition_point(|r| r.notice <= origin)
        };
        if min_idx_alive >= self.rights.len() {
            return Ok(DatedNonstandardSwaptionValue {
                npv: T::zero(),
                probabilities: None,
            });
        }

        let disc = CashflowDiscount::new(discount, discount_clock, origin)?;
        let raw_p0_star = discount.discount_factor(model.forward_measure_time());
        let p0_t_star = if raw_p0_star.all_lanes_finite() && raw_p0_star.val() > 0.0 {
            raw_p0_star
        } else {
            T::one()
        };

        if model.is_deterministic() {
            let mut best = T::zero();
            for j in min_idx_alive..self.rights.len() {
                let r = self.rights[j];
                let t_exp = model.time_from_reference(r.notice)?;
                let mut ex_val =
                    self.underlying_npv_at(r, T::zero(), model, market, discount, discount_clock)?;
                if let Some(rebs) = &self.rebates {
                    let reb = rebs[j];
                    let z_df = match self.oas {
                        Some(oas) => {
                            let dt = model.model_clock().year_fraction(
                                r.notice,
                                reb.payment_date,
                                None,
                                None,
                            );
                            (-oas * dt).exp()
                        }
                        None => T::one(),
                    };
                    ex_val += reb.amount * (disc.at(reb.payment_date)? / disc.at(r.notice)?) * z_df;
                }
                let num = model.numeraire(disc.at(r.notice)?, p0_t_star, t_exp, T::zero());
                best = best.max_val((ex_val / num).max_val(T::zero()));
            }
            let npv = best * p0_t_star;
            return (npv.all_lanes_finite() && npv.val() >= 0.0)
                .then_some(DatedNonstandardSwaptionValue {
                    npv,
                    probabilities: None,
                })
                .ok_or(DatedNonstandardSwaptionError::InvalidValue);
        }

        let is_call = self.swap.side == SwapType::Payer;
        let n_pts = grid.total_points();
        let step = 2.0 * grid.std_devs / (n_pts - 1) as f64;
        let z_nodes = grid.z_nodes();
        let gh_storage = match grid.integration {
            GsrGridIntegration::GaussHermite { order } => Some(
                ql_math::probabilist_gauss_hermite(order)
                    .map_err(|_| DatedNonstandardSwaptionError::InvalidValue)?,
            ),
            _ => None,
        };
        let gh_ref = gh_storage.as_ref().map(|r| (r.nodes(), r.weights()));

        let no_ex = self.rights.len() - min_idx_alive;
        let want_probs = self.probabilities != GsrProbabilityMode::None;

        let mut npv1 = vec![T::zero(); n_pts];
        let mut npvp1: Vec<Vec<T>> = if want_probs {
            vec![vec![T::zero(); n_pts]; no_ex + 1]
        } else {
            Vec::new()
        };

        let mut expiry1_time: Option<f64> = None;
        let mut idx: isize = self.rights.len() as isize - 1;
        let stop_idx = min_idx_alive as isize - 1;

        while idx >= stop_idx {
            let on_origin_step = idx == stop_idx;
            let expiry0 = if on_origin_step {
                origin
            } else {
                self.rights[idx as usize].notice
            };
            let expiry0_time = model.time_from_reference(expiry0)?;

            // When include_todays_exercise is true and rights[min_idx_alive].notice == origin,
            // avoid double-visiting t = 0 on the synthetic origin step!
            if on_origin_step && expiry1_time == Some(0.0) {
                break;
            }

            let need_spline = !matches!(grid.integration, GsrGridIntegration::PiecewiseLinear);
            let spline0 = if expiry1_time.is_some() && need_spline {
                Some(UniformLagrangeSpline::fit(-grid.std_devs, step, &npv1))
            } else {
                None
            };
            let prob_splines: Vec<UniformLagrangeSpline<T>> =
                if want_probs && expiry1_time.is_some() && need_spline {
                    npvp1
                        .iter()
                        .map(|m| UniformLagrangeSpline::fit(-grid.std_devs, step, m))
                        .collect()
                } else {
                    Vec::new()
                };

            let z_spread_df = match (expiry1_time, self.oas) {
                (Some(t1), Some(oas)) => (-oas * (t1 - expiry0_time)).exp(),
                _ => T::one(),
            };
            let trans = expiry1_time.and_then(|t1| model.standardized_transition(expiry0_time, t1));

            let active_nodes = if expiry0_time > 0.0 { n_pts } else { 1 };
            let mut npv0 = vec![T::zero(); n_pts];
            let mut npvp0: Vec<Vec<T>> = if want_probs {
                vec![vec![T::zero(); n_pts]; no_ex + 1]
            } else {
                Vec::new()
            };

            let p0_exp0 = disc.at(expiry0)?;

            for k in 0..active_nodes {
                let zk_f64 = if expiry0_time > 0.0 { z_nodes[k] } else { 0.0 };
                let zk = T::from_f64(zk_f64);

                let mut cont = T::zero();
                if let Some((rho, sd)) = trans {
                    cont = rollback_expectation_at(
                        &npv1,
                        spline0.as_ref(),
                        gh_ref,
                        grid,
                        &z_nodes,
                        rho,
                        sd,
                        zk_f64,
                        is_call,
                    ) * z_spread_df;
                    if want_probs {
                        for m in 0..npvp0.len() {
                            npvp0[m][k] = rollback_expectation_at(
                                &npvp1[m],
                                prob_splines.get(m),
                                gh_ref,
                                grid,
                                &z_nodes,
                                rho,
                                sd,
                                zk_f64,
                                is_call,
                            ) * z_spread_df;
                        }
                    }
                }
                if !cont.all_lanes_finite() {
                    return Err(DatedNonstandardSwaptionError::InvalidValue);
                }
                npv0[k] = cont;

                if !on_origin_step {
                    let right = self.rights[idx as usize];
                    let mut raw_ex =
                        self.underlying_npv_at(right, zk, model, market, discount, discount_clock)?;
                    if let Some(rebs) = &self.rebates {
                        let reb = rebs[idx as usize];
                        let t_reb = model.time_from_reference(reb.payment_date)?;
                        let zb_reb = model.zerobond_standardized(
                            p0_exp0,
                            disc.at(reb.payment_date)?,
                            expiry0_time,
                            t_reb,
                            zk,
                        );
                        let z_df = match self.oas {
                            Some(oas) => {
                                let dt = model.model_clock().year_fraction(
                                    expiry0,
                                    reb.payment_date,
                                    None,
                                    None,
                                );
                                (-oas * dt).exp()
                            }
                            None => T::one(),
                        };
                        raw_ex += reb.amount * zb_reb * z_df;
                    }
                    let num = model.numeraire(p0_exp0, p0_t_star, expiry0_time, zk);
                    let ex_val = raw_ex / num;

                    if want_probs {
                        let slot_idx = idx as usize - min_idx_alive;
                        let indicator = match self.probabilities {
                            GsrProbabilityMode::Naive => T::one(),
                            GsrProbabilityMode::Digital => T::one() / (p0_exp0 * num),
                            GsrProbabilityMode::None => T::zero(),
                        };
                        if idx as usize == self.rights.len() - 1 {
                            npvp0[no_ex][k] = indicator;
                        }
                        if ex_val.val() >= npv0[k].val() {
                            npvp0[slot_idx][k] = indicator;
                            for s in &mut npvp0[slot_idx + 1..=no_ex] {
                                s[k] = T::zero();
                            }
                        }
                    }

                    npv0[k] = npv0[k].max_val(ex_val.max_val(T::zero()));
                }
            }

            npv1 = npv0;
            if want_probs {
                npvp1 = npvp0;
            }
            expiry1_time = Some(expiry0_time);
            idx -= 1;
        }

        let npv = npv1[0] * p0_t_star;
        if !npv.all_lanes_finite() || npv.val() < 0.0 {
            return Err(DatedNonstandardSwaptionError::InvalidValue);
        }
        let probabilities = if want_probs {
            let scale = match self.probabilities {
                GsrProbabilityMode::Naive => T::one(),
                GsrProbabilityMode::Digital => p0_t_star,
                GsrProbabilityMode::None => T::zero(),
            };
            Some(npvp1.into_iter().map(|v| v[0] * scale).collect())
        } else {
            None
        };

        Ok(DatedNonstandardSwaptionValue { npv, probabilities })
    }

    /// PV at `model.reference_date()`.
    pub fn price<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        grid: GsrSwaptionGrid,
    ) -> Result<T, DatedNonstandardSwaptionError> {
        Ok(self
            .price_with_details(model, market, discount, discount_clock, grid)?
            .npv)
    }
}

/// Basket generation mode matching QuantLib `BasketGeneratingEngine::CalibrationBasketType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationBasketType {
    /// Standard unit-notional ATM co-terminal swaptions maturing on the exotic swap's last payment date.
    Naive,
    /// Match 0th, 1st, and 2nd `DatedGsrModel` state derivatives `(NPV, delta_z, gamma_z)` at `z = 0`
    /// of the exercised exotic swap by optimizing `(nominal, maturity, strike)` of a standard swap.
    MaturityStrikeByDeltaGamma,
}

/// Abstraction implemented by [`DatedNonstandardSwaption<f64>`] and [`DatedFloatFloatSwaption<f64>`]
/// so [`generate_calibrating_swaption_basket`] works uniformly across exotic Bermudan engines.
pub trait CalibratingBasketSource {
    fn underlying_side(&self) -> SwapType;
    fn underlying_last_date(&self) -> Date;
    fn live_exercises(&self, settlement: Date) -> Vec<(Date, Option<ExerciseRebate<f64>>)>;
    fn initial_guess(
        &self,
        expiry: Date,
        model: &DatedGsrModel<f64>,
    ) -> Result<[f64; 3], DatedNonstandardSwaptionError>;
    #[allow(clippy::too_many_arguments)]
    fn exotic_npv_at_state(
        &self,
        expiry: Date,
        z: f64,
        model: &DatedGsrModel<f64>,
        forward_curve: &dyn YieldTermStructure<f64>,
        forward_clock: &DayCounter,
        discount_curve: &dyn YieldTermStructure<f64>,
        discount_clock: &DayCounter,
    ) -> Result<f64, DatedNonstandardSwaptionError>;
    fn oas_value(&self) -> Option<f64>;
}

impl CalibratingBasketSource for DatedNonstandardSwaption<f64> {
    fn underlying_side(&self) -> SwapType {
        self.swap.side
    }
    fn underlying_last_date(&self) -> Date {
        self.swap.last_payment_date()
    }
    fn live_exercises(&self, settlement: Date) -> Vec<(Date, Option<ExerciseRebate<f64>>)> {
        self.rights
            .iter()
            .enumerate()
            .filter(|(_, r)| r.notice > settlement)
            .map(|(i, r)| (r.notice, self.rebates.as_ref().map(|v| v[i])))
            .collect()
    }
    fn initial_guess(
        &self,
        expiry: Date,
        model: &DatedGsrModel<f64>,
    ) -> Result<[f64; 3], DatedNonstandardSwaptionError> {
        let mut nom_sum = 0.0;
        let mut weighted_rate = 0.0;
        let mut count = 0.0;
        for f in self
            .swap
            .fixed_leg
            .iter()
            .filter(|f| f.accrual_start >= expiry)
        {
            nom_sum += f.notional;
            let r = if f.fixed_rate.abs() <= 1e-12 {
                0.03
            } else {
                f.fixed_rate
            };
            weighted_rate += f.notional * r;
            if f.notional > 1e-8 {
                count += 1.0;
            }
        }
        if nom_sum <= 0.0 || count <= 0.0 {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        let nom_avg = nom_sum / count;
        let mat_years = model.time_from_reference(self.underlying_last_date())?
            - model.time_from_reference(expiry)?;
        if mat_years <= 0.0 {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        Ok([nom_avg, mat_years, weighted_rate / nom_sum])
    }
    #[allow(clippy::too_many_arguments)]
    fn exotic_npv_at_state(
        &self,
        expiry: Date,
        z: f64,
        model: &DatedGsrModel<f64>,
        forward_curve: &dyn YieldTermStructure<f64>,
        forward_clock: &DayCounter,
        discount_curve: &dyn YieldTermStructure<f64>,
        discount_clock: &DayCounter,
    ) -> Result<f64, DatedNonstandardSwaptionError> {
        let idx = self
            .rights
            .iter()
            .position(|r| r.notice == expiry)
            .ok_or(DatedNonstandardSwaptionError::InvalidTerms)?;
        let empty = ql_curves::IndexFixings::empty(&self.swap.index);
        let mkt = IndexMarket {
            as_of: model.reference_date(),
            history: &empty,
            policy: Default::default(),
            forward: forward_curve,
            curve_clock: forward_clock,
        };
        self.underlying_npv_at(
            self.rights[idx],
            z,
            model,
            &mkt,
            discount_curve,
            discount_clock,
        )
    }
    fn oas_value(&self) -> Option<f64> {
        self.oas
    }
}

impl CalibratingBasketSource for DatedFloatFloatSwaption<f64> {
    fn underlying_side(&self) -> SwapType {
        self.swap().side()
    }
    fn underlying_last_date(&self) -> Date {
        self.swap().last_payment_date()
    }
    fn live_exercises(&self, settlement: Date) -> Vec<(Date, Option<ExerciseRebate<f64>>)> {
        self.exercises()
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > settlement)
            .map(|(i, &d)| (d, self.rebates().map(|v| v[i])))
            .collect()
    }
    fn initial_guess(
        &self,
        expiry: Date,
        _model: &DatedGsrModel<f64>,
    ) -> Result<[f64; 3], DatedNonstandardSwaptionError> {
        let rem: Vec<_> = self
            .swap()
            .leg1()
            .iter()
            .filter(|f| f.reset_date >= expiry)
            .collect();
        if rem.is_empty() {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        let nom_sum: f64 = rem.iter().map(|f| f.notional).sum();
        if nom_sum.abs() <= 1e-15 {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        let nom_avg = nom_sum / rem.len() as f64;
        let weighted_mat: f64 = rem
            .iter()
            .map(|f| f.accrual_fraction * f.notional)
            .sum::<f64>()
            / nom_avg;
        Ok([nom_avg, weighted_mat.abs().max(1.0 / 12.0), 0.03])
    }
    #[allow(clippy::too_many_arguments)]
    fn exotic_npv_at_state(
        &self,
        expiry: Date,
        z: f64,
        model: &DatedGsrModel<f64>,
        forward_curve: &dyn YieldTermStructure<f64>,
        forward_clock: &DayCounter,
        discount_curve: &dyn YieldTermStructure<f64>,
        discount_clock: &DayCounter,
    ) -> Result<f64, DatedNonstandardSwaptionError> {
        let ibor_ref1 = match self.swap().index1() {
            FloatFloatIndex::Ibor(r) => r,
            FloatFloatIndex::Cms(cms) => &cms.terms().ibor_index,
            FloatFloatIndex::CmsSpread { index1, .. } => &index1.terms().ibor_index,
        };
        let ibor_ref2 = match self.swap().index2() {
            FloatFloatIndex::Ibor(r) => r,
            FloatFloatIndex::Cms(cms) => &cms.terms().ibor_index,
            FloatFloatIndex::CmsSpread { index1, .. } => &index1.terms().ibor_index,
        };
        let empty1 = ql_curves::IndexFixings::empty(ibor_ref1);
        let empty2 = ql_curves::IndexFixings::empty(ibor_ref2);
        let ff_mkt = FloatFloatMarket {
            as_of: model.reference_date(),
            history1: &empty1,
            history2: &empty2,
            policy: Default::default(),
            forward1: forward_curve,
            forward1_clock: forward_clock,
            cms_discount1: Some((discount_curve, discount_clock)),
            forward2: forward_curve,
            forward2_clock: forward_clock,
            cms_discount2: Some((discount_curve, discount_clock)),
            discount: discount_curve,
            discount_clock,
            today_cms: ql_curves::TodayFixing::UseIfKnown,
        };
        let grid = GsrSwaptionGrid::new(16, 5.0);
        let res = self.npvs_at(model, &ff_mkt, grid, expiry, z, true, false)?;
        Ok(res.underlying_npv)
    }
    fn oas_value(&self) -> Option<f64> {
        self.oas()
    }
}

/// Evaluate a standard vanilla swap's unit-notional conditional floating leg PV and fixed annuity PV
/// at `expiry` and standardized states `[-h, 0, +h]` under `model`.
#[allow(clippy::too_many_arguments)]
fn standard_swap_unit_legs_at_triple(
    swap: &DatedIborSwap,
    expiry: Date,
    h: f64,
    model: &DatedGsrModel<f64>,
    forward_curve: &dyn YieldTermStructure<f64>,
    forward_clock: &DayCounter,
    discount_curve: &dyn YieldTermStructure<f64>,
    discount_clock: &DayCounter,
) -> Result<[f64; 6], DatedNonstandardSwaptionError> {
    let origin = model.reference_date();
    let t_exp = model.time_from_reference(expiry)?;
    let y_exp = model.state_variance(t_exp);
    let sd_exp = y_exp.max(0.0).sqrt();
    let g_star = model.g_factor(t_exp, model.forward_measure_time());
    let disc = CashflowDiscount::new(discount_curve, discount_clock, origin)?;
    let p0_exp = disc.at(expiry)?;

    let zs = [-h, 0.0, h];
    let mut ann = [0.0_f64; 3];
    let mut flt = [0.0_f64; 3];

    for f in swap.fixed_leg() {
        let t_pay = model.time_from_reference(f.payment_date)?;
        let p0_pay = disc.at(f.payment_date)?;
        for (k, &z) in zs.iter().enumerate() {
            ann[k] += f.fraction * model.zerobond_standardized(p0_exp, p0_pay, t_exp, t_pay, z);
        }
    }
    for c in swap.floating_leg() {
        let s = c.fixing_value_date();
        let e = c.fixing_end_date();
        let pay = c.payment_date();
        let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
        if !tau_idx.is_finite() || tau_idx <= 0.0 {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        let log_g = forecast_log_growth(s, e, forward_curve, forward_clock)?;
        let ts = model.time_from_reference(s)?;
        let te = model.time_from_reference(e)?;
        let t_pay = model.time_from_reference(pay)?;
        let p0_pay = disc.at(pay)?;
        let gs = model.g_factor(t_exp, ts);
        let ge = model.g_factor(t_exp, te);
        let dg = ge - gs;
        let drift = (-dg * g_star + (ge * ge - gs * gs) * 0.5) * y_exp;
        let mult = c.accrual_fraction() / tau_idx;
        for (k, &z) in zs.iter().enumerate() {
            let growth = if t_exp <= 0.0 || y_exp <= 0.0 {
                log_g.exp_m1()
            } else {
                (log_g + dg * sd_exp * z + drift).exp_m1()
            };
            let zb = model.zerobond_standardized(p0_exp, p0_pay, t_exp, t_pay, z);
            flt[k] += mult * growth * zb;
        }
    }
    Ok([flt[0], flt[1], flt[2], ann[0], ann[1], ann[2]])
}

/// Generate a calibrating basket of standard European swaptions (`GsrSwaptionHelper<f64>`) for a
/// [`DatedNonstandardSwaption`] or [`DatedFloatFloatSwaption`] under `model`, matching QuantLib
/// `BasketGeneratingEngine::calibrationBasket` (`Naive` and `MaturityStrikeByDeltaGamma`).
#[allow(clippy::too_many_arguments)]
pub fn generate_calibrating_swaption_basket<
    F: YieldTermStructure<f64>,
    D: YieldTermStructure<f64>,
>(
    exotic: &impl CalibratingBasketSource,
    model: &DatedGsrModel<f64>,
    standard_swap_base: &DatedSwapIndex,
    basket_type: CalibrationBasketType,
    forward_curve: &F,
    forward_clock: &DayCounter,
    discount_curve: &D,
    discount_clock: &DayCounter,
    vol_clock: &DayCounter,
    mut lookup: impl FnMut(
        SwaptionVolQuery<f64>,
    ) -> Result<SwaptionVolQuote<f64>, DatedNonstandardSwaptionError>,
) -> Result<Vec<GsrSwaptionHelper<f64>>, DatedNonstandardSwaptionError> {
    let origin = model.reference_date();
    if forward_curve.reference_date() != origin || discount_curve.reference_date() != origin {
        return Err(DatedNonstandardSwaptionError::InvalidClock);
    }
    let live = exotic.live_exercises(origin);
    if live.is_empty() {
        return Ok(Vec::new());
    }
    let disc = CashflowDiscount::new(discount_curve, discount_clock, origin)?;
    let empty = ql_curves::IndexFixings::empty(&standard_swap_base.terms().ibor_index);
    let ibor_mkt = IndexMarket {
        as_of: origin,
        history: &empty,
        policy: Default::default(),
        forward: forward_curve,
        curve_clock: forward_clock,
    };

    let mut basket = Vec::with_capacity(live.len());

    for (expiry, rebate) in live {
        match basket_type {
            CalibrationBasketType::Naive => {
                let val_date = standard_swap_base.fixing_calendar().try_advance(
                    expiry,
                    Period::Days(standard_swap_base.terms().fixing_days as i32),
                    ql_time::BusinessDayConvention::Following,
                    false,
                )?;
                let last_date = exotic.underlying_last_date();
                if last_date <= val_date {
                    return Err(DatedNonstandardSwaptionError::InvalidTerms);
                }
                let raw_len = vol_clock.year_fraction(val_date, last_date, None, None);
                let months = (raw_len * 12.0).round().max(1.0) as i32;
                let tenor = Period::Months(months);
                let swap = standard_swap_base
                    .underlying_swap(expiry, tenor)
                    .map_err(|_| DatedNonstandardSwaptionError::InvalidTerms)?;
                let u = swap.price(
                    &ibor_mkt,
                    discount_curve,
                    discount_clock,
                    SwapValuationDates::at(origin),
                    0.0,
                    1.0,
                    0.0,
                )?;
                let atm = u
                    .fair_fixed_rate
                    .ok_or(DatedNonstandardSwaptionError::InvalidValue)?;
                let q = lookup(SwaptionVolQuery {
                    exercise: expiry,
                    swap_length: months as f64 / 12.0,
                    strike: atm,
                    forward: atm,
                })?;
                let helper = GsrSwaptionHelper::from_swap(
                    &swap,
                    expiry,
                    None,
                    1.0,
                    None,
                    q.model,
                    q.volatility,
                    forward_curve,
                    forward_clock,
                    discount_curve,
                    discount_clock,
                    model.model_clock(),
                    vol_clock,
                )?;
                basket.push(helper);
            }
            CalibrationBasketType::MaturityStrikeByDeltaGamma => {
                let h = 1e-4;
                let t_exp = model.time_from_reference(expiry)?;
                let p0_exp = disc.at(expiry)?;

                let rebate_at = |z: f64| -> Result<f64, DatedNonstandardSwaptionError> {
                    let Some(reb) = rebate else {
                        return Ok(0.0);
                    };
                    let t_reb = model.time_from_reference(reb.payment_date)?;
                    let zb = model.zerobond_standardized(
                        p0_exp,
                        disc.at(reb.payment_date)?,
                        t_exp,
                        t_reb,
                        z,
                    );
                    let z_df = match exotic.oas_value() {
                        Some(oas) => {
                            let dt = model.model_clock().year_fraction(
                                expiry,
                                reb.payment_date,
                                None,
                                None,
                            );
                            (-oas * dt).exp()
                        }
                        None => 1.0,
                    };
                    Ok(reb.amount * zb * z_df)
                };

                let npv_m = exotic.exotic_npv_at_state(
                    expiry,
                    -h,
                    model,
                    forward_curve,
                    forward_clock,
                    discount_curve,
                    discount_clock,
                )? + rebate_at(-h)?;
                let npv_0 = exotic.exotic_npv_at_state(
                    expiry,
                    0.0,
                    model,
                    forward_curve,
                    forward_clock,
                    discount_curve,
                    discount_clock,
                )? + rebate_at(0.0)?;
                let npv_p = exotic.exotic_npv_at_state(
                    expiry,
                    h,
                    model,
                    forward_curve,
                    forward_clock,
                    discount_curve,
                    discount_clock,
                )? + rebate_at(h)?;

                let delta_target = (npv_p - npv_m) / (2.0 * h);
                let gamma_target = (npv_p - 2.0 * npv_0 + npv_m) / (h * h);
                if npv_0 * npv_0 + delta_target * delta_target + gamma_target * gamma_target <= 0.0
                {
                    return Err(DatedNonstandardSwaptionError::BasketCalibrationFailed);
                }

                let init = exotic.initial_guess(expiry, model)?;
                let base_sign = if exotic.underlying_side() == SwapType::Payer {
                    1.0
                } else {
                    -1.0
                };
                let max_maturity = 60.0_f64;

                let leg_cache: std::cell::RefCell<HashMap<i32, [f64; 6]>> =
                    std::cell::RefCell::new(HashMap::new());
                let get_legs = |m: i32| -> Option<[f64; 6]> {
                    if m < 1 {
                        return None;
                    }
                    if let Some(&cached) = leg_cache.borrow().get(&m) {
                        return Some(cached);
                    }
                    let s = standard_swap_base
                        .underlying_swap(expiry, Period::Months(m))
                        .ok()?;
                    let legs = standard_swap_unit_legs_at_triple(
                        &s,
                        expiry,
                        h,
                        model,
                        forward_curve,
                        forward_clock,
                        discount_curve,
                        discount_clock,
                    )
                    .ok()?;
                    leg_cache.borrow_mut().insert(m, legs);
                    Some(legs)
                };

                let d_scale = if delta_target.abs() > 1e-12 {
                    delta_target
                } else {
                    1.0
                };
                let g_scale = if gamma_target.abs() > 1e-12 {
                    gamma_target
                } else {
                    d_scale
                };
                let nom_scale = init[0].abs().max(1.0);
                let rate_scale = 0.01_f64;

                // Scaled variables u = [v[0] / nom_scale, v[1], v[2] / rate_scale] keep J^T J well-conditioned.
                let eval_rj = |u: &DVector<f64>,
                               use_left_kink: bool|
                 -> Option<(DVector<f64>, DMatrix<f64>)> {
                    if u.iter().any(|x| !x.is_finite()) {
                        return None;
                    }
                    let v0 = u[0] * nom_scale;
                    let v1_sign = if u[1] < 0.0 { -1.0 } else { 1.0 };
                    let mat_years = u[1].abs().min(max_maturity);
                    let fixed_rate = u[2] * rate_scale;

                    let total_m = (mat_years * 12.0).max(1.0);
                    let mut m_lo = total_m.floor() as i32;
                    if use_left_kink && m_lo > 1 && (total_m - m_lo as f64) <= 1e-7 {
                        m_lo -= 1;
                    }
                    let m_hi = m_lo + 1;
                    let w_hi = (total_m - m_lo as f64).clamp(0.0, 1.0);
                    let w_lo = 1.0 - w_hi;

                    let lo = get_legs(m_lo)?;
                    let hi = get_legs(m_hi)?;
                    let mut f = [0.0_f64; 3];
                    let mut a = [0.0_f64; 3];
                    let mut df_dm = [0.0_f64; 3];
                    let mut da_dm = [0.0_f64; 3];
                    for k in 0..3 {
                        f[k] = w_lo * lo[k] + w_hi * hi[k];
                        a[k] = w_lo * lo[k + 3] + w_hi * hi[k + 3];
                        df_dm[k] = 12.0 * v1_sign * (hi[k] - lo[k]);
                        da_dm[k] = 12.0 * v1_sign * (hi[k + 3] - lo[k + 3]);
                    }

                    let signed_nom = base_sign * v0;
                    let unit_val = [
                        f[0] - fixed_rate * a[0],
                        f[1] - fixed_rate * a[1],
                        f[2] - fixed_rate * a[2],
                    ];
                    let val = [
                        signed_nom * unit_val[0],
                        signed_nom * unit_val[1],
                        signed_nom * unit_val[2],
                    ];
                    let d_u0 = [
                        base_sign * nom_scale * unit_val[0],
                        base_sign * nom_scale * unit_val[1],
                        base_sign * nom_scale * unit_val[2],
                    ];
                    let d_u1 = [
                        signed_nom * (df_dm[0] - fixed_rate * da_dm[0]),
                        signed_nom * (df_dm[1] - fixed_rate * da_dm[1]),
                        signed_nom * (df_dm[2] - fixed_rate * da_dm[2]),
                    ];
                    let d_u2 = [
                        -signed_nom * rate_scale * a[0],
                        -signed_nom * rate_scale * a[1],
                        -signed_nom * rate_scale * a[2],
                    ];

                    let r = DVector::from_vec(vec![
                        (val[1] - npv_0) / d_scale,
                        ((val[2] - val[0]) / (2.0 * h) - delta_target) / d_scale,
                        ((val[2] - 2.0 * val[1] + val[0]) / (h * h) - gamma_target) / g_scale,
                    ]);
                    let cols = [d_u0, d_u1, d_u2];
                    let mut jac = DMatrix::zeros(3, 3);
                    for (col, dv) in cols.iter().enumerate() {
                        jac[(0, col)] = dv[1] / d_scale;
                        jac[(1, col)] = (dv[2] - dv[0]) / (2.0 * h * d_scale);
                        jac[(2, col)] = (dv[2] - 2.0 * dv[1] + dv[0]) / (h * h * g_scale);
                    }
                    Some((r, jac))
                };

                let start =
                    DVector::from_vec(vec![init[0] / nom_scale, init[1], init[2] / rate_scale]);
                if eval_rj(&start, false).is_none() {
                    return Err(DatedNonstandardSwaptionError::BasketCalibrationFailed);
                }

                let best_point: std::cell::RefCell<(f64, DVector<f64>)> =
                    std::cell::RefCell::new((f64::INFINITY, start.clone()));
                let sol_u = match ql_math::levenberg_marquardt(
                    start,
                    |u| {
                        let Some((r_right, j_right)) = eval_rj(u, false) else {
                            return (DVector::from_element(3, f64::NAN), DMatrix::zeros(3, 3));
                        };
                        let c = r_right.norm_squared();
                        if c.is_finite() {
                            let mut bp = best_point.borrow_mut();
                            if c < bp.0 {
                                *bp = (c, u.clone());
                            }
                        }
                        let total_m = (u[1].abs().min(max_maturity) * 12.0).max(1.0);
                        let m_lo = total_m.floor() as i32;
                        if m_lo > 1 && (total_m - m_lo as f64) <= 1e-7 {
                            // At an integer-month kink, use the left subgradient if Gauss-Newton steps left.
                            if let Some(step) = j_right.clone().qr().solve(&(-&r_right))
                                && step[1] * u[1].signum() < 0.0
                                && let Some(rj_left) = eval_rj(u, true)
                            {
                                return rj_left;
                            }
                        }
                        (r_right, j_right)
                    },
                    1e-10,
                    300,
                ) {
                    Ok(sol) => sol,
                    Err(ql_math::MathError::MaxIterations) => {
                        let (best_cost, best_u) = best_point.into_inner();
                        if best_cost.is_finite() && best_cost <= 1e-6 {
                            best_u
                        } else {
                            return Err(DatedNonstandardSwaptionError::BasketCalibrationFailed);
                        }
                    }
                    Err(_) => return Err(DatedNonstandardSwaptionError::BasketCalibrationFailed),
                };
                let sol = [sol_u[0] * nom_scale, sol_u[1], sol_u[2] * rate_scale];

                let solved_side = if sol[0] < 0.0 {
                    match exotic.underlying_side() {
                        SwapType::Payer => SwapType::Receiver,
                        SwapType::Receiver => SwapType::Payer,
                    }
                } else {
                    exotic.underlying_side()
                };
                let solved_nominal = sol[0].abs().max(1e-6);
                let total_months = (sol[1].abs() * 12.0).round().max(1.0) as i32;
                let mat_period = Period::Months(total_months);

                let swap = standard_swap_base
                    .underlying_swap(expiry, mat_period)
                    .map_err(|_| DatedNonstandardSwaptionError::BasketCalibrationFailed)?;
                let u = swap.price(
                    &ibor_mkt,
                    discount_curve,
                    discount_clock,
                    SwapValuationDates::at(origin),
                    0.0,
                    1.0,
                    0.0,
                )?;
                let fwd = u
                    .fair_fixed_rate
                    .ok_or(DatedNonstandardSwaptionError::InvalidValue)?;

                // Probe ATM first to obtain model/shift, then floor strike if shifted-lognormal (matching QuantLib).
                let probe_q = lookup(SwaptionVolQuery {
                    exercise: expiry,
                    swap_length: total_months as f64 / 12.0,
                    strike: fwd,
                    forward: fwd,
                })?;
                let solved_strike = match probe_q.model {
                    ql_vol::OptionletModel::Normal => sol[2],
                    ql_vol::OptionletModel::ShiftedLognormal { shift } => sol[2].max(1e-5 - shift),
                };
                let q = lookup(SwaptionVolQuery {
                    exercise: expiry,
                    swap_length: total_months as f64 / 12.0,
                    strike: solved_strike,
                    forward: fwd,
                })?;

                let helper = GsrSwaptionHelper::from_swap(
                    &swap,
                    expiry,
                    Some(solved_strike),
                    solved_nominal,
                    Some(solved_side),
                    q.model,
                    q.volatility,
                    forward_curve,
                    forward_clock,
                    discount_curve,
                    discount_clock,
                    model.model_clock(),
                    vol_clock,
                )?;
                basket.push(helper);
            }
        }
    }

    Ok(basket)
}
