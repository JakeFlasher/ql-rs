//! Three-swap frozen-basis affine terminal swap-rate (TSR) swaption smile transport.

use super::{TenorVolError, month_tenor, to_normal_annual_vol};
use crate::{
    DatedEuropeanSwaption, DatedSwaptionError, DatedSwaptionValue, SwaptionVolQuery,
    SwaptionVolQuote, rounded_swap_length,
};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, FixedCouponPeriod, RateIndex, SwapPayment, SwapValuationDates,
    YieldTermStructure, curve_time, discount_growth,
};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCoupon, IborCouponConvention, IndexMarket, SwapType,
};
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
};
use ql_vol::OptionletModel;
use std::sync::Arc;

/// Floating-to-discount tenor-basis representation in the deterministic swap cashflow model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TenorBasisSpreadMode {
    /// Multiplicative basis $B_i = (1 + \delta_i L_i)\frac{D(b_i)}{D(a_i)} - 1$ paid at $a_i$.
    #[default]
    Continuous,
    /// Simple additive spread $\delta_i(L_i - f_{\text{OIS},i})$ paid at the coupon payment date.
    SimpleAdditive,
}

/// Strike composition convention mapping target swaption strike $K$ to base strike $K_b$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TenorSwaptionStrikeMode {
    /// Economically exact affine composition $K_b = S_b + \frac{K - S_f}{c m}$, mapping $S_f \mapsto S_b$.
    #[default]
    Exact,
    /// Upstream QuantLib `TenorSwaptionVTS` formula $\frac{K - (S_t - m S_b)}{c m}$, retained only
    /// as an explicit opt-in for source regression comparisons.
    QuantLibLegacy,
}

/// Checked deterministic bond-holding representation of a future-start, level-notional
/// IBOR leg (with zero or positive business-day payment lag) on a common collateral discount curve.
#[derive(Clone, Debug, PartialEq)]
pub struct TenorIborLegCashFlows<T: Real = f64> {
    pub notional: f64,
    /// `Act365Fixed` model times from the discount curve's reference date.
    pub float_times: Vec<f64>,
    /// Undiscounted cash amounts: `[+N, N * B_0, ..., N * B_{k-1}, -N]`.
    pub float_weights: Vec<T>,
    pub float_dates: Vec<Date>,
}

impl<T: Real> TenorIborLegCashFlows<T> {
    #[allow(clippy::too_many_arguments)]
    fn resolve_telescoping<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        coupons: &[IborCoupon],
        notionals: &[f64],
        start_bond_date: Date,
        expected_payment: Option<SwapPayment<'_>>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        spread_mode: TenorBasisSpreadMode,
    ) -> Result<Self, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if coupons.is_empty() || coupons.len() != notionals.len() {
                return Err(TenorVolError::InvalidIndex);
            }
            let n0 = notionals[0];
            if !n0.is_finite() || n0 <= 0. {
                return Err(TenorVolError::AmortizingNotional);
            }
            for &n in &notionals[1..] {
                if !n.is_finite() || n <= 0.0 || (n - n0).abs() > 1e-12 * n0 {
                    return Err(TenorVolError::AmortizingNotional);
                }
            }
            let dref = discount.reference_date();
            let first_start = coupons[0].accrual_start();
            if first_start < market.as_of || first_start < dref || start_bond_date < dref {
                return Err(TenorVolError::SeasonedSwap);
            }
            for pair in coupons.windows(2) {
                if pair[0].accrual_end() != pair[1].accrual_start() {
                    return Err(TenorVolError::AmortizingNotional);
                }
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dref)?;
            let model_time = |d: Date| DayCounter::Act365Fixed.year_fraction(dref, d, None, None);

            let mut float_dates = Vec::with_capacity(coupons.len() + 2);
            let mut float_times = Vec::with_capacity(coupons.len() + 2);
            let mut float_weights = Vec::with_capacity(coupons.len() + 2);

            float_dates.push(start_bond_date);
            float_times.push(model_time(start_bond_date));
            float_weights.push(T::from_f64(n0));

            let mut prev_pay_date = start_bond_date;
            let mut dq = disc.at(start_bond_date)?;
            for c in coupons {
                let pay_date = if let Some(exp_pay) = expected_payment {
                    let expected_pay = exp_pay.pay(c.accrual_end())?;
                    if c.payment_date() != expected_pay {
                        return Err(TenorVolError::UnsupportedPaymentLag);
                    }
                    expected_pay
                } else {
                    let actual_pay = c.payment_date();
                    if actual_pay < c.accrual_start() || actual_pay < dref {
                        return Err(TenorVolError::UnsupportedPaymentLag);
                    }
                    actual_pay
                };
                let delta_i = c.accrual_fraction();
                if !delta_i.is_finite() || delta_i <= 0. {
                    return Err(TenorVolError::InvalidAccrual);
                }
                let interest = c.value(market, 1., T::one(), T::zero())?.amount;
                if 1. + interest.val() <= 0. || prev_pay_date > pay_date {
                    return Err(TenorVolError::InvalidAccrual);
                }
                let dp = disc.at(pay_date)?;
                let a = curve_time(discount_clock, dref, prev_pay_date);
                let b = curve_time(discount_clock, dref, pay_date);
                let basis = interest - discount_growth(discount, a, dq, b, dp);
                let (pay_d, basis_cash) = match spread_mode {
                    TenorBasisSpreadMode::Continuous => (prev_pay_date, basis * (dp / dq) * n0),
                    TenorBasisSpreadMode::SimpleAdditive => (pay_date, basis * n0),
                };
                dq = dp;
                if !basis_cash.all_lanes_finite() {
                    return Err(TenorVolError::InvalidAccrual);
                }
                float_dates.push(pay_d);
                float_times.push(model_time(pay_d));
                float_weights.push(basis_cash);
                prev_pay_date = pay_date;
            }

            let end_bond_date = prev_pay_date;
            float_dates.push(end_bond_date);
            float_times.push(model_time(end_bond_date));
            float_weights.push(T::from_f64(-n0));

            Ok(Self {
                notional: n0,
                float_times,
                float_weights,
                float_dates,
            })
        })
    }

    pub fn resolve<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        coupons: &[IborCoupon],
        notionals: &[f64],
        expected_payment: SwapPayment<'_>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        spread_mode: TenorBasisSpreadMode,
    ) -> Result<Self, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let first = coupons.first().ok_or(TenorVolError::InvalidIndex)?;
            // Always telescope across the contractual payment dates `(q_i, p_i) = (pay(a_i), pay(b_i))`
            // (including business-day rolls when `payment_lag == 0`), where `q_{i+1} == p_i` by
            // contiguity, so the decomposed holdings reproduce `sum_i N * delta_i * L_i * D(p_i)`
            // exactly, keep `float_times` monotone, and align `end_bond_date` with rolled maturity.
            let start_bond_date = expected_payment.pay(first.accrual_start())?;
            Self::resolve_telescoping(
                coupons,
                notionals,
                start_bond_date,
                Some(expected_payment),
                market,
                discount,
                discount_clock,
                spread_mode,
            )
        })
    }

    /// Resolve a level-notional IBOR leg telescoping directly across each coupon's actual
    /// contractual payment date `p_i = c.payment_date()`, supporting arbitrary per-coupon
    /// irregular holiday payment lags as long as `start_bond_date <= p_0 <= ... <= p_{n-1}`.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_actual_payments<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        coupons: &[IborCoupon],
        notionals: &[f64],
        start_bond_date: Date,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        spread_mode: TenorBasisSpreadMode,
    ) -> Result<Self, TenorVolError> {
        Self::resolve_telescoping(
            coupons,
            notionals,
            start_bond_date,
            None,
            market,
            discount,
            discount_clock,
            spread_mode,
        )
    }

    /// Discounted PV of the decomposed holdings on `discount` as of `discount.reference_date()`.
    pub fn equivalent_pv<D: YieldTermStructure<T> + ?Sized>(
        &self,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.float_dates.is_empty()
                || self.float_dates.len() != self.float_weights.len()
                || self.float_dates.len() != self.float_times.len()
            {
                return Err(TenorVolError::InvalidAccrual);
            }
            let dref = discount.reference_date();
            let disc = CashflowDiscount::new(discount, discount_clock, dref)?;
            let mut pv = T::zero();
            let dates = &self.float_dates;
            let w = &self.float_weights;
            let last = dates.len() - 1;
            let mut range = 0..dates.len();
            // Discount the two opposing principals together. Adding a
            // sub-ulp basis amount to principal first would lose it.
            if last > 0 && w[0].val() == -w[last].val() {
                let (d0, d1) = (disc.at(dates[0])?, disc.at(dates[last])?);
                let change = if (d0.val() - d1.val()).abs() <= f64::EPSILON.sqrt() * d1.val() {
                    let a = curve_time(discount_clock, dref, dates[0]);
                    let b = curve_time(discount_clock, dref, dates[last]);
                    d1 * discount_growth(discount, a, d0, b, d1)
                } else {
                    d0 - d1
                };
                pv = w[0] * change + (w[0] + w[last]) * d1;
                range = 1..last;
            }
            for i in range {
                pv += w[i] * disc.at(dates[i])?;
            }
            if !pv.all_lanes_finite() {
                return Err(TenorVolError::InvalidAccrual);
            }
            Ok(pv)
        })
    }
}

/// Checked deterministic fixed & floating leg cashflows of a future-start level-notional swap.
#[derive(Clone, Debug, PartialEq)]
pub struct TenorSwapCashFlows<T: Real = f64> {
    pub ibor: TenorIborLegCashFlows<T>,
    pub fixed_times: Vec<f64>,
    pub annuity_weights: Vec<f64>,
}

impl<T: Real> TenorSwapCashFlows<T> {
    fn tsr_coefficients(
        &self,
        target: &TenorIborLegCashFlows<T>,
    ) -> Result<(T, T, T, T), TenorVolError> {
        // Use the last fixed payment as the common horizon, even with split payment lags.
        let h_fix = *self
            .fixed_times
            .last()
            .ok_or(TenorVolError::UnidentifiableTsr)?;
        let a0: f64 = self.annuity_weights.iter().sum();
        let a1: f64 = self
            .annuity_weights
            .iter()
            .zip(&self.fixed_times)
            .map(|(&tau, &t)| tau * (h_fix - t))
            .sum();

        let last = self.ibor.float_weights.len() - 1;
        let mut w0 = T::zero();
        let mut w1 =
            self.ibor.float_weights[0] * (self.ibor.float_times[last] - self.ibor.float_times[0]);
        for i in 1..last {
            let w = self.ibor.float_weights[i];
            w0 += w;
            w1 += w * (h_fix - self.ibor.float_times[i]);
        }
        let den = w0 * a1 - w1 * a0;
        if !den.all_lanes_finite() || den.val().abs() <= 1e-15 {
            return Err(TenorVolError::UnidentifiableTsr);
        }
        let u = T::from_f64(-a0) / den;
        let v = T::from_f64(a1) / den;

        let sum_basis_leg = |ibor: &TenorIborLegCashFlows<T>| -> T {
            let len = ibor.float_weights.len();
            let mut acc = T::zero();
            for k in 1..(len - 1) {
                let tk = ibor.float_times[k];
                acc += ibor.float_weights[k] * (u * (h_fix - tk) + v);
            }
            acc
        };
        let mut lambda = sum_basis_leg(target) - sum_basis_leg(&self.ibor);
        let dt_start = self.ibor.float_times[0] - target.float_times[0];
        let dt_end = *target.float_times.last().unwrap() - *self.ibor.float_times.last().unwrap();
        if dt_start != 0.0 || dt_end != 0.0 {
            lambda += u * (dt_start + dt_end);
        }
        let slope = T::one() + lambda;
        if !slope.all_lanes_finite() || slope.val() <= 0. {
            return Err(TenorVolError::InvalidSlope);
        }
        Ok((u, v, lambda, slope))
    }

    fn assemble_fixed_leg<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        swap: &DatedIborSwap,
        ibor: TenorIborLegCashFlows<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
    ) -> Result<Self, TenorVolError> {
        let dref = discount.reference_date();
        let fixed_leg: &[FixedCouponPeriod] = swap.fixed_leg();
        if fixed_leg.is_empty()
            || fixed_leg[0].accrual_start < market.as_of
            || fixed_leg[0].accrual_start < dref
        {
            return Err(TenorVolError::SeasonedSwap);
        }
        let mut fixed_times = Vec::with_capacity(fixed_leg.len());
        let mut annuity_weights = Vec::with_capacity(fixed_leg.len());
        for f in fixed_leg {
            if !f.fraction.is_finite() || f.fraction <= 0. {
                return Err(TenorVolError::InvalidAccrual);
            }
            fixed_times.push(DayCounter::Act365Fixed.year_fraction(
                dref,
                f.payment_date,
                None,
                None,
            ));
            annuity_weights.push(swap.notional() * f.fraction);
        }
        Ok(Self {
            ibor,
            fixed_times,
            annuity_weights,
        })
    }

    pub fn from_swap<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        swap: &DatedIborSwap,
        float_payment: SwapPayment<'_>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        spread_mode: TenorBasisSpreadMode,
    ) -> Result<Self, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let coupons = swap.floating_leg();
            let notionals = vec![swap.notional(); coupons.len()];
            let ibor = TenorIborLegCashFlows::resolve(
                coupons,
                &notionals,
                float_payment,
                market,
                discount,
                discount_clock,
                spread_mode,
            )?;
            Self::assemble_fixed_leg(swap, ibor, market, discount)
        })
    }

    /// Resolve a future-start level-notional swap using each floating coupon's actual contractual
    /// payment date (supporting per-coupon irregular holiday payment lags).
    pub fn from_swap_actual_payments<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        swap: &DatedIborSwap,
        start_bond_date: Date,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        spread_mode: TenorBasisSpreadMode,
    ) -> Result<Self, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let coupons = swap.floating_leg();
            let notionals = vec![swap.notional(); coupons.len()];
            let ibor = TenorIborLegCashFlows::resolve_actual_payments(
                coupons,
                &notionals,
                start_bond_date,
                market,
                discount,
                discount_clock,
                spread_mode,
            )?;
            Self::assemble_fixed_leg(swap, ibor, market, discount)
        })
    }
}

/// Resolved 3-swap frozen-basis affine TSR section at one future exercise date and swap maturity.
#[derive(Clone, Debug, PartialEq)]
pub struct TenorSwaptionSection<T: Real = f64> {
    pub exercise: Date,
    pub effective_date: Date,
    pub maturity_date: Date,
    pub expiry_time: f64,
    pub swap_length: f64,
    pub swap_rate_base: T,
    pub swap_rate_target: T,
    pub swap_rate_final: T,
    pub base_fixed_annuity: T,
    pub final_fixed_annuity: T,
    pub u: T,
    pub v: T,
    pub lambda: T,
    /// Affine basis slope $m = 1 + \lambda$.
    pub slope: T,
    /// Fixed-leg annuity ratio $c = A_{\text{baseFixed}} / A_{\text{finalFixed}}$.
    pub annuity_scaling: T,
}

impl<T: Real> TenorSwaptionSection<T> {
    /// Map target swaption strike $K$ to base swaption strike $K_b$ under `mode`.
    pub fn base_strike(
        &self,
        strike: T,
        mode: TenorSwaptionStrikeMode,
    ) -> Result<T, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() {
                return Err(TenorVolError::InvalidVolatility);
            }
            let scale = self.annuity_scaling * self.slope;
            let kb = match mode {
                TenorSwaptionStrikeMode::Exact => {
                    self.swap_rate_base + (strike - self.swap_rate_final) / scale
                }
                TenorSwaptionStrikeMode::QuantLibLegacy => {
                    (strike - (self.swap_rate_target - self.slope * self.swap_rate_base)) / scale
                }
            };
            if !kb.all_lanes_finite() {
                return Err(TenorVolError::InvalidVolatility);
            }
            Ok(kb)
        })
    }

    /// Transport a base swaption quote at `(exercise, swap_length, K_b, S_b)` into a
    /// target annual Bachelier normal quote $\sigma_{N,f}(K) = c m \sigma_{N,b}(K_b)$.
    pub fn quote(
        &self,
        strike: T,
        mode: TenorSwaptionStrikeMode,
        base_smile: impl FnOnce(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, TenorVolError>,
    ) -> Result<SwaptionVolQuote<T>, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let kb = self.base_strike(strike, mode)?;
            let q_base = base_smile(SwaptionVolQuery {
                exercise: self.exercise,
                swap_length: self.swap_length,
                strike: kb,
                forward: self.swap_rate_base,
            })?;
            let sigma_n_base =
                to_normal_annual_vol(self.swap_rate_base, kb, self.expiry_time, q_base)?;
            let vol_targ = self.annuity_scaling * self.slope * sigma_n_base;
            if !vol_targ.all_lanes_finite() || vol_targ.val() < 0. {
                return Err(TenorVolError::InvalidVolatility);
            }
            Ok(SwaptionVolQuote {
                model: OptionletModel::Normal,
                volatility: vol_targ,
            })
        })
    }

    pub fn volatility(
        &self,
        strike: T,
        mode: TenorSwaptionStrikeMode,
        base_smile: impl FnOnce(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, TenorVolError>,
    ) -> Result<T, TenorVolError> {
        Ok(self.quote(strike, mode, base_smile)?.volatility)
    }
}

/// Dated three-swap affine TSR swaption smile transporter.
#[derive(Clone, Debug)]
pub struct TenorSwaptionTransport {
    base_index: Arc<RateIndex>,
    target_index: Arc<RateIndex>,
    base_fixed_tenor: Period,
    target_fixed_tenor: Period,
    base_fixed_dc: DayCounter,
    target_fixed_dc: DayCounter,
    vol_reference: Date,
    vol_clock: DayCounter,
    spread_mode: TenorBasisSpreadMode,
    strike_mode: TenorSwaptionStrikeMode,
    payment_lag_business_days: u32,
    fixed_payment_lag_business_days: u32,
    payment_calendar: Option<Arc<ql_time::BitsetCalendar>>,
    fixed_payment_convention: BusinessDayConvention,
    float_payment_convention: Option<BusinessDayConvention>,
    allow_irregular_payment_lags: bool,
}

impl TenorSwaptionTransport {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base_index: Arc<RateIndex>,
        target_index: Arc<RateIndex>,
        base_fixed_tenor: Period,
        target_fixed_tenor: Period,
        base_fixed_dc: DayCounter,
        target_fixed_dc: DayCounter,
        vol_reference: Date,
        vol_clock: DayCounter,
    ) -> Result<Self, TenorVolError> {
        if base_index.is_overnight() || target_index.is_overnight() {
            return Err(TenorVolError::InvalidIndex);
        }
        let _ = month_tenor(base_index.tenor())?;
        let _ = month_tenor(target_index.tenor())?;
        let base_fixed_months = month_tenor(base_fixed_tenor)?;
        let target_fixed_months = month_tenor(target_fixed_tenor)?;
        Ok(Self {
            base_index,
            target_index,
            base_fixed_tenor: Period::Months(base_fixed_months),
            target_fixed_tenor: Period::Months(target_fixed_months),
            base_fixed_dc,
            target_fixed_dc,
            vol_reference,
            vol_clock,
            spread_mode: TenorBasisSpreadMode::Continuous,
            strike_mode: TenorSwaptionStrikeMode::Exact,
            payment_lag_business_days: 0,
            fixed_payment_lag_business_days: 0,
            payment_calendar: None,
            fixed_payment_convention: BusinessDayConvention::ModifiedFollowing,
            float_payment_convention: None,
            allow_irregular_payment_lags: false,
        })
    }

    pub fn with_spread_mode(mut self, mode: TenorBasisSpreadMode) -> Self {
        self.spread_mode = mode;
        self
    }

    pub fn with_strike_mode(mut self, mode: TenorSwaptionStrikeMode) -> Self {
        self.strike_mode = mode;
        self
    }

    /// Set the shared business-day payment lag applied to fixed and floating swap coupons in TSR transport.
    pub fn with_payment_lag(mut self, lag_business_days: u32) -> Self {
        self.payment_lag_business_days = lag_business_days;
        self.fixed_payment_lag_business_days = lag_business_days;
        self
    }

    /// Set independent business-day payment lags for the fixed and floating legs in TSR transport.
    pub fn with_fixed_and_float_payment_lag(
        mut self,
        fixed_lag_business_days: u32,
        float_lag_business_days: u32,
    ) -> Self {
        self.fixed_payment_lag_business_days = fixed_lag_business_days;
        self.payment_lag_business_days = float_lag_business_days;
        self
    }

    /// Override the payment settlement calendar used to roll and lag coupon payment dates.
    pub fn with_payment_calendar(mut self, calendar: Arc<ql_time::BitsetCalendar>) -> Self {
        self.payment_calendar = Some(calendar);
        self
    }

    /// Override the business-day convention used to roll fixed and floating payment dates.
    pub fn with_payment_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.fixed_payment_convention = convention;
        self.float_payment_convention = Some(convention);
        self
    }

    /// Allow contractual target swaps with per-coupon irregular holiday payment lags in
    /// `section_for_swap` / `price_swaption`, telescoping directly across actual payment dates.
    pub fn with_irregular_payment_lags(mut self, allow: bool) -> Self {
        self.allow_irregular_payment_lags = allow;
        self
    }

    pub fn strike_mode(&self) -> TenorSwaptionStrikeMode {
        self.strike_mode
    }

    pub fn spread_mode(&self) -> TenorBasisSpreadMode {
        self.spread_mode
    }

    pub fn payment_lag_business_days(&self) -> u32 {
        self.payment_lag_business_days
    }

    pub fn fixed_payment_lag_business_days(&self) -> u32 {
        self.fixed_payment_lag_business_days
    }

    pub fn allows_irregular_payment_lags(&self) -> bool {
        self.allow_irregular_payment_lags
    }

    /// Resolve the three-swap TSR section from an exact whole-month `swap_tenor`
    /// (`6M`, `12M`, `18M`, `30M`, `60M`, ...) without integer-year truncation.
    pub fn section<
        T: Real,
        Fb: YieldTermStructure<T> + ?Sized,
        Ft: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        exercise: Date,
        swap_tenor: Period,
        base_market: &IndexMarket<'_, Fb>,
        target_market: &IndexMarket<'_, Ft>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<TenorSwaptionSection<T>, TenorVolError> {
        let months = month_tenor(swap_tenor)?;
        let base_cal = self.base_index.fixing_calendar();
        let adj_ex = base_cal.try_adjust(exercise, BusinessDayConvention::Following)?;
        let effective_date = self.base_index.value_date(adj_ex)?;
        let maturity_date = base_cal.try_advance(
            effective_date,
            Period::Months(months),
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        self.section_for_dates(
            exercise,
            effective_date,
            maturity_date,
            base_market,
            target_market,
            discount,
            discount_clock,
        )
    }

    /// Resolve the three-swap TSR section on explicit `[effective_date, maturity_date]`.
    #[allow(clippy::too_many_arguments)]
    pub fn section_for_dates<
        T: Real,
        Fb: YieldTermStructure<T> + ?Sized,
        Ft: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        exercise: Date,
        effective_date: Date,
        maturity_date: Date,
        base_market: &IndexMarket<'_, Fb>,
        target_market: &IndexMarket<'_, Ft>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<TenorSwaptionSection<T>, TenorVolError> {
        self.resolve_section(
            exercise,
            effective_date,
            maturity_date,
            None,
            base_market,
            target_market,
            discount,
            discount_clock,
        )
    }

    /// Validate a contractual `DatedIborSwap` (rejecting seasoned, amortizing, or
    /// mismatched-payment-lag swaps unless `with_irregular_payment_lags(true)` is set)
    /// and build its 3-swap TSR smile section at `exercise`.
    pub fn section_for_swap<
        T: Real,
        Fb: YieldTermStructure<T> + ?Sized,
        Ft: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        exercise: Date,
        target_swap: &DatedIborSwap,
        base_market: &IndexMarket<'_, Fb>,
        target_market: &IndexMarket<'_, Ft>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<TenorSwaptionSection<T>, TenorVolError> {
        let flt = target_swap.floating_leg();
        let first = flt.first().ok_or(TenorVolError::InvalidIndex)?;
        let last = flt.last().ok_or(TenorVolError::InvalidIndex)?;
        if *first.index() != *self.target_index {
            return Err(TenorVolError::InvalidIndex);
        }
        if !target_swap.notional().is_finite() || target_swap.notional() <= 0. {
            return Err(TenorVolError::AmortizingNotional);
        }
        self.resolve_section(
            exercise,
            first.accrual_start(),
            last.accrual_end(),
            Some(target_swap),
            base_market,
            target_market,
            discount,
            discount_clock,
        )
    }

    fn payments<'a>(&'a self, index: &'a RateIndex) -> (SwapPayment<'a>, SwapPayment<'a>) {
        let calendar = self
            .payment_calendar
            .as_deref()
            .unwrap_or_else(|| index.fixing_calendar());
        (
            SwapPayment {
                calendar,
                convention: self.fixed_payment_convention,
                lag_business_days: self.fixed_payment_lag_business_days,
            },
            SwapPayment {
                calendar,
                convention: self
                    .float_payment_convention
                    .unwrap_or_else(|| index.business_day_convention()),
                lag_business_days: self.payment_lag_business_days,
            },
        )
    }

    fn unit_swap(
        &self,
        start: Date,
        end: Date,
        index: &Arc<RateIndex>,
        fixed_tenor: Period,
        fixed_clock: &DayCounter,
    ) -> Result<DatedIborSwap, TenorVolError> {
        let cal = Arc::new(index.fixing_calendar().clone());
        let schedule = |tenor, convention, eom| {
            ScheduleBuilder::new(start, end, tenor, cal.clone())
                .convention(convention)
                .termination_convention(BusinessDayConvention::Unadjusted)
                .rule(DateGenerationRule::Backward)
                .end_of_month(eom)
                .try_build()
        };
        let fixed = schedule(fixed_tenor, BusinessDayConvention::ModifiedFollowing, false)?;
        let float = schedule(
            index.tenor(),
            index.business_day_convention(),
            index.end_of_month(),
        )?;
        let (fixed_payment, float_payment) = self.payments(index);
        Ok(DatedIborSwap::from_schedules(
            &fixed,
            &float,
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1.,
                index: index.clone(),
                fixed_tenor,
                float_tenor: index.tenor(),
                fixed_clock: fixed_clock.clone(),
                float_clock: index.day_counter().clone(),
                fixed_payment,
                float_payment,
                coupon_convention: IborCouponConvention::default(),
            },
        )?)
    }

    // Generated and contractual swaps use the same TSR equations. Keep the
    // requested endpoints separate from dates rolled by the target calendar.
    #[allow(clippy::too_many_arguments)]
    fn resolve_section<
        T: Real,
        Fb: YieldTermStructure<T> + ?Sized,
        Ft: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        exercise: Date,
        effective_date: Date,
        maturity_date: Date,
        contract: Option<&DatedIborSwap>,
        base_market: &IndexMarket<'_, Fb>,
        target_market: &IndexMarket<'_, Ft>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<TenorSwaptionSection<T>, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let dref = discount.reference_date();
            if exercise <= base_market.as_of
                || exercise <= target_market.as_of
                || exercise <= self.vol_reference
            {
                return Err(TenorVolError::NonFutureFixing(exercise));
            }
            if exercise < dref || effective_date < exercise {
                return Err(TenorVolError::SeasonedSwap);
            }
            if maturity_date <= effective_date {
                return Err(TenorVolError::InvalidIndex);
            }
            let expiry_time =
                self.vol_clock
                    .year_fraction(self.vol_reference, exercise, None, None);
            if !expiry_time.is_finite() || expiry_time <= 0. {
                return Err(TenorVolError::NonFutureFixing(exercise));
            }
            let swap_length = rounded_swap_length(effective_date, maturity_date)?.max(1. / 12.);
            let generated;
            let target_swap = if let Some(swap) = contract {
                swap
            } else {
                generated = self.unit_swap(
                    effective_date,
                    maturity_date,
                    &self.target_index,
                    self.target_fixed_tenor,
                    &self.target_fixed_dc,
                )?;
                &generated
            };
            let fixed_leg = target_swap.fixed_leg();
            if fixed_leg.is_empty()
                || fixed_leg[0].accrual_start < target_market.as_of
                || fixed_leg[0].accrual_start < dref
            {
                return Err(TenorVolError::SeasonedSwap);
            }
            let (pay_targ_fixed, pay_targ_float) = self.payments(&self.target_index);
            let irregular = contract.is_some() && self.allow_irregular_payment_lags;
            for f in fixed_leg {
                if !f.fraction.is_finite() || f.fraction <= 0. {
                    return Err(TenorVolError::InvalidAccrual);
                }
                let valid = if irregular {
                    f.payment_date >= f.accrual_start && f.payment_date >= dref
                } else {
                    f.payment_date == pay_targ_fixed.pay(f.accrual_end)?
                };
                if !valid {
                    return Err(TenorVolError::UnsupportedPaymentLag);
                }
            }
            let flt = target_swap.floating_leg();
            let first = flt.first().ok_or(TenorVolError::InvalidIndex)?;
            let mut start_bond = pay_targ_float.pay(first.accrual_start())?;
            if irregular {
                start_bond = start_bond.min(first.payment_date());
            }
            let ibor_targ = TenorIborLegCashFlows::resolve_telescoping(
                flt,
                &vec![1.; flt.len()],
                start_bond,
                (!irregular).then_some(pay_targ_float),
                target_market,
                discount,
                discount_clock,
                self.spread_mode,
            )?;

            let base_swap = self.unit_swap(
                effective_date,
                maturity_date,
                &self.base_index,
                self.base_fixed_tenor,
                &self.base_fixed_dc,
            )?;
            let (_, pay_base_float) = self.payments(&self.base_index);
            let val_dates = SwapValuationDates {
                settlement: dref.max(base_market.as_of).max(target_market.as_of),
                npv_date: dref,
                include_settlement_payments: false,
            };
            let bv = base_swap.price(
                base_market,
                discount,
                discount_clock,
                val_dates,
                T::zero(),
                T::one(),
                T::zero(),
            )?;
            let fv = target_swap.price(
                target_market,
                discount,
                discount_clock,
                val_dates,
                T::zero(),
                T::one(),
                T::zero(),
            )?;
            let notional = target_swap.notional();
            let float_sign = if target_swap.side() == SwapType::Payer {
                1.0
            } else {
                -1.0
            };
            let final_fixed_annuity = fv.fixed_annuity / notional;
            let targ_float_pv = fv.floating_leg_npv * float_sign / notional;

            let s_b = bv.fair_fixed_rate.ok_or(TenorVolError::InvalidAnnuity)?;
            let s_f = fv.fair_fixed_rate.ok_or(TenorVolError::InvalidAnnuity)?;
            if !bv.fixed_annuity.all_lanes_finite()
                || bv.fixed_annuity.val() <= 0.
                || !final_fixed_annuity.all_lanes_finite()
                || final_fixed_annuity.val() <= 0.
            {
                return Err(TenorVolError::InvalidAnnuity);
            }
            let s_t = targ_float_pv / bv.fixed_annuity;
            let c = bv.fixed_annuity / final_fixed_annuity;
            if !s_t.all_lanes_finite() || !c.all_lanes_finite() || c.val() <= 0. {
                return Err(TenorVolError::InvalidAnnuity);
            }

            let cfs_base = TenorSwapCashFlows::from_swap(
                &base_swap,
                pay_base_float,
                base_market,
                discount,
                discount_clock,
                self.spread_mode,
            )?;

            let (u, v, lambda, slope) = cfs_base.tsr_coefficients(&ibor_targ)?;

            Ok(TenorSwaptionSection {
                exercise,
                effective_date,
                maturity_date,
                expiry_time,
                swap_length,
                swap_rate_base: s_b,
                swap_rate_target: s_t,
                swap_rate_final: s_f,
                base_fixed_annuity: bv.fixed_annuity,
                final_fixed_annuity,
                u,
                v,
                lambda,
                slope,
                annuity_scaling: c,
            })
        })
    }

    /// Price a `DatedEuropeanSwaption` on the target index using transported normal
    /// volatility quotes for future exercises while delegating expired/same-day
    /// exercises to `DatedEuropeanSwaption::price`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_swaption<
        T: Real,
        Fb: YieldTermStructure<T> + ?Sized,
        Ft: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedEuropeanSwaption<T>,
        target_swap: &DatedIborSwap,
        base_market: &IndexMarket<'_, Fb>,
        target_market: &IndexMarket<'_, Ft>,
        discount: &D,
        discount_clock: &DayCounter,
        include_exercise_today: bool,
        base_smile: impl FnOnce(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, TenorVolError>,
    ) -> Result<DatedSwaptionValue<T>, TenorVolError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if target_swap != swaption.underlying_swap() {
                return Err(TenorVolError::InvalidIndex);
            }
            let mut transport_err: Option<TenorVolError> = None;
            let res = swaption.price(
                target_market,
                discount,
                discount_clock,
                self.vol_reference,
                &self.vol_clock,
                include_exercise_today,
                |q| {
                    let sec = match self.section_for_swap(
                        q.exercise,
                        target_swap,
                        base_market,
                        target_market,
                        discount,
                        discount_clock,
                    ) {
                        Ok(s) => s,
                        Err(e) => {
                            transport_err = Some(e);
                            return Err(DatedSwaptionError::InvalidValue);
                        }
                    };
                    match sec.quote(q.strike, self.strike_mode, base_smile) {
                        Ok(quote) => Ok(quote),
                        Err(e) => {
                            transport_err = Some(e);
                            Err(DatedSwaptionError::InvalidValue)
                        }
                    }
                },
            );
            if let Some(e) = transport_err {
                return Err(e);
            }
            Ok(res?)
        })
    }
}
