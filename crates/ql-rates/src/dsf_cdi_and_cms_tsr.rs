//! Deliverable Swap Futures (`DSF`), Brazilian `CDI` Business/252 overnight coupons & swaps,
//! and Duration-Adjusted CMS Terminal Swap Rate (`TSR`) pricers:
//! - [`DeliverableSwapFuture`] & [`DeliverableSwapFutureTrade`]: OpenGamma `Strata`
//!   `DiscountingDsfProductPricer` / `DiscountingDsfTradePricer` receiver-swap normalization with
//!   optional exact [`IrLgm1fParametrization`] daily-margining futures-vs-forward convexity.
//! - [`BrlCdiOvernightCoupon`] & [`BrlCdiSwap`]: ANBIMA Business/252 Brazilian CDI compounding
//!   (`QuantExt::BRLCdiCouponPricer`, `QuantExt::BRLCdiSwap`) combining historical fixings with
//!   telescopic/daily forward discounting and closed-form `fair_fixed_rate`.
//! - [`DurationAdjustedCmsCoupon`] & [`TsrDurationAdjustedCmsPricer`]: duration-adjusted CMS
//!   coupons (`QuantExt::DurationAdjustedCmsCoupon`, `DurationAdjustedCmsCouponTsrPricer`) under
//!   linear and exponential TSR annuity mappings over Normal or Shifted-SABR swaption smiles.

use crate::g2::decay_ratio;
use crate::quadrature::gauss_legendre;
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_instruments::SwapType;
use ql_models::IrLgm1fParametrization;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, TimeError,
};
use ql_vol::{AdSabrSmile, OptionletModel, bachelier_price, normal_sabr_vol};
use std::sync::Arc;
use thiserror::Error;

/// Errors returned by DSF, BRL CDI, and Duration-Adjusted CMS TSR pricers.
#[derive(Debug, Error)]
pub enum DsfCdiCmsError {
    #[error("invalid instrument or pricer terms: {0}")]
    InvalidTerms(&'static str),
    #[error("invalid schedule, valuation, or curve dates: {0}")]
    InvalidDates(&'static str),
    #[error("missing historical fixing on {0:?}")]
    MissingFixing(Date),
    #[error("non-finite, non-positive, or singular numerical value: {0}")]
    Numerical(&'static str),
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Optionlet(#[from] ql_vol::OptionletError),
    #[error(transparent)]
    Vol(#[from] ql_vol::VolError),
}

// =============================================================================
// Shared Curve & LGM1F Helpers
// =============================================================================

#[inline]
fn req_dates(ok: bool, msg: &'static str) -> Result<(), DsfCdiCmsError> {
    if ok {
        Ok(())
    } else {
        Err(DsfCdiCmsError::InvalidDates(msg))
    }
}

#[inline]
fn req_terms(ok: bool, msg: &'static str) -> Result<(), DsfCdiCmsError> {
    if ok {
        Ok(())
    } else {
        Err(DsfCdiCmsError::InvalidTerms(msg))
    }
}

#[inline]
fn req_num(ok: bool, msg: &'static str) -> Result<(), DsfCdiCmsError> {
    if ok {
        Ok(())
    } else {
        Err(DsfCdiCmsError::Numerical(msg))
    }
}

fn forward_schedule(
    start: Date,
    end: Date,
    tenor: Period,
    cal: Arc<BitsetCalendar>,
    conv: BusinessDayConvention,
) -> Result<ql_time::Schedule, DsfCdiCmsError> {
    Ok(ScheduleBuilder::new(start, end, tenor, cal)
        .convention(conv)
        .termination_convention(conv)
        .rule(DateGenerationRule::Forward)
        .try_build()?)
}

#[inline]
fn checked_df<T: Real>(
    curve: &(impl YieldTermStructure<T> + ?Sized),
    t: f64,
    label: &'static str,
) -> Result<T, DsfCdiCmsError> {
    req_dates(t.is_finite() && t >= 0.0, label)?;
    let df = curve.discount_factor(t);
    req_num(df.all_lanes_finite() && df.val() > 0.0, label)?;
    Ok(df)
}

#[inline]
fn curve_time(ref_date: Date, target: Date, clock: &DayCounter) -> Result<f64, DsfCdiCmsError> {
    req_dates(target >= ref_date, "target precedes curve reference")?;
    let t = clock.year_fraction(ref_date, target, None, None);
    req_dates(t.is_finite() && t >= 0.0, "invalid curve year fraction")?;
    Ok(t)
}

/// Exact integrated LGM1F futures-vs-forward state mean shift
/// $\Delta\mu(T_d) = \int_0^{T_d} \bigl(H(T_d) - H(u)\bigr)\alpha(u)^2\,du \ge 0$.
pub fn lgm1f_futures_mean_shift<T: Real>(
    lgm: &IrLgm1fParametrization<T>,
    t_delivery: f64,
) -> Result<T, DsfCdiCmsError> {
    TapeScope::rollback_on_err(|| {
        req_dates(
            t_delivery.is_finite() && t_delivery >= 0.0,
            "delivery time must be >= 0",
        )?;
        if t_delivery <= 0.0 {
            return Ok(T::zero());
        }
        let h_td = lgm.h(t_delivery);
        let mut pts = Vec::with_capacity(lgm.knot_times().len() + 2);
        pts.push(0.0);
        pts.extend(
            lgm.knot_times()
                .iter()
                .copied()
                .filter(|&k| k > 0.0 && k < t_delivery),
        );
        pts.push(t_delivery);

        let gl = gauss_legendre(16);
        let mut total = T::zero();
        for seg in pts.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            if b <= a {
                continue;
            }
            let n_sub = ((b - a) / 5.0).ceil().max(1.0) as usize;
            let step = (b - a) / (n_sub as f64);
            for s in 0..n_sub {
                let lo = a + (s as f64) * step;
                let hi = if s + 1 == n_sub { b } else { lo + step };
                let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
                let mut acc = T::zero();
                for (&x, &w) in gl.nodes().iter().zip(gl.weights().iter()) {
                    let u = mid + half * x;
                    let a_u = lgm.alpha(u);
                    acc += (h_td - lgm.h(u)) * a_u * a_u * w;
                }
                total += acc * half;
            }
        }
        req_num(total.all_lanes_finite(), "non-finite LGM shift")?;
        Ok(total)
    })
}

// =============================================================================
// 1. Deliverable Swap Futures (OpenGamma Strata + LGM1F Futures Convexity)
// =============================================================================

/// Single fixed-leg coupon of a [`DeliverableSwapFuture`] underlying swap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DsfFixedCoupon {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub accrual_fraction: f64,
}

/// Single floating-leg coupon of a [`DeliverableSwapFuture`] underlying swap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DsfFloatingCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub fixing_start: Date,
    pub fixing_end: Date,
    pub payment_date: Date,
    pub accrual_fraction: f64,
    pub index_accrual_fraction: f64,
    pub spread: T,
}

/// Valuation output for [`DeliverableSwapFuture`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DsfPriceResult<T: Real = f64> {
    /// Strata discounting decimal price $1 + V_{\text{swap}}(0)/(N_{\text{swap}} P_d(0, T_d))$.
    pub decimal_price_disc: T,
    /// LGM1F daily-margining futures-vs-forward convexity adjustment
    /// $\mathbb{E}^{\mathbb{Q}}[V_{\text{swap}}(T_d)/N_{\text{swap}}]
    /// - \mathbb{E}^{\mathbb{Q}^{T_d}}[V_{\text{swap}}(T_d)/N_{\text{swap}}]$ (zero without LGM).
    pub convexity_adjustment: T,
    /// Final decimal futures price (`decimal_price_disc + convexity_adjustment`).
    pub decimal_price: T,
    /// Quoted exchange price (`100.0 * decimal_price`, e.g., `100.182` for `1.00182`).
    pub quoted_price: T,
    /// Underlying swap present value $V_{\text{swap}}(0)$ on `swap_notional`.
    pub swap_pv: T,
    /// Discount factor $P_d(0, T_d)$ to the delivery date.
    pub delivery_discount_factor: T,
    /// Daily margin index `decimal_price * contract_notional`.
    pub margin_index: T,
}

/// Trade valuation output for [`DeliverableSwapFutureTrade`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DsfTradeValuation<T: Real = f64> {
    pub price_result: DsfPriceResult<T>,
    pub reference_price: T,
    pub present_value: T,
}

/// Deliverable Swap Future (`Strata` `ResolvedDsf` + optional LGM1F convexity).
///
/// By CME/Strata convention (`is_receiver = true`), the long futures holder delivers into a
/// **receiver** fixed-vs-floating swap (receives `fixed_rate`, pays floating). The decimal price
/// is normalized so `swap_notional` cancels cleanly:
/// $$F_{\text{disc}} = 1 + \frac{V_{\text{swap}}(0)}{N_{\text{swap}}\,P_d(0, T_d)},$$
/// where `1.00182` corresponds to a `100.182` quoted futures price.
#[derive(Clone, Debug, PartialEq)]
pub struct DeliverableSwapFuture<T: Real = f64> {
    pub delivery_date: Date,
    pub last_trade_date: Option<Date>,
    pub contract_notional: T,
    pub swap_notional: T,
    pub fixed_rate: T,
    pub is_receiver: bool,
    pub fixed_coupons: Vec<DsfFixedCoupon>,
    pub floating_coupons: Vec<DsfFloatingCoupon<T>>,
}

impl<T: Real> DeliverableSwapFuture<T> {
    /// Construct a validated [`DeliverableSwapFuture`] from explicit fixed and floating coupons.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        delivery_date: Date,
        last_trade_date: Option<Date>,
        contract_notional: T,
        swap_notional: T,
        fixed_rate: T,
        is_receiver: bool,
        fixed_coupons: Vec<DsfFixedCoupon>,
        floating_coupons: Vec<DsfFloatingCoupon<T>>,
    ) -> Result<Self, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            if let Some(ltd) = last_trade_date
                && ltd > delivery_date
            {
                return Err(DsfCdiCmsError::InvalidDates(
                    "DSF last_trade_date must be <= delivery_date",
                ));
            }
            if !contract_notional.all_lanes_finite()
                || contract_notional.val() <= 0.0
                || !swap_notional.all_lanes_finite()
                || swap_notional.val() <= 0.0
                || !fixed_rate.all_lanes_finite()
            {
                return Err(DsfCdiCmsError::InvalidTerms(
                    "DSF notionals must be finite and positive; fixed_rate must be finite",
                ));
            }
            if fixed_coupons.is_empty() || floating_coupons.is_empty() {
                return Err(DsfCdiCmsError::InvalidTerms(
                    "DSF underlying swap requires non-empty fixed and floating legs",
                ));
            }
            let bad_fixed = fixed_coupons.iter().any(|c| {
                c.accrual_start < delivery_date
                    || c.accrual_start >= c.accrual_end
                    || c.payment_date < delivery_date
                    || !c.accrual_fraction.is_finite()
                    || c.accrual_fraction <= 0.0
            });
            let bad_float = floating_coupons.iter().any(|c| {
                c.accrual_start < delivery_date
                    || c.accrual_start >= c.accrual_end
                    || c.fixing_start < delivery_date
                    || c.fixing_start >= c.fixing_end
                    || c.payment_date < delivery_date
                    || !c.accrual_fraction.is_finite()
                    || c.accrual_fraction <= 0.0
                    || !c.index_accrual_fraction.is_finite()
                    || c.index_accrual_fraction <= 0.0
                    || !c.spread.all_lanes_finite()
            });
            if bad_fixed || bad_float {
                return Err(DsfCdiCmsError::InvalidDates(
                    "invalid DSF coupon dates or accruals",
                ));
            }
            Ok(Self {
                delivery_date,
                last_trade_date,
                contract_notional,
                swap_notional,
                fixed_rate,
                is_receiver,
                fixed_coupons,
                floating_coupons,
            })
        })
    }

    /// Build a standard receiver (default CME/Strata) or payer DSF from vanilla swap schedules.
    #[allow(clippy::too_many_arguments)]
    pub fn from_vanilla_terms(
        delivery_date: Date,
        maturity_date: Date,
        last_trade_date: Option<Date>,
        contract_notional: T,
        swap_notional: T,
        fixed_rate: T,
        fixed_period: Period,
        float_period: Period,
        fixed_dc: &DayCounter,
        float_dc: &DayCounter,
        calendar: &BitsetCalendar,
        convention: BusinessDayConvention,
        float_spread: T,
        is_receiver: bool,
    ) -> Result<Self, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            req_dates(delivery_date < maturity_date, "maturity <= delivery")?;
            let cal_arc = Arc::new(calendar.clone());
            let fixed_sched = forward_schedule(
                delivery_date,
                maturity_date,
                fixed_period,
                Arc::clone(&cal_arc),
                convention,
            )?;
            let float_sched = forward_schedule(
                delivery_date,
                maturity_date,
                float_period,
                cal_arc,
                convention,
            )?;

            let fixed_coupons: Vec<DsfFixedCoupon> = fixed_sched
                .dates()
                .windows(2)
                .map(|w| DsfFixedCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    payment_date: w[1],
                    accrual_fraction: fixed_dc.year_fraction(w[0], w[1], None, None),
                })
                .collect();

            let floating_coupons: Vec<DsfFloatingCoupon<T>> = float_sched
                .dates()
                .windows(2)
                .map(|w| {
                    let tau = float_dc.year_fraction(w[0], w[1], None, None);
                    DsfFloatingCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        fixing_start: w[0],
                        fixing_end: w[1],
                        payment_date: w[1],
                        accrual_fraction: tau,
                        index_accrual_fraction: tau,
                        spread: float_spread,
                    }
                })
                .collect();

            Self::new(
                delivery_date,
                last_trade_date,
                contract_notional,
                swap_notional,
                fixed_rate,
                is_receiver,
                fixed_coupons,
                floating_coupons,
            )
        })
    }

    /// Daily margin index `decimal_price * contract_notional` (`DiscountingDsfProductPricer::marginIndex`).
    #[inline]
    pub fn margin_index(&self, decimal_price: T) -> T {
        decimal_price * self.contract_notional
    }

    /// Strata discounting price (zero futures convexity adjustment).
    pub fn price_discounting<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        curve_clock: &DayCounter,
    ) -> Result<DsfPriceResult<T>, DsfCdiCmsError> {
        self.price(as_of, discount_curve, forward_curve, curve_clock, None)
    }

    /// Price with exact LGM1F daily-margining futures-vs-forward convexity adjustment.
    pub fn price_with_lgm<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        curve_clock: &DayCounter,
        lgm: &IrLgm1fParametrization<T>,
    ) -> Result<DsfPriceResult<T>, DsfCdiCmsError> {
        self.price(as_of, discount_curve, forward_curve, curve_clock, Some(lgm))
    }

    /// Unified DSF product pricer with optional LGM1F futures convexity adjustment.
    ///
    /// Under $\mathbb{Q}$ (continuous daily margining), the Gaussian LGM state at delivery $T_d$
    /// has mean $\mu_{\mathbb{Q}}(T_d) = \mu_{\mathbb{Q}^{T_d}}(T_d) + \Delta\mu(T_d)$ with
    /// $\Delta\mu(T_d) = \int_0^{T_d} (H(T_d) - H(u))\alpha(u)^2\,du \ge 0$ and unchanged variance
    /// $\zeta(T_d)$. Every exponential-affine bond expectation $\mathbb{E}[e^{-\alpha z_{T_d}}]$
    /// under $\mathbb{Q}$ therefore scales relative to $\mathbb{Q}^{T_d}$ by exact factor
    /// $\exp(-\alpha \Delta\mu(T_d))$.
    pub fn price<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        curve_clock: &DayCounter,
        lgm: Option<&IrLgm1fParametrization<T>>,
    ) -> Result<DsfPriceResult<T>, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            let (d_ref, f_ref) = (
                discount_curve.reference_date(),
                forward_curve.reference_date(),
            );
            req_dates(
                as_of >= d_ref && as_of >= f_ref && self.delivery_date >= as_of,
                "invalid DSF dates",
            )?;
            let df_d_asof =
                checked_df(discount_curve, curve_time(d_ref, as_of, curve_clock)?, "df")?;
            let df_f_asof =
                checked_df(forward_curve, curve_time(f_ref, as_of, curve_clock)?, "fwd")?;
            let df_d = |d: Date| -> Result<T, DsfCdiCmsError> {
                Ok(checked_df(
                    discount_curve,
                    curve_time(d_ref, d, curve_clock)?,
                    "disc df",
                )? / df_d_asof)
            };
            let df_f = |d: Date| -> Result<T, DsfCdiCmsError> {
                Ok(
                    checked_df(forward_curve, curve_time(f_ref, d, curve_clock)?, "fwd df")?
                        / df_f_asof,
                )
            };
            let p_disc_deliv = df_d(self.delivery_date)?;
            let sign = if self.is_receiver {
                T::one()
            } else {
                -T::one()
            };
            let lgm_ctx = match lgm {
                Some(model) => {
                    let t_d = curve_time(as_of, self.delivery_date, curve_clock)?;
                    if t_d > 0.0 {
                        Some((model, model.h(t_d), lgm1f_futures_mean_shift(model, t_d)?))
                    } else {
                        None
                    }
                }
                None => None,
            };

            let (mut pv_fix_unit, mut pv_flt_unit) = (T::zero(), T::zero());
            let (mut fwd_fix_unit, mut fut_fix_unit) = (T::zero(), T::zero());
            let (mut fwd_flt_unit, mut fut_flt_unit) = (T::zero(), T::zero());

            for c in &self.fixed_coupons {
                let cf_pv = self.fixed_rate * c.accrual_fraction * df_d(c.payment_date)?;
                pv_fix_unit += cf_pv;
                if let Some((model, h_d, delta_mu)) = lgm_ctx {
                    let base = cf_pv / p_disc_deliv;
                    let alpha_p = model.h(curve_time(as_of, c.payment_date, curve_clock)?) - h_d;
                    fwd_fix_unit += base;
                    fut_fix_unit += base * (-alpha_p * delta_mu).exp();
                }
            }

            for c in &self.floating_coupons {
                let (p_fs, p_fe, p_dp) = (
                    df_f(c.fixing_start)?,
                    df_f(c.fixing_end)?,
                    df_d(c.payment_date)?,
                );
                let fwd_rate = (p_fs / p_fe - T::one()) / c.index_accrual_fraction;
                pv_flt_unit += (fwd_rate + c.spread) * c.accrual_fraction * p_dp;

                if let Some((model, h_d, delta_mu)) = lgm_ctx {
                    let t_s = curve_time(as_of, c.fixing_start, curve_clock)?;
                    let t_e = curve_time(as_of, c.fixing_end, curve_clock)?;
                    let t_p = curve_time(as_of, c.payment_date, curve_clock)?;
                    let (h_s, h_e, h_p) = (model.h(t_s), model.h(t_e), model.h(t_p));
                    let delay = ((h_e - h_s) * (h_e - h_p) * model.zeta(t_s)).exp();
                    let scale = c.accrual_fraction / c.index_accrual_fraction;
                    let ratio_fwd = (p_fs / p_fe) * (p_dp / p_disc_deliv) * delay * scale;
                    let ratio_fut = ratio_fwd * (-((h_p - h_e) + (h_s - h_d)) * delta_mu).exp();
                    let const_fwd = (c.spread - T::from_f64(1.0 / c.index_accrual_fraction))
                        * c.accrual_fraction
                        * (p_dp / p_disc_deliv);
                    let const_fut = const_fwd * (-(h_p - h_d) * delta_mu).exp();
                    fwd_flt_unit += ratio_fwd + const_fwd;
                    fut_flt_unit += ratio_fut + const_fut;
                }
            }

            let pv_swap_unit = sign * (pv_fix_unit - pv_flt_unit);
            let swap_pv = self.swap_notional * pv_swap_unit;
            let decimal_price_disc = T::one() + pv_swap_unit / p_disc_deliv;
            let convexity_adjustment = if lgm_ctx.is_some() {
                sign * ((fut_fix_unit - fut_flt_unit) - (fwd_fix_unit - fwd_flt_unit))
            } else {
                T::zero()
            };

            let decimal_price = decimal_price_disc + convexity_adjustment;
            let quoted_price = decimal_price * 100.0;
            let margin_index = self.margin_index(decimal_price);

            if !decimal_price.all_lanes_finite()
                || !convexity_adjustment.all_lanes_finite()
                || !swap_pv.all_lanes_finite()
                || !margin_index.all_lanes_finite()
            {
                return Err(DsfCdiCmsError::Numerical("non-finite DSF valuation"));
            }

            Ok(DsfPriceResult {
                decimal_price_disc,
                convexity_adjustment,
                decimal_price,
                quoted_price,
                swap_pv,
                delivery_discount_factor: p_disc_deliv,
                margin_index,
            })
        })
    }
}

/// Deliverable Swap Future trade (`Strata` `ResolvedDsfTrade` / `DiscountingDsfTradePricer`).
#[derive(Clone, Debug, PartialEq)]
pub struct DeliverableSwapFutureTrade<T: Real = f64> {
    pub future: DeliverableSwapFuture<T>,
    pub quantity: T,
    pub trade_date: Option<Date>,
    pub trade_price: Option<T>,
}

impl<T: Real> DeliverableSwapFutureTrade<T> {
    /// Resolve the margining reference price: `trade_price` on `trade_date`, else `last_settlement_price`.
    pub fn reference_price(
        &self,
        as_of: Date,
        last_settlement_price: T,
    ) -> Result<T, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            let ref_p = match (self.trade_date, self.trade_price) {
                (Some(td), Some(tp)) if td == as_of => tp,
                _ => last_settlement_price,
            };
            if !ref_p.all_lanes_finite() || !self.quantity.all_lanes_finite() {
                return Err(DsfCdiCmsError::InvalidTerms(
                    "DSF reference price and quantity must be finite",
                ));
            }
            Ok(ref_p)
        })
    }

    /// Trade present value `(price - reference_price) * contract_notional * quantity`.
    pub fn present_value<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        last_settlement_price: T,
        discount_curve: &D,
        forward_curve: &F,
        curve_clock: &DayCounter,
        lgm: Option<&IrLgm1fParametrization<T>>,
    ) -> Result<DsfTradeValuation<T>, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            let reference_price = self.reference_price(as_of, last_settlement_price)?;
            let price_result =
                self.future
                    .price(as_of, discount_curve, forward_curve, curve_clock, lgm)?;
            let pv = (self.future.margin_index(price_result.decimal_price)
                - self.future.margin_index(reference_price))
                * self.quantity;
            if !pv.all_lanes_finite() {
                return Err(DsfCdiCmsError::Numerical("non-finite DSF trade PV"));
            }
            Ok(DsfTradeValuation {
                price_result,
                reference_price,
                present_value: pv,
            })
        })
    }
}

// =============================================================================
// 2. Brazilian CDI Business/252 Overnight Coupon & Swap (QuantExt)
// =============================================================================

/// Collect the ordered ANBIMA Business/252 fixing dates in `[start_date, end_date)` on `calendar`.
fn brl_cdi_business_days(
    start_date: Date,
    end_date: Date,
    calendar: &BitsetCalendar,
) -> Result<Vec<Date>, DsfCdiCmsError> {
    if start_date >= end_date {
        return Err(DsfCdiCmsError::InvalidDates(
            "BRL CDI period requires start_date < end_date",
        ));
    }
    let count = calendar.business_days_between_with(start_date, end_date, true, false);
    if count <= 0 {
        return Err(DsfCdiCmsError::InvalidDates(
            "BRL CDI period contains zero business days",
        ));
    }
    let n = count as usize;
    let mut days = Vec::with_capacity(n);
    let mut d = calendar.try_adjust(start_date, BusinessDayConvention::Following)?;
    for i in 0..n {
        if i != 0 {
            d = calendar.try_advance(
                d,
                Period::Days(1),
                BusinessDayConvention::Following,
                false,
            )?;
        }
        if d >= end_date {
            return Err(DsfCdiCmsError::InvalidDates(
                "BRL CDI business-day enumeration exceeded end_date",
            ));
        }
        days.push(d);
    }
    Ok(days)
}

/// Valuation output for [`BrlCdiOvernightCoupon`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrlCdiCouponValue<T: Real = f64> {
    /// Compounded daily factor $\prod_{j} (1 + r_j)^{1/252}$.
    pub compound_factor: T,
    /// Effective simple swaplet rate `gearing * (compound_factor - 1) / tau + spread`.
    pub swaplet_rate: T,
    /// Undiscounted coupon cashflow amount `notional * tau * swaplet_rate`.
    pub amount: T,
    /// Present value at `as_of` (zero if `payment_date <= as_of`).
    pub npv: T,
    /// Discount factor from `as_of` to `payment_date` (zero if already paid).
    pub payment_discount_factor: T,
    /// Business/252 accrual fraction `business_days / 252.0`.
    pub accrual_fraction: f64,
    pub business_days: usize,
    pub known_fixings: usize,
    pub projected_days: usize,
}

/// ANBIMA Business/252 Brazilian CDI overnight compounded coupon (`QuantExt::BRLCdiCouponPricer`).
///
/// Accrues daily factors $(1 + r_j)^{1/252}$ across all business days in `[start_date, end_date)`
/// on the supplied `BitsetCalendar`, combining historical CDI fixings prior to `as_of` (and
/// optionally on `as_of` if published) with telescopic or daily forward discount ratios
/// $P(0, t_{\text{rem\_start}})/P(0, t_{\text{end}})$ thereafter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrlCdiOvernightCoupon<T: Real = f64> {
    pub start_date: Date,
    pub end_date: Date,
    pub payment_date: Date,
    pub notional: T,
    pub gearing: T,
    pub spread: T,
    pub telescopic_value_dates: bool,
}

impl<T: Real> BrlCdiOvernightCoupon<T> {
    pub fn new(
        start_date: Date,
        end_date: Date,
        payment_date: Date,
        notional: T,
        gearing: T,
        spread: T,
        telescopic_value_dates: bool,
    ) -> Result<Self, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            if start_date >= end_date || payment_date < end_date {
                return Err(DsfCdiCmsError::InvalidDates(
                    "BRL CDI coupon requires start_date < end_date <= payment_date",
                ));
            }
            if !notional.all_lanes_finite()
                || notional.val() <= 0.0
                || !gearing.all_lanes_finite()
                || !spread.all_lanes_finite()
            {
                return Err(DsfCdiCmsError::InvalidTerms(
                    "BRL CDI coupon notional must be positive and terms finite",
                ));
            }
            Ok(Self {
                start_date,
                end_date,
                payment_date,
                notional,
                gearing,
                spread,
                telescopic_value_dates,
            })
        })
    }

    /// Evaluate the compounded CDI coupon rate, cashflow amount, and present value at `as_of`.
    pub fn evaluate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        mut historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Result<BrlCdiCouponValue<T>, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            let fixing_days = brl_cdi_business_days(self.start_date, self.end_date, calendar)?;
            let n = fixing_days.len();
            let tau = (n as f64) / 252.0;
            let day_dt = 1.0 / 252.0;

            if self.payment_date <= as_of {
                return Ok(BrlCdiCouponValue {
                    compound_factor: T::one(),
                    swaplet_rate: T::zero(),
                    amount: T::zero(),
                    npv: T::zero(),
                    payment_discount_factor: T::zero(),
                    accrual_fraction: tau,
                    business_days: n,
                    known_fixings: 0,
                    projected_days: 0,
                });
            }

            let mut compound_factor = T::one();
            let mut i = 0usize;

            let apply_fixing = |cf: &mut T, r: T| -> Result<(), DsfCdiCmsError> {
                if !r.all_lanes_finite() || r.val() <= -1.0 {
                    return Err(DsfCdiCmsError::Numerical(
                        "BRL CDI fixing must be finite and > -1",
                    ));
                }
                *cf *= (T::one() + r).powf(day_dt);
                Ok(())
            };
            while i < n && fixing_days[i] < as_of {
                let d = fixing_days[i];
                let r = historical_fixing(d).ok_or(DsfCdiCmsError::MissingFixing(d))?;
                apply_fixing(&mut compound_factor, r)?;
                i += 1;
            }
            if i < n
                && fixing_days[i] == as_of
                && let Some(r) = historical_fixing(fixing_days[i])
            {
                apply_fixing(&mut compound_factor, r)?;
                i += 1;
            }

            let (known_fixings, projected_days) = (i, n - i);
            if i < n {
                let f_ref = forward_curve.reference_date();
                if f_ref > fixing_days[i] {
                    return Err(DsfCdiCmsError::InvalidDates(
                        "forward curve reference_date exceeds remaining CDI start date",
                    ));
                }
                let end_value_date =
                    calendar.try_adjust(self.end_date, BusinessDayConvention::Following)?;
                if self.telescopic_value_dates {
                    let df_s = checked_df(
                        forward_curve,
                        curve_time(f_ref, fixing_days[i], curve_clock)?,
                        "CDI start df",
                    )?;
                    let df_e = checked_df(
                        forward_curve,
                        curve_time(f_ref, end_value_date, curve_clock)?,
                        "CDI end df",
                    )?;
                    compound_factor *= df_s / df_e;
                } else {
                    for k in i..n {
                        let d_next = if k + 1 < n {
                            fixing_days[k + 1]
                        } else {
                            end_value_date
                        };
                        let df_k = checked_df(
                            forward_curve,
                            curve_time(f_ref, fixing_days[k], curve_clock)?,
                            "CDI daily start df",
                        )?;
                        let df_n = checked_df(
                            forward_curve,
                            curve_time(f_ref, d_next, curve_clock)?,
                            "CDI daily end df",
                        )?;
                        compound_factor *= df_k / df_n;
                    }
                }
            }

            let raw_rate = (compound_factor - T::one()) / tau;
            let swaplet_rate = self.gearing * raw_rate + self.spread;
            let amount =
                self.notional * (self.gearing * (compound_factor - T::one()) + self.spread * tau);
            let payment_discount_factor = if self.payment_date <= as_of {
                T::zero()
            } else {
                let d_ref = discount_curve.reference_date();
                if as_of < d_ref {
                    return Err(DsfCdiCmsError::InvalidDates(
                        "as_of precedes discount curve reference_date",
                    ));
                }
                checked_df(
                    discount_curve,
                    curve_time(d_ref, self.payment_date, curve_clock)?,
                    "CDI payment df",
                )? / checked_df(
                    discount_curve,
                    curve_time(d_ref, as_of, curve_clock)?,
                    "CDI as_of df",
                )?
            };
            let npv = amount * payment_discount_factor;

            if ![compound_factor, swaplet_rate, amount, npv]
                .iter()
                .all(|v| v.all_lanes_finite())
            {
                return Err(DsfCdiCmsError::Numerical(
                    "non-finite BRL CDI coupon result",
                ));
            }

            Ok(BrlCdiCouponValue {
                compound_factor,
                swaplet_rate,
                amount,
                npv,
                payment_discount_factor,
                accrual_fraction: tau,
                business_days: n,
                known_fixings,
                projected_days,
            })
        })
    }
}

/// Valuation output for [`BrlCdiSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrlCdiSwapValue<T: Real = f64> {
    pub npv: T,
    pub fixed_leg_npv: T,
    pub overnight_leg_npv: T,
    /// Fixed-leg PV change for a +1bp shift in `fixed_rate` (exact `QuantExt::BRLCdiSwap::fixedLegBPS`).
    pub fixed_leg_bps: T,
    /// Closed-form par fixed rate yielding `npv == 0` (exact `QuantExt::BRLCdiSwap::fairRate`).
    pub fair_fixed_rate: T,
    pub compound_factor: T,
    pub overnight_swaplet_rate: T,
    pub accrual_fraction: f64,
    pub business_days: usize,
    pub known_fixings: usize,
    pub projected_days: usize,
    pub payment_discount_factor: T,
}

/// Standard single-payment Brazilian Pre–DI (`BRL CDI`) swap (`QuantExt::BRLCdiSwap`).
///
/// Fixed leg pays $N \bigl((1 + K)^{n_{\text{bus}}/252} - 1\bigr)$ at `payment_date`; floating leg
/// pays compounded ANBIMA Business/252 overnight CDI (plus optional `spread`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrlCdiSwap<T: Real = f64> {
    pub swap_type: SwapType,
    pub notional: T,
    pub start_date: Date,
    pub end_date: Date,
    pub payment_date: Date,
    pub fixed_rate: T,
    pub spread: T,
    pub telescopic_value_dates: bool,
}

impl<T: Real> BrlCdiSwap<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        swap_type: SwapType,
        notional: T,
        start_date: Date,
        end_date: Date,
        payment_date: Date,
        fixed_rate: T,
        spread: T,
        telescopic_value_dates: bool,
    ) -> Result<Self, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            if start_date >= end_date || payment_date < end_date {
                return Err(DsfCdiCmsError::InvalidDates(
                    "BRL CDI swap requires start_date < end_date <= payment_date",
                ));
            }
            if !notional.all_lanes_finite()
                || notional.val() <= 0.0
                || !fixed_rate.all_lanes_finite()
                || fixed_rate.val() <= -1.0
                || !spread.all_lanes_finite()
            {
                return Err(DsfCdiCmsError::InvalidTerms(
                    "BRL CDI swap notional must be positive, fixed_rate > -1, spread finite",
                ));
            }
            Ok(Self {
                swap_type,
                notional,
                start_date,
                end_date,
                payment_date,
                fixed_rate,
                spread,
                telescopic_value_dates,
            })
        })
    }

    /// Evaluate full swap analytics (`npv`, `fixed_leg_bps`, closed-form `fair_fixed_rate`).
    pub fn evaluate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Result<BrlCdiSwapValue<T>, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            let coupon = BrlCdiOvernightCoupon::new(
                self.start_date,
                self.end_date,
                self.payment_date,
                self.notional,
                T::one(),
                self.spread,
                self.telescopic_value_dates,
            )?;
            let cpn_val = coupon.evaluate(
                as_of,
                calendar,
                forward_curve,
                discount_curve,
                curve_clock,
                historical_fixing,
            )?;
            let tau = cpn_val.accrual_fraction;
            let df_pay = cpn_val.payment_discount_factor;
            let payer_fixed = match self.swap_type {
                SwapType::Payer => -T::one(),
                SwapType::Receiver => T::one(),
            };
            let fixed_base = (T::one() + self.fixed_rate).powf(tau);
            let fixed_leg_npv = payer_fixed * self.notional * (fixed_base - T::one()) * df_pay;
            let overnight_leg_npv = -payer_fixed * cpn_val.npv;
            let npv = fixed_leg_npv + overnight_leg_npv;
            let fixed_leg_bps = payer_fixed
                * df_pay
                * self.notional
                * ((T::one() + self.fixed_rate + T::from_f64(1.0e-4)).powf(tau) - fixed_base);

            let fair_fixed_rate = if self.payment_date <= as_of {
                T::zero()
            } else {
                let fair_gross = cpn_val.compound_factor + self.spread * tau;
                if !fair_gross.all_lanes_finite() || fair_gross.val() <= 0.0 {
                    return Err(DsfCdiCmsError::Numerical(
                        "non-positive gross floating factor for BRL CDI fair_fixed_rate",
                    ));
                }
                fair_gross.powf(1.0 / tau) - T::one()
            };
            if ![npv, fixed_leg_bps, fair_fixed_rate]
                .iter()
                .all(|v| v.all_lanes_finite())
            {
                return Err(DsfCdiCmsError::Numerical("non-finite BRL CDI swap result"));
            }

            Ok(BrlCdiSwapValue {
                npv,
                fixed_leg_npv,
                overnight_leg_npv,
                fixed_leg_bps,
                fair_fixed_rate,
                compound_factor: cpn_val.compound_factor,
                overnight_swaplet_rate: cpn_val.swaplet_rate,
                accrual_fraction: tau,
                business_days: cpn_val.business_days,
                known_fixings: cpn_val.known_fixings,
                projected_days: cpn_val.projected_days,
                payment_discount_factor: df_pay,
            })
        })
    }

    /// Convenience accessor returning swap NPV.
    pub fn npv<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        cal: &BitsetCalendar,
        fwd: &F,
        disc: &D,
        clock: &DayCounter,
        hist: impl FnMut(Date) -> Option<T>,
    ) -> Result<T, DsfCdiCmsError> {
        Ok(self.evaluate(as_of, cal, fwd, disc, clock, hist)?.npv)
    }

    /// Convenience accessor returning fixed-leg BPS.
    pub fn fixed_leg_bps<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        cal: &BitsetCalendar,
        fwd: &F,
        disc: &D,
        clock: &DayCounter,
        hist: impl FnMut(Date) -> Option<T>,
    ) -> Result<T, DsfCdiCmsError> {
        Ok(self
            .evaluate(as_of, cal, fwd, disc, clock, hist)?
            .fixed_leg_bps)
    }

    /// Convenience accessor returning exact closed-form par fixed rate.
    pub fn fair_fixed_rate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        cal: &BitsetCalendar,
        fwd: &F,
        disc: &D,
        clock: &DayCounter,
        hist: impl FnMut(Date) -> Option<T>,
    ) -> Result<T, DsfCdiCmsError> {
        Ok(self
            .evaluate(as_of, cal, fwd, disc, clock, hist)?
            .fair_fixed_rate)
    }
}

// =============================================================================
// 3. Duration-Adjusted CMS Coupon & TSR Pricer (QuantExt)
// =============================================================================

/// Compute `(D(S), (1 + S)^{-(duration + 1)})` for `duration >= 1`.
#[inline]
fn duration_sum_and_next_pow<T: Real>(
    swap_rate: T,
    duration: usize,
) -> Result<(T, T), DsfCdiCmsError> {
    let one_plus_s = T::one() + swap_rate;
    if one_plus_s.val() <= 0.0 {
        return Err(DsfCdiCmsError::Numerical(
            "duration adjustment requires swap_rate > -1",
        ));
    }
    let inv = T::one() / one_plus_s;
    let (mut power, mut sum) = (inv, T::zero());
    for _ in 0..duration {
        sum += power;
        power *= inv;
    }
    Ok((sum, power))
}

/// Exact duration adjustment factor:
/// $D(S) = 1$ if `duration == 0`, else $\sum_{i=1}^{d} (1 + S)^{-i}$ (exact $D(0) = d$).
pub fn cms_duration_adjustment<T: Real>(
    swap_rate: T,
    duration: usize,
) -> Result<T, DsfCdiCmsError> {
    TapeScope::rollback_on_err(|| {
        if !swap_rate.all_lanes_finite() {
            return Err(DsfCdiCmsError::Numerical("non-finite swap rate"));
        }
        if duration == 0 {
            return Ok(T::one());
        }
        Ok(duration_sum_and_next_pow(swap_rate, duration)?.0)
    })
}

/// Effective duration-adjusted CMS index rate $R(S) = S \cdot D(S)$ together with exact
/// first and second derivatives $(R(S), R'(S), R''(S))$.
pub fn duration_adjusted_rate_and_derivs<T: Real>(
    swap_rate: T,
    duration: usize,
) -> Result<(T, T, T), DsfCdiCmsError> {
    TapeScope::rollback_on_err(|| {
        if !swap_rate.all_lanes_finite() {
            return Err(DsfCdiCmsError::Numerical("non-finite swap rate"));
        }
        if duration == 0 {
            return Ok((swap_rate, T::one(), T::zero()));
        }
        let (d_sum, next_pow) = duration_sum_and_next_pow(swap_rate, duration)?;
        let inv = T::one() / (T::one() + swap_rate);
        let d_f = duration as f64;
        Ok((
            swap_rate * d_sum,
            next_pow * d_f,
            -(next_pow * inv) * (d_f * (d_f + 1.0)),
        ))
    })
}

/// Exact inverse $S^*(K) = R^{-1}(K)$ of $R(S) = S \cdot D(S)$ (`None` when $d \ge 1$ and $K \ge 1$).
fn invert_duration_adjusted_rate<T: Real>(effective_strike: T, duration: usize) -> Option<T> {
    if duration == 0 {
        return Some(effective_strike);
    }
    let one_minus_k = T::one() - effective_strike;
    if one_minus_k.val() <= 0.0 {
        return None;
    }
    Some(one_minus_k.powf(-1.0 / (duration as f64)) - T::one())
}

/// Fixed-leg coupon schedule entry of the CMS swap index underlying a [`DurationAdjustedCmsCoupon`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CmsUnderlyingSwapCoupon {
    pub payment_date: Date,
    pub accrual_fraction: f64,
}

/// Duration-adjusted CMS coupon (`QuantExt::DurationAdjustedCmsCoupon`).
///
/// Effective index fixing is $R(S) = S \cdot D(S)$ where $D(S) = 1$ for `duration == 0` and
/// $D(S) = \sum_{i=1}^{d} (1 + S)^{-i}$ otherwise. Coupon rate is `gearing * R(S) + spread`.
#[derive(Clone, Debug, PartialEq)]
pub struct DurationAdjustedCmsCoupon<T: Real = f64> {
    pub start_date: Date,
    pub end_date: Date,
    pub payment_date: Date,
    pub fixing_date: Date,
    pub swap_start_date: Date,
    pub swap_fixed_coupons: Vec<CmsUnderlyingSwapCoupon>,
    pub notional: T,
    pub accrual_fraction: f64,
    pub duration: usize,
    pub gearing: T,
    pub spread: T,
}

impl<T: Real> DurationAdjustedCmsCoupon<T> {
    /// Construct a validated [`DurationAdjustedCmsCoupon`] with an explicit underlying swap schedule.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        start_date: Date,
        end_date: Date,
        payment_date: Date,
        fixing_date: Date,
        swap_start_date: Date,
        swap_fixed_coupons: Vec<CmsUnderlyingSwapCoupon>,
        notional: T,
        accrual_fraction: f64,
        duration: usize,
        gearing: T,
        spread: T,
    ) -> Result<Self, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            req_dates(
                start_date < end_date
                    && payment_date > start_date
                    && fixing_date <= payment_date
                    && swap_start_date >= fixing_date,
                "invalid CMS dates",
            )?;
            req_terms(!swap_fixed_coupons.is_empty(), "empty CMS swap leg")?;
            let mut prev = swap_start_date;
            for c in &swap_fixed_coupons {
                req_dates(
                    c.payment_date > prev
                        && c.accrual_fraction.is_finite()
                        && c.accrual_fraction > 0.0,
                    "invalid CMS underlying coupon",
                )?;
                prev = c.payment_date;
            }
            req_terms(
                notional.all_lanes_finite()
                    && notional.val() > 0.0
                    && accrual_fraction.is_finite()
                    && accrual_fraction > 0.0
                    && gearing.all_lanes_finite()
                    && spread.all_lanes_finite(),
                "invalid CMS coupon terms",
            )?;
            Ok(Self {
                start_date,
                end_date,
                payment_date,
                fixing_date,
                swap_start_date,
                swap_fixed_coupons,
                notional,
                accrual_fraction,
                duration,
                gearing,
                spread,
            })
        })
    }

    /// Build a [`DurationAdjustedCmsCoupon`] generating the underlying CMS swap fixed leg automatically.
    #[allow(clippy::too_many_arguments)]
    pub fn from_swap_tenor(
        start_date: Date,
        end_date: Date,
        payment_date: Date,
        fixing_date: Date,
        swap_start_date: Date,
        swap_tenor: Period,
        swap_fixed_period: Period,
        swap_fixed_dc: &DayCounter,
        coupon_dc: &DayCounter,
        calendar: &BitsetCalendar,
        convention: BusinessDayConvention,
        notional: T,
        duration: usize,
        gearing: T,
        spread: T,
    ) -> Result<Self, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            let swap_maturity =
                calendar.try_advance(swap_start_date, swap_tenor, convention, false)?;
            let sched = forward_schedule(
                swap_start_date,
                swap_maturity,
                swap_fixed_period,
                Arc::new(calendar.clone()),
                convention,
            )?;
            let swap_fixed_coupons: Vec<CmsUnderlyingSwapCoupon> = sched
                .dates()
                .windows(2)
                .map(|w| CmsUnderlyingSwapCoupon {
                    payment_date: w[1],
                    accrual_fraction: swap_fixed_dc.year_fraction(w[0], w[1], None, None),
                })
                .collect();
            let accrual_fraction = coupon_dc.year_fraction(start_date, end_date, None, None);
            Self::new(
                start_date,
                end_date,
                payment_date,
                fixing_date,
                swap_start_date,
                swap_fixed_coupons,
                notional,
                accrual_fraction,
                duration,
                gearing,
                spread,
            )
        })
    }

    /// Evaluate $D(S)$ for this coupon's `duration`.
    pub fn duration_adjustment(&self, swap_rate: T) -> Result<T, DsfCdiCmsError> {
        cms_duration_adjustment(swap_rate, self.duration)
    }

    /// Evaluate effective index fixing $S \cdot D(S)$.
    pub fn effective_index_fixing(&self, swap_rate: T) -> Result<T, DsfCdiCmsError> {
        Ok(swap_rate * self.duration_adjustment(swap_rate)?)
    }
}

/// Terminal Swap Rate (`TSR`) annuity mapping specification.
///
/// Defines the normalized Radon–Nikodym mapping $\tilde{M}(S) = \frac{A_0}{P_p} M(S)$ with
/// $\mathbb{E}^{\mathbb{Q}^A}[\tilde{M}(S)] = 1$:
/// - Linear: $\tilde{M}(S) = 1 + c (S - S_0)$ (equivalently $M(S) = a S + b$).
/// - Exponential: $\tilde{M}(S) = \exp(c (S - S_0)) / Z$ with $Z = \mathbb{E}^{\mathbb{Q}^A}[\exp(c(S - S_0))]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TsrAnnuityMappingSpec<T: Real = f64> {
    /// Linear TSR calibrated from a 1F Hull-White/GSR mean reversion parameter.
    Linear { mean_reversion: T },
    /// Linear TSR with an explicit normalized slope $c$ in $\tilde{M}(S) = 1 + c (S - S_0)$.
    LinearExplicit { slope: T },
    /// Exponential TSR calibrated to the same first-order mean-reversion slope at $S_0$ and
    /// martingale-normalized so $\mathbb{E}^{\mathbb{Q}^A}[\tilde{M}(S)] = 1$.
    Exponential { mean_reversion: T },
    /// Exponential TSR with an explicit exponential rate $c$ and martingale normalization.
    ExponentialExplicit { slope: T },
}

/// Swaption smile specification for [`TsrDurationAdjustedCmsPricer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CmsSwaptionSmile<T: Real = f64> {
    /// Flat Bachelier normal volatility $\sigma_N \ge 0$.
    FlatNormal { vol: T },
    /// Hagan Normal SABR smile ($\alpha, \beta, \rho, \nu$) priced via Bachelier formula.
    NormalSabr { alpha: T, beta: T, rho: T, nu: T },
    /// Hagan Shifted-Lognormal SABR smile ($\alpha, \beta, \rho, \nu, \text{shift}$) priced via
    /// shifted Black-76 formula.
    ShiftedSabr {
        alpha: T,
        beta: T,
        rho: T,
        nu: T,
        shift: T,
    },
    /// Flat shifted-lognormal Black-76 volatility.
    FlatShiftedLognormal { vol: T, shift: T },
}

impl<T: Real> CmsSwaptionSmile<T> {
    fn valid_sabr(alpha: T, beta: T, rho: T, nu: T) -> bool {
        alpha.all_lanes_finite()
            && beta.all_lanes_finite()
            && rho.all_lanes_finite()
            && nu.all_lanes_finite()
            && alpha.val() >= 0.0
            && (0.0..=1.0).contains(&beta.val())
            && rho.val().abs() < 1.0
            && nu.val() >= 0.0
    }

    fn validate(&self) -> Result<(), DsfCdiCmsError> {
        let ok = match *self {
            Self::FlatNormal { vol } => vol.all_lanes_finite() && vol.val() >= 0.0,
            Self::NormalSabr {
                alpha,
                beta,
                rho,
                nu,
            } => Self::valid_sabr(alpha, beta, rho, nu),
            Self::ShiftedSabr {
                alpha,
                beta,
                rho,
                nu,
                shift,
            } => {
                Self::valid_sabr(alpha, beta, rho, nu)
                    && shift.all_lanes_finite()
                    && shift.val() >= 0.0
            }
            Self::FlatShiftedLognormal { vol, shift } => {
                vol.all_lanes_finite()
                    && vol.val() >= 0.0
                    && shift.all_lanes_finite()
                    && shift.val() >= 0.0
            }
        };
        ok.then_some(()).ok_or(DsfCdiCmsError::InvalidTerms(
            "invalid CMS swaption smile parameters",
        ))
    }

    fn min_strike_floor(&self) -> Option<f64> {
        match *self {
            Self::FlatNormal { .. } | Self::NormalSabr { .. } => None,
            Self::ShiftedSabr { shift, .. } | Self::FlatShiftedLognormal { shift, .. } => {
                Some(-shift.val())
            }
        }
    }

    fn shifted_price(
        forward: T,
        strike: T,
        expiry: f64,
        shift: T,
        is_call: bool,
        vol_fn: impl FnOnce(T, T) -> Result<T, DsfCdiCmsError>,
    ) -> Result<T, DsfCdiCmsError> {
        let (f_s, k_s) = (forward + shift, strike + shift);
        if f_s.val() <= 0.0 {
            return Err(DsfCdiCmsError::InvalidTerms(
                "shifted smile forward + shift must be > 0",
            ));
        }
        if k_s.val() <= 1e-12 {
            return Ok(if is_call {
                (forward - strike).max_val(T::zero())
            } else {
                T::zero()
            });
        }
        let vol = vol_fn(f_s, k_s)?;
        if !vol.all_lanes_finite() || vol.val() < 0.0 {
            return Err(DsfCdiCmsError::Numerical("invalid shifted swaption vol"));
        }
        Ok(OptionletModel::ShiftedLognormal { shift }
            .unit_price(forward, strike, expiry, vol, is_call)?)
    }

    /// Undiscounted unit swaption price $\mathbb{E}^{\mathbb{Q}^A}[(\omega (S - K))^+]$.
    fn unit_option_price(
        &self,
        forward: T,
        strike: T,
        expiry: f64,
        is_call: bool,
    ) -> Result<T, DsfCdiCmsError> {
        let t = T::from_f64(expiry);
        match *self {
            Self::FlatNormal { vol } => {
                Ok(bachelier_price(forward, strike, vol, t, T::one(), is_call))
            }
            Self::NormalSabr {
                alpha,
                beta,
                rho,
                nu,
            } => {
                if beta.val() > 0.0 && strike.val() <= 0.0 {
                    return Ok(if is_call {
                        (forward - strike).max_val(T::zero())
                    } else {
                        T::zero()
                    });
                }
                let vol = normal_sabr_vol(forward, strike, t, alpha, beta, rho, nu);
                if !vol.all_lanes_finite() || vol.val() < 0.0 {
                    return Err(DsfCdiCmsError::Numerical("invalid NormalSabr vol"));
                }
                Ok(bachelier_price(forward, strike, vol, t, T::one(), is_call))
            }
            Self::ShiftedSabr {
                alpha,
                beta,
                rho,
                nu,
                shift,
            } => Self::shifted_price(forward, strike, expiry, shift, is_call, |f_s, k_s| {
                if alpha.val() == 0.0 || expiry <= 0.0 {
                    return Ok(T::zero());
                }
                Ok(AdSabrSmile::try_new(f_s, t, alpha, beta, rho, nu)?.vol(k_s))
            }),
            Self::FlatShiftedLognormal { vol, shift } => {
                Self::shifted_price(forward, strike, expiry, shift, is_call, |_, _| Ok(vol))
            }
        }
    }

    #[inline]
    fn otm_option_price(&self, forward: T, strike: T, expiry: f64) -> Result<T, DsfCdiCmsError> {
        self.unit_option_price(forward, strike, expiry, strike.val() >= forward.val())
    }
}

/// Resolved normalized annuity mapping $\tilde{M}(S) = \frac{A_0}{P_p} M(S)$ with
/// $\mathbb{E}^{\mathbb{Q}^A}[\tilde{M}(S)] = 1$.
#[derive(Clone, Copy, Debug)]
enum ResolvedAnnuityMap<T: Real> {
    Linear { s0: T, slope: T },
    Exponential { s0: T, slope: T, inv_norm: T },
}

impl<T: Real> ResolvedAnnuityMap<T> {
    #[inline]
    fn eval_and_derivs(&self, s: T) -> (T, T, T) {
        match *self {
            Self::Linear { s0, slope } => (T::one() + slope * (s - s0), slope, T::zero()),
            Self::Exponential {
                s0,
                slope,
                inv_norm,
            } => {
                let m = (slope * (s - s0)).exp() * inv_norm;
                let mp = slope * m;
                let mpp = slope * mp;
                (m, mp, mpp)
            }
        }
    }

    #[inline]
    fn slope(&self) -> T {
        match *self {
            Self::Linear { slope, .. } | Self::Exponential { slope, .. } => slope,
        }
    }
}

/// Resolved valuation context for [`TsrDurationAdjustedCmsPricer`].
#[derive(Clone, Copy, Debug)]
struct ResolvedCmsContext<T: Real> {
    is_fixed: bool,
    forward_swap_rate: T,
    expiry: f64,
    lower: f64,
    upper: f64,
    mapping: ResolvedAnnuityMap<T>,
    payment_df: T,
}

/// Valuation summary for a [`DurationAdjustedCmsCoupon`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DurationAdjustedCmsValuation<T: Real = f64> {
    pub forward_swap_rate: T,
    pub duration_adjustment_atm: T,
    pub tsr_slope: T,
    pub swaplet_rate: T,
    pub coupon_amount: T,
    pub npv: T,
}

/// Static-replication Terminal Swap Rate (`TSR`) pricer for [`DurationAdjustedCmsCoupon`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TsrDurationAdjustedCmsPricer<T: Real = f64> {
    pub annuity_mapping: TsrAnnuityMappingSpec<T>,
    pub smile: CmsSwaptionSmile<T>,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub quadrature_order: usize,
}

impl<T: Real> TsrDurationAdjustedCmsPricer<T> {
    pub fn new(
        annuity_mapping: TsrAnnuityMappingSpec<T>,
        smile: CmsSwaptionSmile<T>,
        lower_bound: f64,
        upper_bound: f64,
        quadrature_order: usize,
    ) -> Result<Self, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            smile.validate()?;
            if !lower_bound.is_finite()
                || !upper_bound.is_finite()
                || lower_bound >= upper_bound
                || !(4..=512).contains(&quadrature_order)
            {
                return Err(DsfCdiCmsError::InvalidTerms(
                    "CMS TSR bounds must satisfy lower < upper and quadrature_order in 4..=512",
                ));
            }
            match annuity_mapping {
                TsrAnnuityMappingSpec::Linear { mean_reversion }
                | TsrAnnuityMappingSpec::Exponential { mean_reversion } => {
                    if !mean_reversion.all_lanes_finite() {
                        return Err(DsfCdiCmsError::InvalidTerms(
                            "CMS TSR mean_reversion must be finite",
                        ));
                    }
                }
                TsrAnnuityMappingSpec::LinearExplicit { slope }
                | TsrAnnuityMappingSpec::ExponentialExplicit { slope } => {
                    if !slope.all_lanes_finite() {
                        return Err(DsfCdiCmsError::InvalidTerms("CMS TSR slope must be finite"));
                    }
                }
            }
            Ok(Self {
                annuity_mapping,
                smile,
                lower_bound,
                upper_bound,
                quadrature_order,
            })
        })
    }

    fn resolve_context<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &DurationAdjustedCmsCoupon<T>,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        curve_clock: &DayCounter,
        historical_fixing: Option<T>,
    ) -> Result<ResolvedCmsContext<T>, DsfCdiCmsError> {
        let d_ref = discount_curve.reference_date();
        let f_ref = forward_curve.reference_date();
        if as_of < d_ref || as_of < f_ref {
            return Err(DsfCdiCmsError::InvalidDates(
                "as_of precedes curve reference date",
            ));
        }

        let t_asof_d = curve_time(d_ref, as_of, curve_clock)?;
        let df_asof_d = checked_df(discount_curve, t_asof_d, "CMS discount df at as_of")?;
        let payment_df = if coupon.payment_date <= as_of {
            T::zero()
        } else {
            let t_pay_d = curve_time(d_ref, coupon.payment_date, curve_clock)?;
            checked_df(discount_curve, t_pay_d, "CMS payment df")? / df_asof_d
        };

        if coupon.fixing_date <= as_of {
            let s_fix =
                historical_fixing.ok_or(DsfCdiCmsError::MissingFixing(coupon.fixing_date))?;
            if !s_fix.all_lanes_finite() {
                return Err(DsfCdiCmsError::Numerical(
                    "non-finite CMS historical fixing",
                ));
            }
            if coupon.duration > 0 && s_fix.val() <= -1.0 {
                return Err(DsfCdiCmsError::Numerical(
                    "duration-adjusted CMS fixing must be > -1",
                ));
            }
            return Ok(ResolvedCmsContext {
                is_fixed: true,
                forward_swap_rate: s_fix,
                expiry: 0.0,
                lower: self.lower_bound,
                upper: self.upper_bound,
                mapping: ResolvedAnnuityMap::Linear {
                    s0: s_fix,
                    slope: T::zero(),
                },
                payment_df,
            });
        }

        let expiry = curve_time(as_of, coupon.fixing_date, curve_clock)?;
        let t_asof_f = curve_time(f_ref, as_of, curve_clock)?;
        let df_asof_f = checked_df(forward_curve, t_asof_f, "CMS forward df at as_of")?;

        let df_d = |d: Date| -> Result<T, DsfCdiCmsError> {
            Ok(
                checked_df(discount_curve, curve_time(d_ref, d, curve_clock)?, "CMS df")?
                    / df_asof_d,
            )
        };
        let df_f = |d: Date| -> Result<T, DsfCdiCmsError> {
            Ok(
                checked_df(forward_curve, curve_time(f_ref, d, curve_clock)?, "CMS fwd")?
                    / df_asof_f,
            )
        };
        let (mut annuity, mut float_leg_pv) = (T::zero(), T::zero());
        let mut prev_p_f = df_f(coupon.swap_start_date)?;
        let mut swap_dfs = Vec::with_capacity(coupon.swap_fixed_coupons.len());
        for c in &coupon.swap_fixed_coupons {
            let (p_d, p_f) = (df_d(c.payment_date)?, df_f(c.payment_date)?);
            annuity += p_d * c.accrual_fraction;
            float_leg_pv += (prev_p_f / p_f - T::one()) * p_d;
            prev_p_f = p_f;
            swap_dfs.push((c.payment_date, c.accrual_fraction, p_d));
        }
        if !annuity.all_lanes_finite() || annuity.val() <= 0.0 {
            return Err(DsfCdiCmsError::Numerical("non-positive CMS swap annuity"));
        }
        let s0 = float_leg_pv / annuity;

        // Effective integration domain respecting duration pole S > -1 and Shifted-SABR floor -shift.
        if coupon.duration > 0 && self.lower_bound <= -0.95 {
            return Err(DsfCdiCmsError::InvalidTerms(
                "duration-adjusted CMS requires lower_bound > -0.95 away from the S = -1 pole",
            ));
        }
        let mut lower = self.lower_bound;
        if let Some(floor) = self.smile.min_strike_floor() {
            lower = lower.max(floor);
        }
        if matches!(self.smile, CmsSwaptionSmile::NormalSabr { beta, .. } if beta.val() > 0.0) {
            lower = lower.max(1e-8);
        }
        let upper = self.upper_bound;
        if lower >= upper || s0.val() <= lower || s0.val() >= upper {
            return Err(DsfCdiCmsError::InvalidTerms(
                "CMS forward swap rate must lie strictly inside effective [lower_bound, upper_bound]",
            ));
        }

        let compute_mr_slope = |mr: T| -> Result<T, DsfCdiCmsError> {
            let g_fn = |d: Date| -> Result<T, DsfCdiCmsError> {
                let u = curve_clock.year_fraction(coupon.fixing_date, d, None, None);
                (u.is_finite() && u >= 0.0)
                    .then(|| decay_ratio(mr * u) * u)
                    .ok_or(DsfCdiCmsError::InvalidDates(
                        "CMS payment date precedes fixing date",
                    ))
            };
            let mut gx = T::zero();
            for &(pay_d, tau, p_d) in &swap_dfs {
                gx += p_d * tau * g_fn(pay_d)?;
            }
            let &(last_pay_date, _, last_disc_df) = swap_dfs
                .last()
                .ok_or(DsfCdiCmsError::InvalidTerms("empty CMS swap leg"))?;
            let gamma = gx / annuity;
            let denom = last_disc_df * g_fn(last_pay_date)? + s0 * annuity * gamma;
            if !denom.all_lanes_finite() || denom.val().abs() <= 1e-15 {
                return Err(DsfCdiCmsError::Numerical("singular TSR annuity slope"));
            }
            Ok(annuity * (gamma - g_fn(coupon.payment_date)?) / denom)
        };

        let (is_exp, slope) = match self.annuity_mapping {
            TsrAnnuityMappingSpec::Linear { mean_reversion } => {
                (false, compute_mr_slope(mean_reversion)?)
            }
            TsrAnnuityMappingSpec::LinearExplicit { slope } => (false, slope),
            TsrAnnuityMappingSpec::Exponential { mean_reversion } => {
                (true, compute_mr_slope(mean_reversion)?)
            }
            TsrAnnuityMappingSpec::ExponentialExplicit { slope } => (true, slope),
        };
        let mapping = if is_exp {
            ResolvedAnnuityMap::Exponential {
                s0,
                slope,
                inv_norm: self.exponential_inv_norm(s0, expiry, slope, lower, upper)?,
            }
        } else {
            ResolvedAnnuityMap::Linear { s0, slope }
        };

        Ok(ResolvedCmsContext {
            is_fixed: false,
            forward_swap_rate: s0,
            expiry,
            lower,
            upper,
            mapping,
            payment_df,
        })
    }

    /// Martingale normalization $Z^{-1}$ where
    /// $Z = \mathbb{E}^{\mathbb{Q}^A}[e^{c(S - S_0)}] = 1 + c^2 \int_{\text{lo}}^{\text{hi}} e^{c(u - S_0)} O_{\text{OTM}}(u)\,du$.
    fn exponential_inv_norm(
        &self,
        s0: T,
        expiry: f64,
        slope: T,
        lower: f64,
        upper: f64,
    ) -> Result<T, DsfCdiCmsError> {
        let slope2 = slope * slope;
        let integral = self.integrate_split_t(s0, T::from_f64(lower), T::from_f64(upper), |u| {
            let otm = self.smile.otm_option_price(s0, u, expiry)?;
            Ok(slope2 * (slope * (u - s0)).exp() * otm)
        })?;
        let norm = T::one() + integral;
        if !norm.all_lanes_finite() || norm.val() <= 0.0 {
            return Err(DsfCdiCmsError::Numerical(
                "non-positive Exponential TSR normalization",
            ));
        }
        Ok(T::one() / norm)
    }

    /// Gauss–Legendre integration over `[lo, hi]` split at `s0` so the OTM put/call slope kink
    /// at $S = S_0$ never lies inside a quadrature panel (preserves AD dependence on `lo`/`hi`).
    fn integrate_split_t(
        &self,
        s0: T,
        lo: T,
        hi: T,
        mut f: impl FnMut(T) -> Result<T, DsfCdiCmsError>,
    ) -> Result<T, DsfCdiCmsError> {
        if hi.val() <= lo.val() {
            return Ok(T::zero());
        }
        let gl = gauss_legendre(self.quadrature_order);
        let nodes = gl.nodes();
        let weights = gl.weights();
        let panels: [(T, T); 2] = if s0.val() > lo.val() && s0.val() < hi.val() {
            [(lo, s0), (s0, hi)]
        } else {
            [(lo, hi), (hi, hi)]
        };
        let mut total = T::zero();
        for (p_lo, p_hi) in panels {
            if p_hi.val() <= p_lo.val() {
                continue;
            }
            let half = (p_hi - p_lo) * 0.5;
            let mut acc = T::zero();
            for (&z, &w) in nodes.iter().zip(weights.iter()) {
                let u = half.mul_add(T::from_f64(z + 1.0), p_lo);
                acc += f(u)? * w;
            }
            total += acc * half;
        }
        Ok(total)
    }

    /// Raw expected duration-adjusted rate $\mathbb{E}^{\mathbb{Q}^{T_p}}[R(S)]$.
    fn raw_swaplet_rate(
        &self,
        ctx: &ResolvedCmsContext<T>,
        duration: usize,
    ) -> Result<T, DsfCdiCmsError> {
        let s0 = ctx.forward_swap_rate;
        let (r0, _, _) = duration_adjusted_rate_and_derivs(s0, duration)?;
        if ctx.is_fixed {
            return Ok(r0);
        }
        let (m0, _, _) = ctx.mapping.eval_and_derivs(s0);
        let integral =
            self.integrate_split_t(s0, T::from_f64(ctx.lower), T::from_f64(ctx.upper), |u| {
                let (r, rp, rpp) = duration_adjusted_rate_and_derivs(u, duration)?;
                let (m, mp, mpp) = ctx.mapping.eval_and_derivs(u);
                let f_pp = mpp * r + T::from_f64(2.0) * mp * rp + m * rpp;
                Ok(f_pp * self.smile.otm_option_price(s0, u, ctx.expiry)?)
            })?;
        Ok(m0 * r0 + integral)
    }

    /// Raw duration-adjusted optionlet rate $\mathbb{E}^{\mathbb{Q}^{T_p}}[(\omega (R(S) - K))^+]$
    /// ($\omega = +1$ for call/caplet, $-1$ for put/floorlet).
    fn raw_optionlet_rate(
        &self,
        ctx: &ResolvedCmsContext<T>,
        duration: usize,
        raw_strike: T,
        is_call: bool,
    ) -> Result<T, DsfCdiCmsError> {
        let s0 = ctx.forward_swap_rate;
        let omega = if is_call { T::one() } else { -T::one() };
        let (r0, _, _) = duration_adjusted_rate_and_derivs(s0, duration)?;
        if ctx.is_fixed {
            return Ok((omega * (r0 - raw_strike)).max_val(T::zero()));
        }

        let s_star = match invert_duration_adjusted_rate(raw_strike, duration) {
            Some(s) => s,
            None => {
                return if is_call {
                    Ok(T::zero())
                } else {
                    Ok(raw_strike - self.raw_swaplet_rate(ctx, duration)?)
                };
            }
        };

        if (is_call && s_star.val() >= ctx.upper) || (!is_call && s_star.val() <= ctx.lower) {
            return Ok(T::zero());
        }
        if (is_call && s_star.val() <= ctx.lower) || (!is_call && s_star.val() >= ctx.upper) {
            return Ok(omega * (self.raw_swaplet_rate(ctx, duration)? - raw_strike));
        }

        let (m0, _, _) = ctx.mapping.eval_and_derivs(s0);
        let intrinsic = m0 * (omega * (r0 - raw_strike)).max_val(T::zero());
        let (_, rp_star, _) = duration_adjusted_rate_and_derivs(s_star, duration)?;
        let (m_star, _, _) = ctx.mapping.eval_and_derivs(s_star);
        let delta_term = m_star * rp_star * self.smile.otm_option_price(s0, s_star, ctx.expiry)?;

        let (lo_t, hi_t) = if is_call {
            (s_star, T::from_f64(ctx.upper))
        } else {
            (T::from_f64(ctx.lower), s_star)
        };
        let integral = self.integrate_split_t(s0, lo_t, hi_t, |u| {
            let (r, rp, rpp) = duration_adjusted_rate_and_derivs(u, duration)?;
            let (m, mp, mpp) = ctx.mapping.eval_and_derivs(u);
            let f_pp = omega * (mpp * (r - raw_strike) + T::from_f64(2.0) * mp * rp + m * rpp);
            Ok(f_pp * self.smile.otm_option_price(s0, u, ctx.expiry)?)
        })?;
        Ok(intrinsic + delta_term + integral)
    }

    #[allow(clippy::too_many_arguments)]
    fn optionlet_rate<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &DurationAdjustedCmsCoupon<T>,
        strike: T,
        is_cap: bool,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        curve_clock: &DayCounter,
        historical_fixing: Option<T>,
    ) -> Result<T, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            req_terms(strike.all_lanes_finite(), "CMS strike must be finite")?;
            if coupon.gearing.val() == 0.0 {
                let d = if is_cap {
                    coupon.spread - strike
                } else {
                    strike - coupon.spread
                };
                return Ok(d.max_val(T::zero()));
            }
            let ctx = self.resolve_context(
                coupon,
                as_of,
                discount_curve,
                forward_curve,
                curve_clock,
                historical_fixing,
            )?;
            let raw_strike = (strike - coupon.spread) / coupon.gearing;
            let is_call = is_cap == (coupon.gearing.val() > 0.0);
            let rate = coupon.gearing.abs()
                * self.raw_optionlet_rate(&ctx, coupon.duration, raw_strike, is_call)?;
            req_num(rate.all_lanes_finite(), "non-finite CMS optionlet_rate")?;
            Ok(rate)
        })
    }

    /// Expected duration-adjusted CMS coupon swaplet rate $\mathbb{E}^{T_p}[g \cdot S D(S) + s]$.
    pub fn swaplet_rate<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        cpn: &DurationAdjustedCmsCoupon<T>,
        as_of: Date,
        disc: &D,
        fwd: &F,
        clock: &DayCounter,
        hist: Option<T>,
    ) -> Result<T, DsfCdiCmsError> {
        Ok(self
            .price_coupon(cpn, as_of, disc, fwd, clock, hist)?
            .swaplet_rate)
    }

    /// Expected duration-adjusted CMS caplet rate $\mathbb{E}^{T_p}[(g \cdot S D(S) + s - K)^+]$.
    #[allow(clippy::too_many_arguments)]
    pub fn caplet_rate<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        cpn: &DurationAdjustedCmsCoupon<T>,
        strike: T,
        as_of: Date,
        disc: &D,
        fwd: &F,
        clock: &DayCounter,
        hist: Option<T>,
    ) -> Result<T, DsfCdiCmsError> {
        self.optionlet_rate(cpn, strike, true, as_of, disc, fwd, clock, hist)
    }

    /// Expected duration-adjusted CMS floorlet rate $\mathbb{E}^{T_p}[(K - (g \cdot S D(S) + s))^+]$.
    #[allow(clippy::too_many_arguments)]
    pub fn floorlet_rate<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        cpn: &DurationAdjustedCmsCoupon<T>,
        strike: T,
        as_of: Date,
        disc: &D,
        fwd: &F,
        clock: &DayCounter,
        hist: Option<T>,
    ) -> Result<T, DsfCdiCmsError> {
        self.optionlet_rate(cpn, strike, false, as_of, disc, fwd, clock, hist)
    }

    /// Full coupon valuation returning swaplet rate, TSR diagnostics, coupon cashflow, and NPV.
    pub fn price_coupon<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &DurationAdjustedCmsCoupon<T>,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        curve_clock: &DayCounter,
        historical_fixing: Option<T>,
    ) -> Result<DurationAdjustedCmsValuation<T>, DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            let ctx = self.resolve_context(
                coupon,
                as_of,
                discount_curve,
                forward_curve,
                curve_clock,
                historical_fixing,
            )?;
            let raw = self.raw_swaplet_rate(&ctx, coupon.duration)?;
            let swaplet_rate = coupon.gearing * raw + coupon.spread;
            let coupon_amount = coupon.notional * coupon.accrual_fraction * swaplet_rate;
            let npv = coupon_amount * ctx.payment_df;
            let duration_adjustment_atm =
                cms_duration_adjustment(ctx.forward_swap_rate, coupon.duration)?;
            if !npv.all_lanes_finite() || !swaplet_rate.all_lanes_finite() {
                return Err(DsfCdiCmsError::Numerical("non-finite CMS valuation"));
            }
            Ok(DurationAdjustedCmsValuation {
                forward_swap_rate: ctx.forward_swap_rate,
                duration_adjustment_atm,
                tsr_slope: ctx.mapping.slope(),
                swaplet_rate,
                coupon_amount,
                npv,
            })
        })
    }
}
