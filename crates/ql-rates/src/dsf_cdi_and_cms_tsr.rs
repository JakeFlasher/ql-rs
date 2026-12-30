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

use crate::cms::integrate_smile;
use crate::dated_capfloor::coupon_gap;
use crate::quadrature::gauss_legendre;
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{YieldTermStructure, forecast_log_growth};
use ql_instruments::SwapType;
use ql_math::ou_moments::decay_ratio;
use ql_models::IrLgm1fParametrization;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, TimeError,
};
use ql_vol::{AdSabrSmile, OptionletModel, normal_sabr_vol};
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
    crate::checked_discount_factor(
        curve,
        t,
        label,
        DsfCdiCmsError::InvalidDates,
        DsfCdiCmsError::Numerical,
    )
}

#[inline]
fn curve_time(ref_date: Date, target: Date, clock: &DayCounter) -> Result<f64, DsfCdiCmsError> {
    req_dates(target >= ref_date, "target precedes curve reference")?;
    let t = ql_curves::curve_time(clock, ref_date, target);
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
        let (total, _) =
            crate::multileg_lgm_solvers::lgm_coupon_moments(lgm, 0., t_delivery, false);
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
    /// Forward decimal price $1 + V_{\text{swap}}(0)/(N_{\text{swap}} P_d(0, T_d))$.
    /// With LGM the swap PV includes any index payment-lag adjustment.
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
        let value = Self {
            delivery_date,
            last_trade_date,
            contract_notional,
            swap_notional,
            fixed_rate,
            is_receiver,
            fixed_coupons,
            floating_coupons,
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), DsfCdiCmsError> {
        if let Some(ltd) = self.last_trade_date
            && ltd > self.delivery_date
        {
            return Err(DsfCdiCmsError::InvalidDates(
                "DSF last_trade_date must be <= delivery_date",
            ));
        }
        if !self.contract_notional.all_lanes_finite()
            || self.contract_notional.val() <= 0.0
            || !self.swap_notional.all_lanes_finite()
            || self.swap_notional.val() <= 0.0
            || !self.fixed_rate.all_lanes_finite()
        {
            return Err(DsfCdiCmsError::InvalidTerms(
                "DSF notionals must be finite and positive; fixed_rate must be finite",
            ));
        }
        if self.fixed_coupons.is_empty() || self.floating_coupons.is_empty() {
            return Err(DsfCdiCmsError::InvalidTerms(
                "DSF underlying swap requires non-empty fixed and floating legs",
            ));
        }
        let bad_fixed = self.fixed_coupons.iter().any(|c| {
            c.accrual_start < self.delivery_date
                || c.accrual_start >= c.accrual_end
                || c.payment_date < self.delivery_date
                || !c.accrual_fraction.is_finite()
                || c.accrual_fraction <= 0.0
        });
        let bad_float = self.floating_coupons.iter().any(|c| {
            c.accrual_start < self.delivery_date
                || c.accrual_start >= c.accrual_end
                || c.fixing_start < self.delivery_date
                || c.fixing_start >= c.fixing_end
                || c.payment_date < self.delivery_date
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
        Ok(())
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

    /// Price with the LGM1F payment-lag correction in the underlying swap
    /// PV and the daily-margining futures-vs-forward adjustment separately.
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
        self.price_and_forward_value(as_of, discount_curve, forward_curve, curve_clock, lgm)
            .map(|(price, _)| price)
    }

    fn price_and_forward_value<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        discount_curve: &D,
        forward_curve: &F,
        curve_clock: &DayCounter,
        lgm: Option<&IrLgm1fParametrization<T>>,
    ) -> Result<(DsfPriceResult<T>, T), DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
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
            checked_df(forward_curve, curve_time(f_ref, as_of, curve_clock)?, "fwd")?;
            let df_d = |d: Date| -> Result<T, DsfCdiCmsError> {
                Ok(checked_df(
                    discount_curve,
                    curve_time(d_ref, d, curve_clock)?,
                    "disc df",
                )? / df_d_asof)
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
                    Some((model, t_d, lgm1f_futures_mean_shift(model, t_d)?))
                }
                None => None,
            };

            // Net fixed, spread and projected interest in separate terms.
            // Their common coupon can mask the entire remaining index cash.
            let mut pv = Vec::new();
            let mut adjustment = Vec::new();
            for c in &self.fixed_coupons {
                let df = df_d(c.payment_date)?;
                let tau = Wide::from_f64(c.accrual_fraction);
                pv.push((tau, [self.fixed_rate, df]));
                if let Some((model, td, delta_mu)) = lgm_ctx
                    && td > 0.
                {
                    let tp = curve_time(as_of, c.payment_date, curve_clock)?;
                    let payment = -model.h_increment(td, tp) * delta_mu;
                    adjustment.push((tau, [self.fixed_rate, df, payment.exp_m1()]));
                }
            }

            for c in &self.floating_coupons {
                let log =
                    forecast_log_growth(c.fixing_start, c.fixing_end, forward_curve, curve_clock)
                        .map_err(|_| DsfCdiCmsError::Numerical("invalid DSF projection"))?;
                let df = df_d(c.payment_date)?;
                let tau = -Wide::from_f64(c.accrual_fraction);
                let scale = tau / c.index_accrual_fraction;
                let interest = if let Some((model, td, delta_mu)) = lgm_ctx {
                    let ts = curve_time(as_of, c.fixing_start, curve_clock)?;
                    let te = curve_time(as_of, c.fixing_end, curve_clock)?;
                    let tp = curve_time(as_of, c.payment_date, curve_clock)?;
                    let delta_h = model.h_increment(ts, te);
                    let delay = crate::multileg_lgm_solvers::lgm_payment_delay(
                        model, 0., ts, delta_h, tp, te,
                    );
                    // Payment-measure growth belongs to the underlying swap,
                    // including on the delivery date. Keep a small lag separate
                    // when fixed interest may cancel the entire index coupon.
                    let growth = log + delay;
                    let projected = growth.exp_m1();
                    if td > 0. {
                        let payment = -model.h_increment(td, tp) * delta_mu;
                        let shift = (growth + payment).exp() * (delta_h * delta_mu).exp_m1();
                        let change = payment.exp_m1();
                        adjustment.push((scale, [projected, df, change]));
                        adjustment.push((tau, [c.spread, df, change]));
                        adjustment.push((scale, [shift, df, T::one()]));
                    }
                    if tp != te && delay.val().abs() <= f64::EPSILON.sqrt() * log.val().abs() {
                        pv.push((scale, [log.exp() * delay.exp_m1(), df]));
                        log.exp_m1()
                    } else {
                        projected
                    }
                } else {
                    log.exp_m1()
                };
                pv.push((scale, [interest, df]));
                pv.push((tau, [c.spread, df]));
            }
            let pv_swap_unit = sign * T::sum_products(&pv);
            let swap_pv = self.swap_notional * pv_swap_unit;
            let forward_value = pv_swap_unit / p_disc_deliv;
            let decimal_price_disc = T::one() + forward_value;
            let convexity_adjustment = sign * T::sum_products(&adjustment) / p_disc_deliv;
            let decimal_price = decimal_price_disc + convexity_adjustment;
            let quoted_price = decimal_price * 100.0;
            let margin_index = self.margin_index(decimal_price);

            if !p_disc_deliv.all_lanes_finite()
                || p_disc_deliv.val() <= 0.
                || !quoted_price.all_lanes_finite()
                || !decimal_price.all_lanes_finite()
                || !convexity_adjustment.all_lanes_finite()
                || !swap_pv.all_lanes_finite()
                || !margin_index.all_lanes_finite()
            {
                return Err(DsfCdiCmsError::Numerical("non-finite DSF valuation"));
            }

            Ok((
                DsfPriceResult {
                    decimal_price_disc,
                    convexity_adjustment,
                    decimal_price,
                    quoted_price,
                    swap_pv,
                    delivery_discount_factor: p_disc_deliv,
                    margin_index,
                },
                forward_value,
            ))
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
            let (price_result, forward_value) = self.future.price_and_forward_value(
                as_of,
                discount_curve,
                forward_curve,
                curve_clock,
                lgm,
            )?;
            // Subtract the settlement before rounding the forward and
            // convexity to an exchange quote near one.
            let margin = |v| {
                (
                    Wide::from_f64(1.),
                    [v, self.future.contract_notional, self.quantity],
                )
            };
            let pv = T::sum_products(&[
                margin(T::one() - reference_price),
                margin(forward_value),
                margin(price_result.convexity_adjustment),
            ]);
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

// Accrued interest is gross growth minus principal. Preserve the small
// component when growth is close to either one or zero.
fn cdi_parts<T: Real>(interest: T, gross: T) -> (T, f64) {
    if interest.val() < -0.5 {
        (gross, 1.)
    } else {
        (interest, 0.)
    }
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
        let value = Self {
            start_date,
            end_date,
            payment_date,
            notional,
            gearing,
            spread,
            telescopic_value_dates,
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), DsfCdiCmsError> {
        if self.start_date >= self.end_date || self.payment_date < self.end_date {
            return Err(DsfCdiCmsError::InvalidDates(
                "BRL CDI coupon requires start_date < end_date <= payment_date",
            ));
        }
        if !self.notional.all_lanes_finite()
            || self.notional.val() <= 0.0
            || !self.gearing.all_lanes_finite()
            || !self.spread.all_lanes_finite()
        {
            return Err(DsfCdiCmsError::InvalidTerms(
                "BRL CDI coupon notional must be positive and terms finite",
            ));
        }
        Ok(())
    }

    /// Evaluate the compounded CDI coupon rate, cashflow amount, and present value at `as_of`.
    pub fn evaluate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Result<BrlCdiCouponValue<T>, DsfCdiCmsError> {
        self.with_interest(
            as_of,
            calendar,
            forward_curve,
            discount_curve,
            curve_clock,
            historical_fixing,
        )
        .map(|(value, _)| value)
    }

    // Keep unrounded index interest available when the swap spread and
    // fixed payment are settled together.
    fn with_interest<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        mut historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Result<(BrlCdiCouponValue<T>, T), DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let count =
                calendar.business_days_between_with(self.start_date, self.end_date, true, false);
            req_dates(count > 0, "BRL CDI period contains zero business days")?;
            let n = count as usize;
            let tau = (n as f64) / 252.0;
            let day_dt = 1.0 / 252.0;

            if self.payment_date <= as_of {
                return Ok((
                    BrlCdiCouponValue {
                        compound_factor: T::one(),
                        swaplet_rate: T::zero(),
                        amount: T::zero(),
                        npv: T::zero(),
                        payment_discount_factor: T::zero(),
                        accrual_fraction: tau,
                        business_days: n,
                        known_fixings: 0,
                        projected_days: 0,
                    },
                    T::zero(),
                ));
            }

            // Visit only the observations we need. For a telescopic
            // projection the two remaining endpoints suffice.
            let next = |day| {
                calendar.try_advance(
                    day,
                    Period::Days(1),
                    BusinessDayConvention::Following,
                    false,
                )
            };
            let mut date =
                calendar.try_adjust(self.start_date, BusinessDayConvention::Following)?;
            let mut logs = ql_math::sample_moments::OrderedSum::default();
            let mut known_fixings = 0;
            while known_fixings < n && date <= as_of {
                let Some(rate) = historical_fixing(date) else {
                    if date == as_of {
                        break;
                    }
                    return Err(DsfCdiCmsError::MissingFixing(date));
                };
                req_num(
                    rate.all_lanes_finite() && rate.val() > -1.,
                    "BRL CDI fixing must be finite and > -1",
                )?;
                logs.add(rate.ln_1p() * day_dt);
                known_fixings += 1;
                if known_fixings < n {
                    date = next(date)?;
                }
            }
            let projected_days = n - known_fixings;
            if projected_days > 0 {
                req_dates(
                    forward_curve.reference_date() <= date,
                    "forward curve reference_date exceeds remaining CDI start date",
                )?;
                let end = calendar.try_adjust(self.end_date, BusinessDayConvention::Following)?;
                let periods = if self.telescopic_value_dates {
                    1
                } else {
                    projected_days
                };
                for i in 1..=periods {
                    let until = if i == periods { end } else { next(date)? };
                    logs.add(
                        forecast_log_growth(date, until, forward_curve, curve_clock)
                            .map_err(|_| DsfCdiCmsError::Numerical("invalid CDI projection"))?,
                    );
                    date = until;
                }
            }
            let log_growth = logs.value();
            let compound_factor = log_growth.exp();
            let interest = log_growth.exp_m1();
            let (growth, principal) = cdi_parts(interest, compound_factor);
            let one = Wide::from_f64(1.);
            let cash = |factor, scale: Wide, spread_scale| {
                T::sum_products(&[
                    (scale, [self.gearing, growth, factor]),
                    (-scale * principal, [self.gearing, T::one(), factor]),
                    (spread_scale, [self.spread, T::one(), factor]),
                ])
            };
            let swaplet_rate = cash(T::one(), one / tau, one);
            let amount = cash(self.notional, one, one * tau);
            let d_ref = discount_curve.reference_date();
            if as_of < d_ref {
                return Err(DsfCdiCmsError::InvalidDates(
                    "as_of precedes discount curve reference_date",
                ));
            }
            let payment_discount_factor = checked_df(
                discount_curve,
                curve_time(d_ref, self.payment_date, curve_clock)?,
                "CDI payment df",
            )? / checked_df(
                discount_curve,
                curve_time(d_ref, as_of, curve_clock)?,
                "CDI as_of df",
            )?;
            let npv = amount * payment_discount_factor;

            if ![
                compound_factor,
                swaplet_rate,
                amount,
                npv,
                payment_discount_factor,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            {
                return Err(DsfCdiCmsError::Numerical(
                    "non-finite BRL CDI coupon result",
                ));
            }

            Ok((
                BrlCdiCouponValue {
                    compound_factor,
                    swaplet_rate,
                    amount,
                    npv,
                    payment_discount_factor,
                    accrual_fraction: tau,
                    business_days: n,
                    known_fixings,
                    projected_days,
                },
                interest,
            ))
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
        let value = Self {
            swap_type,
            notional,
            start_date,
            end_date,
            payment_date,
            fixed_rate,
            spread,
            telescopic_value_dates,
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), DsfCdiCmsError> {
        if self.start_date >= self.end_date || self.payment_date < self.end_date {
            return Err(DsfCdiCmsError::InvalidDates(
                "BRL CDI swap requires start_date < end_date <= payment_date",
            ));
        }
        if !self.notional.all_lanes_finite()
            || self.notional.val() <= 0.0
            || !self.fixed_rate.all_lanes_finite()
            || self.fixed_rate.val() <= -1.0
            || !self.spread.all_lanes_finite()
        {
            return Err(DsfCdiCmsError::InvalidTerms(
                "BRL CDI swap notional must be positive, fixed_rate > -1, spread finite",
            ));
        }
        Ok(())
    }

    /// Full swap analytics. A par quote which rounds to the excluded
    /// boundary of −100% is an error. NPV and BPS do not need that quote.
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
            let (mut value, interest) = self.leg_values(
                as_of,
                calendar,
                forward_curve,
                discount_curve,
                curve_clock,
                historical_fixing,
            )?;
            if self.payment_date > as_of {
                let tau = value.accrual_fraction;
                let (growth, principal) = cdi_parts(interest, value.compound_factor);
                let amount = |p| coupon_gap(T::from_f64(tau), self.spread, growth, T::from_f64(p));
                let net = amount(principal);
                let gross = amount(principal - 1.);
                req_num(
                    gross.all_lanes_finite() && gross.val() > 0.,
                    "non-positive gross floating factor for BRL CDI fair_fixed_rate",
                )?;
                let log = if net.val().abs() < 0.5 {
                    net.ln_1p()
                } else {
                    gross.ln()
                };
                value.fair_fixed_rate = (log / tau).exp_m1();
                req_num(
                    value.fair_fixed_rate.all_lanes_finite() && value.fair_fixed_rate.val() > -1.,
                    "unrepresentable BRL CDI fair fixed rate",
                )?;
            }
            Ok(value)
        })
    }

    fn leg_values<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Result<(BrlCdiSwapValue<T>, T), DsfCdiCmsError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            let coupon = BrlCdiOvernightCoupon::new(
                self.start_date,
                self.end_date,
                self.payment_date,
                self.notional,
                T::one(),
                self.spread,
                self.telescopic_value_dates,
            )?;
            let (cpn_val, interest) = coupon.with_interest(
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
            let overnight_leg_npv = -payer_fixed * cpn_val.npv;
            let (fixed_leg_npv, fixed_leg_bps, npv) = if self.payment_date <= as_of {
                (T::zero(), T::zero(), T::zero())
            } else {
                let fixed_log = self.fixed_rate.ln_1p() * tau;
                let fixed = if tau == 1. {
                    self.fixed_rate
                } else {
                    fixed_log.exp_m1()
                };
                let w = Wide::from_f64(payer_fixed.val());
                let term = |rate| [self.notional, rate, df_pay];
                let fixed_leg_npv = T::sum_products(&[(w, term(fixed))]);
                // A finite +1 bp bump, not the tangent at the fixed quote.
                let bump = T::from_f64(1e-4) / (T::one() + self.fixed_rate);
                let fixed_growth = if tau == 1. {
                    T::one() + self.fixed_rate
                } else {
                    fixed_log.exp()
                };
                let change = bump.ln_1p() * tau;
                // Anchor at the bumped quote when the relative change
                // would overflow before multiplying by the fixed growth.
                let (base, relative) = if change.val() > 0.5 {
                    let bumped = (T::one() + self.fixed_rate + 1e-4).ln() * tau;
                    (bumped.exp(), -(-change).exp_m1())
                } else {
                    (fixed_growth, change.exp_m1())
                };
                let fixed_leg_bps =
                    T::sum_products(&[(w, [self.notional, df_pay, base, relative])]);
                let (fixed_part, fixed_principal) = cdi_parts(fixed, fixed_growth);
                let (cdi_part, cdi_principal) = cdi_parts(interest, cpn_val.compound_factor);
                let npv = T::sum_products(&[
                    (w, term(fixed_part)),
                    (-w, term(cdi_part)),
                    (w * (cdi_principal - fixed_principal), term(T::one())),
                    (-w * tau, term(self.spread)),
                ]);
                (fixed_leg_npv, fixed_leg_bps, npv)
            };
            req_num(
                [npv, fixed_leg_npv, overnight_leg_npv, fixed_leg_bps]
                    .iter()
                    .all(Real::all_lanes_finite),
                "non-finite BRL CDI swap result",
            )?;
            Ok((
                BrlCdiSwapValue {
                    npv,
                    fixed_leg_npv,
                    overnight_leg_npv,
                    fixed_leg_bps,
                    fair_fixed_rate: T::zero(),
                    compound_factor: cpn_val.compound_factor,
                    overnight_swaplet_rate: cpn_val.swaplet_rate,
                    accrual_fraction: tau,
                    business_days: cpn_val.business_days,
                    known_fixings: cpn_val.known_fixings,
                    projected_days: cpn_val.projected_days,
                    payment_discount_factor: df_pay,
                },
                interest,
            ))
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
        Ok(self.leg_values(as_of, cal, fwd, disc, clock, hist)?.0.npv)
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
            .leg_values(as_of, cal, fwd, disc, clock, hist)?
            .0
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

/// Exact duration adjustment factor, with the removable zero-rate value d.
pub fn cms_duration_adjustment<T: Real>(
    swap_rate: T,
    duration: usize,
) -> Result<T, DsfCdiCmsError> {
    TapeScope::rollback_on_err(|| {
        req_num(swap_rate.all_lanes_finite(), "non-finite swap rate")?;
        if duration == 0 {
            return Ok(T::one());
        }
        req_num(
            swap_rate.val() > -1.,
            "duration adjustment requires swap_rate > -1",
        )?;
        let factor = ql_math::ou_moments::annuity(swap_rate, duration);
        req_num(factor.all_lanes_finite(), "non-finite duration adjustment")?;
        Ok(factor)
    })
}

/// Effective duration-adjusted CMS rate and its first two derivatives.
/// For positive duration d, R(S) = 1 − (1 + S)^(−d).
pub fn duration_adjusted_rate_and_derivs<T: Real>(
    swap_rate: T,
    duration: usize,
) -> Result<(T, T, T), DsfCdiCmsError> {
    TapeScope::rollback_on_err(|| {
        req_num(swap_rate.all_lanes_finite(), "non-finite swap rate")?;
        if duration == 0 {
            return Ok((swap_rate, T::one(), T::zero()));
        }
        req_num(
            swap_rate.val() > -1.,
            "duration adjustment requires swap_rate > -1",
        )?;
        let d = duration as f64;
        let x = -swap_rate.ln_1p();
        let r = -(x * d).exp_m1();
        let first = (x * (d + 1.)).exp() * d;
        let second = -(x * (d + 2.)).exp() * (d * (d + 1.));
        req_num(
            [r, first, second].iter().all(Real::all_lanes_finite),
            "non-finite duration-adjusted rate or derivative",
        )?;
        Ok((r, first, second))
    })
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
        let value = Self {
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
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), DsfCdiCmsError> {
        req_dates(
            self.start_date < self.end_date
                && self.payment_date > self.start_date
                && self.fixing_date <= self.payment_date
                && self.swap_start_date >= self.fixing_date,
            "invalid CMS dates",
        )?;
        req_terms(!self.swap_fixed_coupons.is_empty(), "empty CMS swap leg")?;
        let mut prev = self.swap_start_date;
        for c in &self.swap_fixed_coupons {
            req_dates(
                c.payment_date > prev && c.accrual_fraction.is_finite() && c.accrual_fraction > 0.0,
                "invalid CMS underlying coupon",
            )?;
            prev = c.payment_date;
        }
        req_terms(
            self.notional.all_lanes_finite()
                && self.notional.val() > 0.0
                && self.accrual_fraction.is_finite()
                && self.accrual_fraction > 0.0
                && self.gearing.all_lanes_finite()
                && self.spread.all_lanes_finite(),
            "invalid CMS coupon terms",
        )?;
        Ok(())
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
        Ok(duration_adjusted_rate_and_derivs(swap_rate, self.duration)?.0)
    }

    // Near the upper limit R(S) = 1 - (1+S)^(-d), the complementary
    // payment can remain material long after R itself has rounded to one.
    fn gap(&self, s: T, r: T, k: T) -> T {
        if self.duration > 0 && r.val() > 0.5 {
            let tail = (-s.ln_1p() * self.duration as f64).exp();
            (-self.gearing).mul_add(tail, coupon_gap(self.gearing, T::one(), self.spread, k))
        } else {
            coupon_gap(self.gearing, r, self.spread, k)
        }
    }

    // Return the exercise root and its signed distance from the forward.
    // Invert around F when mapping the strike would round away that gap.
    fn exercise_root(&self, f: T, k: T, gap: T) -> Option<(T, T)> {
        let raw = (k - self.spread) / self.gearing;
        let delta = gap / self.gearing;
        if self.duration == 0 {
            return Some((raw, -delta));
        }
        let d = self.duration as f64;
        let tail = (-f.ln_1p() * d).exp();
        if tail.val() > 0. && delta.val().abs() <= tail.val() * 0.5 {
            let x = (f + 1.) * (-(delta / tail).ln_1p() / d).exp_m1();
            return Some((f + x, x));
        }
        let log = if raw.val() > 0.5 {
            let distance = coupon_gap(self.gearing, T::one(), self.spread, k) / self.gearing;
            if distance.val() <= 0. {
                return None;
            }
            distance.ln()
        } else {
            (-raw).ln_1p()
        };
        let root = (-log / d).exp_m1();
        Some((root, root - f))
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

    fn quote(
        &self,
        forward: T,
        strike: T,
        gap: T,
        expiry: f64,
    ) -> Result<(OptionletModel<T>, T), DsfCdiCmsError> {
        let t = T::from_f64(expiry);
        let (model, vol) = match *self {
            Self::FlatNormal { vol } => (OptionletModel::Normal, vol),
            Self::FlatShiftedLognormal { vol, shift } => {
                (OptionletModel::ShiftedLognormal { shift }, vol)
            }
            Self::NormalSabr {
                alpha,
                beta,
                rho,
                nu,
            } => (
                OptionletModel::Normal,
                normal_sabr_vol(forward, strike, t, alpha, beta, rho, nu),
            ),
            Self::ShiftedSabr {
                alpha,
                beta,
                rho,
                nu,
                shift,
            } => {
                let vol = if alpha.val() == 0. || expiry == 0. {
                    T::zero()
                } else {
                    AdSabrSmile::try_new(forward + shift, t, alpha, beta, rho, nu)?
                        .vol_with_difference(strike + shift, gap)
                };
                (OptionletModel::ShiftedLognormal { shift }, vol)
            }
        };
        req_num(
            vol.all_lanes_finite() && vol.val() >= 0.,
            "invalid CMS swaption vol",
        )?;
        Ok((model, vol))
    }

    fn unit_option_price(
        &self,
        forward: T,
        strike: T,
        gap: T,
        expiry: f64,
        is_call: bool,
    ) -> Result<T, DsfCdiCmsError> {
        if self.min_strike_floor().is_some_and(|k| strike.val() <= k)
            || matches!(*self,Self::NormalSabr{beta,..} if beta.val()>0. && strike.val()<=0.)
        {
            return Ok(if is_call {
                gap.max_val(T::zero())
            } else {
                T::zero()
            });
        }
        let (model, vol) = self.quote(forward, strike, gap, expiry)?;
        Ok(model.unit_price_with_difference(forward, strike, gap, expiry, vol, is_call)?)
    }
}

/// Resolved normalized annuity mapping $\tilde{M}(S) = \frac{A_0}{P_p} M(S)$ with
/// $\mathbb{E}^{\mathbb{Q}^A}[\tilde{M}(S)] = 1$.
#[derive(Clone, Copy, Debug)]
enum ResolvedAnnuityMap<T: Real> {
    Linear { slope: T },
    Exponential { slope: T, inv_norm: T },
}

impl<T: Real> ResolvedAnnuityMap<T> {
    #[inline]
    fn eval_and_derivs(&self, offset: T) -> (T, T, T) {
        match *self {
            Self::Linear { slope } => (slope.mul_add(offset, T::one()), slope, T::zero()),
            Self::Exponential { slope, inv_norm } => {
                let m = (slope * offset).exp() * inv_norm;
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
///
/// Both mappings use the same finite strike domain for replication and
/// normalization. The linear approximation can assign negative weight to a
/// tail. A negative option or parity complement, or an exercise boundary
/// beyond the sign change with material negative mass, returns
/// [`DsfCdiCmsError::Numerical`].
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
        let value = Self {
            annuity_mapping,
            smile,
            lower_bound,
            upper_bound,
            quadrature_order,
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), DsfCdiCmsError> {
        self.smile.validate()?;
        if !self.lower_bound.is_finite()
            || !self.upper_bound.is_finite()
            || self.lower_bound >= self.upper_bound
            || !(4..=512).contains(&self.quadrature_order)
        {
            return Err(DsfCdiCmsError::InvalidTerms(
                "CMS TSR bounds must satisfy lower < upper and quadrature_order in 4..=512",
            ));
        }
        match self.annuity_mapping {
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
        Ok(())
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
        self.validate()?;
        coupon.validate()?;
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
                mapping: ResolvedAnnuityMap::Linear { slope: T::zero() },
                payment_df,
            });
        }

        let expiry = curve_time(as_of, coupon.fixing_date, curve_clock)?;
        let t_asof_f = curve_time(f_ref, as_of, curve_clock)?;
        checked_df(forward_curve, t_asof_f, "CMS forward df at as_of")?;

        let df_d = |d: Date| -> Result<T, DsfCdiCmsError> {
            Ok(
                checked_df(discount_curve, curve_time(d_ref, d, curve_clock)?, "CMS df")?
                    / df_asof_d,
            )
        };
        let (mut annuity, mut float_leg_pv) = (T::zero(), T::zero());
        let mut start = coupon.swap_start_date;
        let mut swap_dfs = Vec::with_capacity(coupon.swap_fixed_coupons.len());
        for c in &coupon.swap_fixed_coupons {
            let p_d = df_d(c.payment_date)?;
            let log = forecast_log_growth(start, c.payment_date, forward_curve, curve_clock)
                .map_err(|_| DsfCdiCmsError::Numerical("invalid CMS projection"))?;
            annuity += p_d * c.accrual_fraction;
            float_leg_pv += log.exp_m1() * p_d;
            start = c.payment_date;
            swap_dfs.push((c.payment_date, c.accrual_fraction, p_d));
        }
        if !annuity.all_lanes_finite() || annuity.val() <= 0.0 {
            return Err(DsfCdiCmsError::Numerical("non-positive CMS swap annuity"));
        }
        let s0 = float_leg_pv / annuity;
        req_num(s0.all_lanes_finite(), "non-finite CMS forward")?;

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
            let pay = curve_time(coupon.fixing_date, coupon.payment_date, curve_clock)?;
            let (mut gx, mut last) = (T::zero(), T::zero());
            let mut differences = Vec::with_capacity(swap_dfs.len());
            for &(pay_d, tau, p_d) in &swap_dfs {
                let u = curve_time(coupon.fixing_date, pay_d, curve_clock)?;
                let g = decay_ratio(mr * u) * u;
                gx += p_d * tau * g;
                let diff = crate::dated_cms::loading_difference(mr, pay, u);
                differences.push((Wide::from_f64(tau), [p_d, diff]));
                last = p_d * g;
            }
            let shifted = T::sum_products(&differences);
            let denom = s0.mul_add(gx, last);
            req_num(
                denom.all_lanes_finite() && denom.val() != 0.,
                "singular TSR annuity slope",
            )?;
            Ok(shifted / denom)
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
                slope,
                inv_norm: self.exponential_inv_norm(s0, expiry, slope, lower, upper)?,
            }
        } else {
            ResolvedAnnuityMap::Linear { slope }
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
        let integral = self.integrate_offsets(
            s0,
            expiry,
            T::from_f64(lower) - s0,
            T::from_f64(upper) - s0,
            |_, x| Ok(slope2 * (slope * x).exp()),
        )?;
        let norm = T::one() + integral;
        if !norm.all_lanes_finite() || norm.val() <= 0.0 {
            return Err(DsfCdiCmsError::Numerical(
                "non-positive Exponential TSR normalization",
            ));
        }
        Ok(T::one() / norm)
    }

    // Multiply the replication kernel by the OTM swaption in rate units.
    fn integrate_offsets(
        &self,
        s0: T,
        expiry: f64,
        lo: T,
        hi: T,
        mut kernel: impl FnMut(T, T) -> Result<T, DsfCdiCmsError>,
    ) -> Result<T, DsfCdiCmsError> {
        let (model, atm) = self.smile.quote(s0, s0, T::zero(), expiry)?;
        let width = atm
            * expiry.sqrt()
            * match model {
                OptionletModel::Normal => T::one(),
                OptionletModel::ShiftedLognormal { shift } => s0 + shift,
            };
        let rule = gauss_legendre(self.quadrature_order);
        integrate_smile(&rule, lo, hi, width, |x| {
            let k = s0 + x;
            Ok((
                kernel(k, x)?,
                self.smile
                    .unit_option_price(s0, k, -x, expiry, x.val() >= 0.)?,
            ))
        })
    }

    // E[M] = 1 in both mappings. Replicate M(S)(R(S) - R(F)) so the
    // correction survives when the geared forward is offset by the strike.
    fn coupon_gap_and_mean(
        &self,
        ctx: &ResolvedCmsContext<T>,
        cpn: &DurationAdjustedCmsCoupon<T>,
        strike: T,
    ) -> Result<(T, T), DsfCdiCmsError> {
        let f = ctx.forward_swap_rate;
        let d = cpn.duration;
        let (r0, _, _) = duration_adjusted_rate_and_derivs(f, d)?;
        let gap = cpn.gap(f, r0, strike);
        if ctx.is_fixed {
            return Ok((gap, gap));
        }
        let tail = (d > 0 && r0.val() > 0.5).then(|| (-f.ln_1p() * d as f64).exp());
        let adjustment = self.integrate_offsets(
            f,
            ctx.expiry,
            T::from_f64(ctx.lower) - f,
            T::from_f64(ctx.upper) - f,
            |u, x| {
                let (r, rp, rpp) = duration_adjusted_rate_and_derivs(u, d)?;
                let (m, mp, mpp) = ctx.mapping.eval_and_derivs(x);
                let change = if d == 0 {
                    x
                } else if let Some(tail) = tail {
                    tail - (-u.ln_1p() * d as f64).exp()
                } else {
                    r - r0
                };
                Ok(mpp * change + mp * rp * 2. + m * rpp)
            },
        )?;
        let mean = cpn.gearing.mul_add(adjustment, gap);
        req_num(mean.all_lanes_finite(), "non-finite CMS expectation")?;
        Ok((gap, mean))
    }

    fn option_in_coupon_units(
        &self,
        ctx: &ResolvedCmsContext<T>,
        cpn: &DurationAdjustedCmsCoupon<T>,
        strike: T,
        is_cap: bool,
    ) -> Result<T, DsfCdiCmsError> {
        let f = ctx.forward_swap_rate;
        let (gap, mean) = self.coupon_gap_and_mean(ctx, cpn, strike)?;
        if ctx.is_fixed {
            return Ok((if is_cap { gap } else { -gap }).max_val(T::zero()));
        }

        // Price the out-of-the-money side and recover its complement by
        // parity. A positive gearing makes a cap a call on the swap rate.
        let positive = cpn.gearing.val() > 0.;
        let cap = gap.val() < 0. || gap.val() == 0. && positive;
        let call = cap == positive;
        let sign = if cap { 1. } else { -1. };
        let mut premium = T::zero();
        if let Some((root, x0)) = cpn.exercise_root(f, strike, gap) {
            if let ResolvedAnnuityMap::Linear { slope } = ctx.mapping
                && slope.val() * x0.val() <= -1.
            {
                // Beyond F − 1/c the linear weight is negative. Its omitted
                // mass is |c| times the OTM swaption at that crossing.
                let mass = TapeScope::probe(|| {
                    let x = T::from_f64(-1. / slope.val());
                    self.smile
                        .unit_option_price(f, f + x, -x, ctx.expiry, call)
                        .map(|p| slope.val().abs() * p.val())
                })?;
                req_num(
                    mass <= 64. * f64::EPSILON,
                    "negative linear TSR mass at option strike",
                )?;
            }
            if ctx.lower < root.val() && root.val() < ctx.upper {
                let (_, rp, _) = duration_adjusted_rate_and_derivs(root, cpn.duration)?;
                let (m, _, _) = ctx.mapping.eval_and_derivs(x0);
                let boundary = cpn.gearing.abs()
                    * m
                    * rp
                    * self
                        .smile
                        .unit_option_price(f, root, -x0, ctx.expiry, call)?;
                let (lo, hi) = if call {
                    (x0, T::from_f64(ctx.upper) - f)
                } else {
                    (T::from_f64(ctx.lower) - f, x0)
                };
                let integral = self.integrate_offsets(f, ctx.expiry, lo, hi, |u, x| {
                    let (r, rp, rpp) = duration_adjusted_rate_and_derivs(u, cpn.duration)?;
                    let (m, mp, mpp) = ctx.mapping.eval_and_derivs(x);
                    Ok(
                        (mpp * cpn.gap(u, r, strike) + (mp * rp * 2. + m * rpp) * cpn.gearing)
                            * sign,
                    )
                })?;
                premium = boundary + integral;
            }
        }
        let other = premium - mean * sign;
        req_num(
            premium.val() >= 0. && other.val() >= 0.,
            "negative CMS optionlet or parity complement",
        )?;
        Ok(if is_cap == cap { premium } else { other })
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
                self.validate()?;
                coupon.validate()?;
                let d = if is_cap {
                    coupon.spread - strike
                } else {
                    strike - coupon.spread
                };
                if d.val() <= 0. || !coupon.gearing.has_nonzero_derivative_lanes() {
                    return Ok(d.max_val(T::zero()));
                }
                // Away from the strike, the live gearing derivative is the
                // signed expected index fixing even when the gearing is zero.
                let rate = self.swaplet_rate(
                    coupon,
                    as_of,
                    discount_curve,
                    forward_curve,
                    curve_clock,
                    historical_fixing,
                )?;
                return Ok(if is_cap { rate - strike } else { strike - rate });
            }
            let ctx = self.resolve_context(
                coupon,
                as_of,
                discount_curve,
                forward_curve,
                curve_clock,
                historical_fixing,
            )?;
            let rate = self.option_in_coupon_units(&ctx, coupon, strike, is_cap)?;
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
    /// Payment on or before `as_of` has zero NPV. The realized coupon
    /// diagnostics still require a fixing on and after the fixing date.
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
            let (_, swaplet_rate) = self.coupon_gap_and_mean(&ctx, coupon, T::zero())?;
            let coupon_amount = T::sum_products(&[(
                Wide::from_f64(coupon.accrual_fraction),
                [coupon.notional, swaplet_rate],
            )]);
            let npv = coupon_amount * ctx.payment_df;
            let duration_adjustment_atm =
                cms_duration_adjustment(ctx.forward_swap_rate, coupon.duration)?;
            if ![npv, swaplet_rate, coupon_amount, ctx.mapping.slope()]
                .iter()
                .all(Real::all_lanes_finite)
            {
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
