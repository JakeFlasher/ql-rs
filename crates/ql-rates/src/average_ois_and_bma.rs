//! Dated Arithmetic-Average Overnight Indexed Swaps (`DatedAverageOis`) with `rate_cutoff`
//! lock-out, historical fixings, and exact 1F Hull–White / LGM1F arithmetic-vs-compounded
//! timing convexity adjustment, plus Dated Fixed-vs-SIFMA/BMA Municipal Weekly Reset Swaps
//! (`DatedFixedBmaSwap`) with weekly Wednesday reset averaging and `implied_bma_ratio`.

use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_instruments::SwapType;
use ql_models::{CrossAssetError, IrLgm1fParametrization};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError,
};
use thiserror::Error;

/// Domain and numerical errors for [`DatedAverageOis`] and [`DatedFixedBmaSwap`].
#[derive(Debug, Error)]
pub enum AverageOisBmaError {
    #[error("invalid swap or coupon terms: {0}")]
    InvalidTerms(&'static str),
    #[error("invalid schedule, valuation, or curve dates: {0}")]
    InvalidDates(&'static str),
    #[error("missing historical fixing on {0:?}")]
    MissingFixing(Date),
    #[error("non-finite or non-positive numerical value: {0}")]
    Numerical(&'static str),
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Model(#[from] CrossAssetError),
}

use AverageOisBmaError::{
    InvalidDates as BadDate, InvalidTerms as BadTerm, MissingFixing, Numerical as Num,
};

type Res<T> = Result<T, AverageOisBmaError>;

macro_rules! ensure {
    ($c:expr, $e:expr) => {{
        let cond: bool = $c;
        if !cond {
            return Err($e);
        }
    }};
}

// =============================================================================
// Shared Curve & Fixed-Leg Helpers
// =============================================================================

#[inline]
fn yf(dc: &DayCounter, a: Date, b: Date) -> Res<f64> {
    ensure!(b >= a, BadDate("target date precedes reference date"));
    let t = dc.year_fraction(a, b, None, None);
    ensure!(
        t.is_finite() && t >= 0.0,
        BadDate("invalid curve year fraction")
    );
    Ok(t)
}

#[inline]
fn checked_df<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    target: Date,
    clock: &DayCounter,
    label: &'static str,
) -> Res<T> {
    let t = yf(clock, curve.reference_date(), target)?;
    let df = curve.discount_factor(t);
    ensure!(df.all_lanes_finite() && df.val() > 0.0, Num(label));
    Ok(df)
}

#[inline]
fn rel_df<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    df_asof: T,
    target: Date,
    clock: &DayCounter,
    label: &'static str,
) -> Res<T> {
    Ok(checked_df(curve, target, clock, label)? / df_asof)
}

#[inline]
fn fixed_sign<T: Real>(swap_type: SwapType) -> T {
    match swap_type {
        SwapType::Payer => -T::one(),
        SwapType::Receiver => T::one(),
    }
}

fn eval_fixed_coupons<T: Real, D: YieldTermStructure<T> + ?Sized>(
    coupons: &[(Date, T, T, f64)], // (payment_date, notional, rate, accrual_fraction)
    as_of: Date,
    discount: &D,
    df_d_asof: T,
    clock: &DayCounter,
) -> Res<(T, T)> {
    let (mut pv, mut ann) = (T::zero(), T::zero());
    for &(pay, notional, rate, tau) in coupons {
        if pay <= as_of {
            continue;
        }
        let df = rel_df(discount, df_d_asof, pay, clock, "fixed payment df")?;
        let n_tau_df = notional * tau * df;
        ann += n_tau_df;
        pv += n_tau_df * rate;
    }
    ensure!(
        pv.all_lanes_finite() && ann.all_lanes_finite(),
        Num("fixed leg PV")
    );
    Ok((pv, ann))
}

// =============================================================================
// 1. DatedAverageOis (Arithmetic-Average Overnight Indexed Swap)
// =============================================================================

/// Optional 1-factor Gaussian rate model for arithmetic-vs-compounded overnight timing convexity.
///
/// Under the payment-date forward measure $\mathbb{Q}^{T_p}$, an unfixed overnight deposit over
/// $[t_j, t_{j+1}]$ paid at $T_p \ge t_{j+1}$ has exact LGM1F expectation
/// $$\mathbb{E}_0^{\mathbb{Q}^{T_p}}\!\left[\frac{1}{P(t_j, t_{j+1})}\right]
/// = \frac{P(0, t_j)}{P(0, t_{j+1})} \exp\!\Bigl(-\bigl(H(t_{j+1}) - H(t_j)\bigr)\bigl(H(T_p) - H(t_{j+1})\bigr)\zeta(t_j)\Bigr).$$
#[derive(Clone, Debug, PartialEq)]
pub enum AverageOisConvexityModel<T: Real = f64> {
    /// Constant-parameter Hull–White 1F short-rate model $(\kappa, \sigma_{\mathrm{HW}})$.
    HullWhite1F { mean_reversion: T, volatility: T },
    /// General piecewise-parameter 1F Linear Gaussian Markov (`IrLgm1fParametrization`).
    Lgm1F(IrLgm1fParametrization<T>),
}

impl<T: Real> AverageOisConvexityModel<T> {
    fn to_lgm(&self) -> Res<IrLgm1fParametrization<T>> {
        match self {
            Self::HullWhite1F {
                mean_reversion,
                volatility,
            } => Ok(IrLgm1fParametrization::from_hull_white_constant(
                *mean_reversion,
                *volatility,
            )?),
            Self::Lgm1F(m) => Ok(m.clone()),
        }
    }
}

/// Fixed-leg coupon of a [`DatedAverageOis`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AverageOisFixedCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub notional: T,
    pub fixed_rate: T,
    pub accrual_fraction: f64,
}

/// Arithmetic-average overnight coupon of a [`DatedAverageOis`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AverageOisOvernightCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub notional: T,
    pub gearing: T,
    pub spread: T,
    pub accrual_fraction: f64,
    /// Number of lock-out business days at the end of the coupon period repeating the prior fixing.
    pub rate_cutoff: usize,
}

/// Per-coupon valuation diagnostics for the arithmetic-average overnight leg of [`DatedAverageOis`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AverageOisCouponValuation<T: Real = f64> {
    pub unadjusted_average_rate: T,
    pub convexity_adjustment_rate: T,
    pub arithmetic_average_rate: T,
    pub coupon_rate: T,
    pub amount: T,
    /// Unsigned coupon PV at `as_of` (zero if `payment_date <= as_of`).
    pub npv: T,
    /// Unsigned PV difference due to the Hull–White / LGM1F convexity adjustment.
    pub convexity_adjustment_npv: T,
    pub payment_discount_factor: T,
    pub total_weight: f64,
    pub sub_periods: usize,
    pub known_fixings: usize,
    pub projected_fixings: usize,
    pub locked_out_periods: usize,
}

/// Full valuation breakdown for [`DatedAverageOis`].
#[derive(Clone, Debug, PartialEq)]
pub struct AverageOisValuation<T: Real = f64> {
    /// Signed swap NPV (`fixed_leg_npv + overnight_leg_npv`).
    pub npv: T,
    /// Signed fixed-leg NPV (`< 0` for `SwapType::Payer`, `> 0` for `SwapType::Receiver`).
    pub fixed_leg_npv: T,
    /// Signed overnight-leg NPV (`> 0` for `SwapType::Payer`, `< 0` for `SwapType::Receiver`).
    pub overnight_leg_npv: T,
    pub fixed_annuity: T,
    pub overnight_annuity: T,
    pub fixed_leg_bps: T,
    pub overnight_leg_bps: T,
    pub fair_fixed_rate: Option<T>,
    pub fair_overnight_spread: Option<T>,
    /// Unsigned overnight-leg PV change from the optional convexity model ($\le 0$ for positive rates).
    pub convexity_adjustment_npv: T,
    pub coupon_valuations: Vec<AverageOisCouponValuation<T>>,
}

/// Dated Arithmetic-Average Overnight Indexed Swap (`QuantExt::AverageOIS`), e.g. USD FedFunds OIS.
///
/// Sign convention follows `ql-instruments::SwapType`: `SwapType::Payer` pays fixed and receives
/// the arithmetic-average overnight leg; `SwapType::Receiver` receives fixed and pays overnight.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedAverageOis<T: Real = f64> {
    pub swap_type: SwapType,
    pub fixed_coupons: Vec<AverageOisFixedCoupon<T>>,
    pub overnight_coupons: Vec<AverageOisOvernightCoupon<T>>,
    pub index_day_counter: DayCounter,
}

fn overnight_value_dates(start: Date, end: Date, cal: &BitsetCalendar) -> Res<Vec<Date>> {
    ensure!(
        start < end,
        BadDate("overnight coupon requires accrual_start < accrual_end")
    );
    let mut dates = vec![start];
    let mut cur = cal.try_advance(
        start,
        Period::Days(1),
        BusinessDayConvention::Following,
        false,
    )?;
    while cur < end {
        dates.push(cur);
        cur = cal.try_advance(
            cur,
            Period::Days(1),
            BusinessDayConvention::Following,
            false,
        )?;
    }
    dates.push(end);
    Ok(dates)
}

impl<T: Real> DatedAverageOis<T> {
    pub fn new(
        swap_type: SwapType,
        fixed_coupons: Vec<AverageOisFixedCoupon<T>>,
        overnight_coupons: Vec<AverageOisOvernightCoupon<T>>,
        index_day_counter: DayCounter,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                !fixed_coupons.is_empty() && !overnight_coupons.is_empty(),
                BadTerm("average OIS requires non-empty fixed and overnight legs")
            );
            for c in &fixed_coupons {
                let ok = c.accrual_start < c.accrual_end
                    && c.payment_date >= c.accrual_end
                    && c.accrual_fraction.is_finite()
                    && c.accrual_fraction > 0.0
                    && c.notional.all_lanes_finite()
                    && c.notional.val() > 0.0
                    && c.fixed_rate.all_lanes_finite();
                ensure!(ok, BadTerm("invalid average OIS fixed coupon"));
            }
            for c in &overnight_coupons {
                let ok = c.accrual_start < c.accrual_end
                    && c.payment_date >= c.accrual_end
                    && c.accrual_fraction.is_finite()
                    && c.accrual_fraction > 0.0
                    && c.notional.all_lanes_finite()
                    && c.notional.val() > 0.0
                    && c.gearing.all_lanes_finite()
                    && c.spread.all_lanes_finite();
                ensure!(ok, BadTerm("invalid average OIS overnight coupon"));
            }
            Ok(Self {
                swap_type,
                fixed_coupons,
                overnight_coupons,
                index_day_counter,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_schedules(
        swap_type: SwapType,
        notional: T,
        fixed_schedule: &Schedule,
        fixed_rate: T,
        fixed_day_counter: &DayCounter,
        fixed_payment_calendar: &BitsetCalendar,
        fixed_payment_convention: BusinessDayConvention,
        overnight_schedule: &Schedule,
        overnight_day_counter: &DayCounter,
        index_day_counter: DayCounter,
        overnight_payment_calendar: &BitsetCalendar,
        overnight_payment_convention: BusinessDayConvention,
        rate_cutoff: usize,
        gearing: T,
        spread: T,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let (fd, od) = (fixed_schedule.dates(), overnight_schedule.dates());
            ensure!(
                fd.len() >= 2 && od.len() >= 2,
                BadDate("schedules require >= 2 dates")
            );
            let fixed_coupons = fd
                .windows(2)
                .map(|w| {
                    let pay = fixed_payment_calendar.try_adjust(w[1], fixed_payment_convention)?;
                    let tau = fixed_day_counter.year_fraction(w[0], w[1], Some(w[0]), Some(w[1]));
                    Ok(AverageOisFixedCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        payment_date: pay.max(w[1]),
                        notional,
                        fixed_rate,
                        accrual_fraction: tau,
                    })
                })
                .collect::<Res<Vec<_>>>()?;
            let overnight_coupons = od
                .windows(2)
                .map(|w| {
                    let pay = overnight_payment_calendar
                        .try_adjust(w[1], overnight_payment_convention)?;
                    let tau =
                        overnight_day_counter.year_fraction(w[0], w[1], Some(w[0]), Some(w[1]));
                    Ok(AverageOisOvernightCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        payment_date: pay.max(w[1]),
                        notional,
                        gearing,
                        spread,
                        accrual_fraction: tau,
                        rate_cutoff,
                    })
                })
                .collect::<Res<Vec<_>>>()?;
            Self::new(
                swap_type,
                fixed_coupons,
                overnight_coupons,
                index_day_counter,
            )
        })
    }

    /// Evaluate without convexity adjustment (pure curve discounting).
    pub fn evaluate_discounting<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        fixing_calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<AverageOisValuation<T>> {
        self.evaluate(
            as_of,
            fixing_calendar,
            forward_curve,
            discount_curve,
            curve_clock,
            None,
            historical_fixing,
        )
    }

    /// Evaluate the arithmetic-average OIS with optional 1F Hull–White / LGM1F convexity adjustment.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        fixing_calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        convexity_model: Option<&AverageOisConvexityModel<T>>,
        mut historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<AverageOisValuation<T>> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                as_of >= discount_curve.reference_date() && as_of >= forward_curve.reference_date(),
                BadDate("as_of precedes curve reference_date")
            );
            let df_d_asof = checked_df(discount_curve, as_of, curve_clock, "discount as_of df")?;
            let lgm = convexity_model.map(|m| m.to_lgm()).transpose()?;

            let fixed_tuples: Vec<(Date, T, T, f64)> = self
                .fixed_coupons
                .iter()
                .map(|c| (c.payment_date, c.notional, c.fixed_rate, c.accrual_fraction))
                .collect();
            let (fixed_pv_u, fixed_annuity) =
                eval_fixed_coupons(&fixed_tuples, as_of, discount_curve, df_d_asof, curve_clock)?;

            let (mut on_pv_u, mut on_idx_pv_u, mut on_annuity, mut conv_pv_u) =
                (T::zero(), T::zero(), T::zero(), T::zero());
            let mut coupon_valuations = Vec::with_capacity(self.overnight_coupons.len());

            for c in &self.overnight_coupons {
                if c.payment_date <= as_of {
                    coupon_valuations.push(AverageOisCouponValuation {
                        unadjusted_average_rate: T::zero(),
                        convexity_adjustment_rate: T::zero(),
                        arithmetic_average_rate: T::zero(),
                        coupon_rate: T::zero(),
                        amount: T::zero(),
                        npv: T::zero(),
                        convexity_adjustment_npv: T::zero(),
                        payment_discount_factor: T::zero(),
                        total_weight: 0.0,
                        sub_periods: 0,
                        known_fixings: 0,
                        projected_fixings: 0,
                        locked_out_periods: 0,
                    });
                    continue;
                }

                let vdates =
                    overnight_value_dates(c.accrual_start, c.accrual_end, fixing_calendar)?;
                let n_p = vdates.len() - 1;
                ensure!(
                    c.rate_cutoff < n_p,
                    BadTerm("rate_cutoff must be strictly less than overnight sub-period count")
                );
                let lock_idx = n_p - 1 - c.rate_cutoff;
                let t_pay = yf(curve_clock, as_of, c.payment_date)?;
                let h_pay = lgm.as_ref().map(|m| m.h(t_pay));

                let mut sum_w = 0.0_f64;
                let (mut sum_unadj, mut sum_conv) = (T::zero(), T::zero());
                let (mut n_known, mut n_proj) = (0usize, 0usize);
                let mut locked_rate = (T::zero(), T::zero());

                for j in 0..n_p {
                    let (v0, v1) = (vdates[j], vdates[j + 1]);
                    let d_j = self.index_day_counter.year_fraction(v0, v1, None, None);
                    ensure!(
                        d_j.is_finite() && d_j > 0.0,
                        BadDate("non-positive overnight sub-period weight")
                    );
                    sum_w += d_j;

                    let (r_unadj, dr_conv) = if j > lock_idx {
                        locked_rate
                    } else {
                        let fix_date =
                            fixing_calendar.try_adjust(v0, BusinessDayConvention::Preceding)?;
                        let resolved = if fix_date < as_of {
                            let r = historical_fixing(fix_date).ok_or(MissingFixing(fix_date))?;
                            ensure!(
                                r.all_lanes_finite(),
                                Num("non-finite historical overnight fixing")
                            );
                            n_known += 1;
                            Some((r, T::zero()))
                        } else if fix_date == as_of {
                            if let Some(r) = historical_fixing(fix_date) {
                                ensure!(
                                    r.all_lanes_finite(),
                                    Num("non-finite as_of overnight fixing")
                                );
                                n_known += 1;
                                Some((r, T::zero()))
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        match resolved {
                            Some(pair) => pair,
                            None => {
                                n_proj += 1;
                                let val_start = fix_date;
                                let val_end = fixing_calendar.try_advance(
                                    val_start,
                                    Period::Days(1),
                                    BusinessDayConvention::Following,
                                    false,
                                )?;
                                let val_tau = self
                                    .index_day_counter
                                    .year_fraction(val_start, val_end, None, None);
                                ensure!(
                                    val_tau.is_finite() && val_tau > 0.0,
                                    BadDate("non-positive overnight deposit value-date accrual")
                                );
                                let df0 = checked_df(
                                    forward_curve,
                                    val_start,
                                    curve_clock,
                                    "ON start df",
                                )?;
                                let df1 =
                                    checked_df(forward_curve, val_end, curve_clock, "ON end df")?;
                                let r_fwd = (df0 - df1) / (df1 * val_tau);
                                let dr = if let (Some(m), Some(hp)) = (&lgm, h_pay) {
                                    let t_s = yf(curve_clock, as_of, val_start)?;
                                    let t_e = yf(curve_clock, as_of, val_end)?;
                                    if t_s > 0.0 {
                                        let (hs, he) = (m.h(t_s), m.h(t_e));
                                        let expo = -(he - hs) * (hp - he) * m.zeta(t_s);
                                        (df0 / df1) * expo.exp_m1() / val_tau
                                    } else {
                                        T::zero()
                                    }
                                } else {
                                    T::zero()
                                };
                                (r_fwd, dr)
                            }
                        }
                    };

                    if j == lock_idx {
                        locked_rate = (r_unadj, dr_conv);
                    }
                    sum_unadj += r_unadj * d_j;
                    sum_conv += dr_conv * d_j;
                }

                ensure!(sum_w > 0.0, Num("zero total overnight weight"));
                let unadj_avg = sum_unadj / sum_w;
                let conv_rate = sum_conv / sum_w;
                let arith_avg = unadj_avg + conv_rate;
                let cpn_rate = c.gearing * arith_avg + c.spread;
                let df_pay = rel_df(
                    discount_curve,
                    df_d_asof,
                    c.payment_date,
                    curve_clock,
                    "ON pay df",
                )?;
                let n_tau = c.notional * c.accrual_fraction;
                let amount = n_tau * cpn_rate;
                let c_npv = amount * df_pay;
                let c_conv_npv = n_tau * c.gearing * conv_rate * df_pay;

                on_annuity += n_tau * df_pay;
                on_idx_pv_u += n_tau * c.gearing * arith_avg * df_pay;
                on_pv_u += c_npv;
                conv_pv_u += c_conv_npv;

                coupon_valuations.push(AverageOisCouponValuation {
                    unadjusted_average_rate: unadj_avg,
                    convexity_adjustment_rate: conv_rate,
                    arithmetic_average_rate: arith_avg,
                    coupon_rate: cpn_rate,
                    amount,
                    npv: c_npv,
                    convexity_adjustment_npv: c_conv_npv,
                    payment_discount_factor: df_pay,
                    total_weight: sum_w,
                    sub_periods: n_p,
                    known_fixings: n_known,
                    projected_fixings: n_proj,
                    locked_out_periods: c.rate_cutoff,
                });
            }

            let sgn_fix = fixed_sign::<T>(self.swap_type);
            let fixed_leg_npv = sgn_fix * fixed_pv_u;
            let overnight_leg_npv = -sgn_fix * on_pv_u;
            let npv = fixed_leg_npv + overnight_leg_npv;
            let fixed_leg_bps = sgn_fix * fixed_annuity * 1e-4;
            let overnight_leg_bps = -sgn_fix * on_annuity * 1e-4;
            let fair_fixed_rate = (fixed_annuity.val() > 0.0).then(|| on_pv_u / fixed_annuity);
            let fair_overnight_spread =
                (on_annuity.val() > 0.0).then(|| (fixed_pv_u - on_idx_pv_u) / on_annuity);

            let ok = [
                npv,
                fixed_leg_npv,
                overnight_leg_npv,
                fixed_annuity,
                on_annuity,
                conv_pv_u,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
                && fair_fixed_rate.is_none_or(|v| v.all_lanes_finite())
                && fair_overnight_spread.is_none_or(|v| v.all_lanes_finite());
            ensure!(ok, Num("non-finite average OIS valuation"));

            Ok(AverageOisValuation {
                npv,
                fixed_leg_npv,
                overnight_leg_npv,
                fixed_annuity,
                overnight_annuity: on_annuity,
                fixed_leg_bps,
                overnight_leg_bps,
                fair_fixed_rate,
                fair_overnight_spread,
                convexity_adjustment_npv: conv_pv_u,
                coupon_valuations,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn npv<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        fixing_calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        convexity_model: Option<&AverageOisConvexityModel<T>>,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<T> {
        Ok(self
            .evaluate(
                as_of,
                fixing_calendar,
                forward_curve,
                discount_curve,
                curve_clock,
                convexity_model,
                historical_fixing,
            )?
            .npv)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fixed_leg_npv<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        fixing_calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        convexity_model: Option<&AverageOisConvexityModel<T>>,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<T> {
        Ok(self
            .evaluate(
                as_of,
                fixing_calendar,
                forward_curve,
                discount_curve,
                curve_clock,
                convexity_model,
                historical_fixing,
            )?
            .fixed_leg_npv)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn overnight_leg_npv<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        fixing_calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        convexity_model: Option<&AverageOisConvexityModel<T>>,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<T> {
        Ok(self
            .evaluate(
                as_of,
                fixing_calendar,
                forward_curve,
                discount_curve,
                curve_clock,
                convexity_model,
                historical_fixing,
            )?
            .overnight_leg_npv)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fair_fixed_rate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        fixing_calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        convexity_model: Option<&AverageOisConvexityModel<T>>,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<Option<T>> {
        Ok(self
            .evaluate(
                as_of,
                fixing_calendar,
                forward_curve,
                discount_curve,
                curve_clock,
                convexity_model,
                historical_fixing,
            )?
            .fair_fixed_rate)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fair_overnight_spread<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        fixing_calendar: &BitsetCalendar,
        forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        convexity_model: Option<&AverageOisConvexityModel<T>>,
        historical_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<Option<T>> {
        Ok(self
            .evaluate(
                as_of,
                fixing_calendar,
                forward_curve,
                discount_curve,
                curve_clock,
                convexity_model,
                historical_fixing,
            )?
            .fair_overnight_spread)
    }
}

// =============================================================================
// 2. DatedFixedBmaSwap (SIFMA / BMA Municipal Weekly Reset Swap)
// =============================================================================

/// Single weekly SIFMA / BMA reset sub-interval clipped to a coupon accrual period.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BmaWeeklyReset {
    /// Weekly Wednesday BMA fixing date (adjusted `Preceding` on `bma_calendar` if holiday).
    pub fixing_date: Date,
    /// Unclipped weekly effective start (Thursday).
    pub effective_start: Date,
    /// Unclipped weekly effective end (following Thursday, 7 calendar days later).
    pub effective_end: Date,
    /// Clipped accrual sub-interval start inside the coupon.
    pub accrual_start: Date,
    /// Clipped accrual sub-interval end inside the coupon.
    pub accrual_end: Date,
    /// Day weight $\delta_w = (\text{accrual\_end} - \text{accrual\_start})$ in calendar days.
    pub weight_days: u32,
}

/// Generate the exact weekly SIFMA / BMA Wednesday-reset sub-intervals partitioning
/// `[accrual_start, accrual_end]`, with $\sum_w \delta_w = (\text{accrual\_end} - \text{accrual\_start})$.
pub fn bma_weekly_resets(
    accrual_start: Date,
    accrual_end: Date,
    bma_calendar: &BitsetCalendar,
) -> Res<Vec<BmaWeeklyReset>> {
    ensure!(
        accrual_start < accrual_end,
        BadDate("BMA coupon requires accrual_start < accrual_end")
    );
    // Date::EPOCH (day 0) is Thursday, so `days().rem_euclid(7)` is the offset since Thursday.
    let offset = accrual_start.days().rem_euclid(7);
    let mut thu = Date::from_days(accrual_start.days() - offset);
    let mut resets =
        Vec::with_capacity(((accrual_end.days() - accrual_start.days()) / 7 + 2) as usize);

    while thu < accrual_end {
        let next_thu = thu.add_days(7);
        let wed = thu.add_days(-1);
        let fixing_date = bma_calendar.try_adjust(wed, BusinessDayConvention::Preceding)?;
        let sub_start = accrual_start.max(thu);
        let sub_end = accrual_end.min(next_thu);
        let days = sub_end.days() - sub_start.days();
        if days > 0 {
            resets.push(BmaWeeklyReset {
                fixing_date,
                effective_start: thu,
                effective_end: next_thu,
                accrual_start: sub_start,
                accrual_end: sub_end,
                weight_days: days as u32,
            });
        }
        thu = next_thu;
    }
    ensure!(
        !resets.is_empty(),
        BadDate("BMA coupon produced zero weekly resets")
    );
    Ok(resets)
}

/// Fixed-leg coupon of a [`DatedFixedBmaSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedBmaFixedCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub notional: T,
    pub fixed_rate: T,
    pub accrual_fraction: f64,
}

/// Weekly-averaged SIFMA / BMA floating coupon of a [`DatedFixedBmaSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedBmaFloatingCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub notional: T,
    pub gearing: T,
    pub spread: T,
    pub accrual_fraction: f64,
}

/// Per-coupon valuation diagnostics for the weekly-averaged BMA leg of [`DatedFixedBmaSwap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedBmaCouponValuation<T: Real = f64> {
    /// Day-weighted average BMA rate $\frac{1}{\Delta_p}\sum_{w=1}^{n_w} \delta_w I_{\text{BMA}}(t_w)$.
    pub bma_average_rate: T,
    /// Effective coupon rate $g \cdot \bar{I}_{\text{BMA}} + s$.
    pub coupon_rate: T,
    pub amount: T,
    /// Unsigned coupon PV at `as_of` (zero if `payment_date <= as_of`).
    pub npv: T,
    pub payment_discount_factor: T,
    pub total_days: u32,
    pub weekly_resets: usize,
    pub known_fixings: usize,
    pub projected_fixings: usize,
}

/// Full valuation output for [`DatedFixedBmaSwap`].
#[derive(Clone, Debug, PartialEq)]
pub struct FixedBmaSwapValuation<T: Real = f64> {
    /// Signed swap NPV (`fixed_leg_npv + bma_leg_npv`).
    pub npv: T,
    /// Signed fixed-leg NPV (`< 0` for `SwapType::Payer`, `> 0` for `SwapType::Receiver`).
    pub fixed_leg_npv: T,
    /// Signed BMA-leg NPV (`> 0` for `SwapType::Payer`, `< 0` for `SwapType::Receiver`).
    pub bma_leg_npv: T,
    pub fixed_annuity: T,
    pub bma_annuity: T,
    pub fixed_leg_bps: T,
    pub bma_leg_bps: T,
    pub fair_fixed_rate: Option<T>,
    /// Taxable benchmark par swap rate on the identical schedule (from the taxable curve).
    pub taxable_fair_fixed_rate: Option<T>,
    /// Implied tax-exempt BMA ratio `fair_fixed_rate / taxable_fair_fixed_rate`.
    pub implied_bma_ratio: Option<T>,
    pub coupon_valuations: Vec<FixedBmaCouponValuation<T>>,
}

/// Dated Fixed-vs-SIFMA/BMA Municipal Weekly Reset Swap (`QuantExt::FixedBMASwap`).
///
/// Sign convention follows `ql-instruments::SwapType`: `SwapType::Payer` pays fixed and receives
/// the weekly-averaged BMA floating leg; `SwapType::Receiver` receives fixed and pays BMA.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedFixedBmaSwap<T: Real = f64> {
    pub swap_type: SwapType,
    pub fixed_coupons: Vec<FixedBmaFixedCoupon<T>>,
    pub bma_coupons: Vec<FixedBmaFloatingCoupon<T>>,
    pub bma_index_day_counter: DayCounter,
}

impl<T: Real> DatedFixedBmaSwap<T> {
    pub fn new(
        swap_type: SwapType,
        fixed_coupons: Vec<FixedBmaFixedCoupon<T>>,
        bma_coupons: Vec<FixedBmaFloatingCoupon<T>>,
        bma_index_day_counter: DayCounter,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                !fixed_coupons.is_empty() && !bma_coupons.is_empty(),
                BadTerm("fixed-BMA swap requires non-empty fixed and BMA legs")
            );
            for c in &fixed_coupons {
                let ok = c.accrual_start < c.accrual_end
                    && c.payment_date >= c.accrual_end
                    && c.accrual_fraction.is_finite()
                    && c.accrual_fraction > 0.0
                    && c.notional.all_lanes_finite()
                    && c.notional.val() > 0.0
                    && c.fixed_rate.all_lanes_finite();
                ensure!(ok, BadTerm("invalid fixed-BMA fixed coupon"));
            }
            for c in &bma_coupons {
                let ok = c.accrual_start < c.accrual_end
                    && c.payment_date >= c.accrual_end
                    && c.accrual_fraction.is_finite()
                    && c.accrual_fraction > 0.0
                    && c.notional.all_lanes_finite()
                    && c.notional.val() > 0.0
                    && c.gearing.all_lanes_finite()
                    && c.spread.all_lanes_finite();
                ensure!(ok, BadTerm("invalid fixed-BMA floating coupon"));
            }
            Ok(Self {
                swap_type,
                fixed_coupons,
                bma_coupons,
                bma_index_day_counter,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_schedules(
        swap_type: SwapType,
        notional: T,
        fixed_schedule: &Schedule,
        fixed_rate: T,
        fixed_day_counter: &DayCounter,
        fixed_payment_calendar: &BitsetCalendar,
        fixed_payment_convention: BusinessDayConvention,
        bma_schedule: &Schedule,
        bma_day_counter: &DayCounter,
        bma_index_day_counter: DayCounter,
        bma_payment_calendar: &BitsetCalendar,
        bma_payment_convention: BusinessDayConvention,
        gearing: T,
        spread: T,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let (fd, bd) = (fixed_schedule.dates(), bma_schedule.dates());
            ensure!(
                fd.len() >= 2 && bd.len() >= 2,
                BadDate("schedules require >= 2 dates")
            );
            let fixed_coupons = fd
                .windows(2)
                .map(|w| {
                    let pay = fixed_payment_calendar.try_adjust(w[1], fixed_payment_convention)?;
                    let tau = fixed_day_counter.year_fraction(w[0], w[1], Some(w[0]), Some(w[1]));
                    Ok(FixedBmaFixedCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        payment_date: pay.max(w[1]),
                        notional,
                        fixed_rate,
                        accrual_fraction: tau,
                    })
                })
                .collect::<Res<Vec<_>>>()?;
            let bma_coupons = bd
                .windows(2)
                .map(|w| {
                    let pay = bma_payment_calendar.try_adjust(w[1], bma_payment_convention)?;
                    let tau = bma_day_counter.year_fraction(w[0], w[1], Some(w[0]), Some(w[1]));
                    Ok(FixedBmaFloatingCoupon {
                        accrual_start: w[0],
                        accrual_end: w[1],
                        payment_date: pay.max(w[1]),
                        notional,
                        gearing,
                        spread,
                        accrual_fraction: tau,
                    })
                })
                .collect::<Res<Vec<_>>>()?;
            Self::new(swap_type, fixed_coupons, bma_coupons, bma_index_day_counter)
        })
    }

    /// Evaluate using `discount_curve` as both the OIS discounting curve and the taxable
    /// benchmark reference curve for `implied_bma_ratio`.
    pub fn evaluate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        bma_calendar: &BitsetCalendar,
        bma_forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_bma_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<FixedBmaSwapValuation<T>> {
        self.evaluate_with_taxable_curve(
            as_of,
            bma_calendar,
            bma_forward_curve,
            discount_curve,
            discount_curve,
            curve_clock,
            historical_bma_fixing,
        )
    }

    /// Evaluate with distinct `bma_forward_curve`, `discount_curve`, and `taxable_forward_curve`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_taxable_curve<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
        TF: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        bma_calendar: &BitsetCalendar,
        bma_forward_curve: &F,
        discount_curve: &D,
        taxable_forward_curve: &TF,
        curve_clock: &DayCounter,
        mut historical_bma_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<FixedBmaSwapValuation<T>> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                as_of >= discount_curve.reference_date()
                    && as_of >= bma_forward_curve.reference_date()
                    && as_of >= taxable_forward_curve.reference_date(),
                BadDate("as_of precedes curve reference_date")
            );
            let df_d_asof = checked_df(discount_curve, as_of, curve_clock, "discount as_of df")?;

            let fixed_tuples: Vec<(Date, T, T, f64)> = self
                .fixed_coupons
                .iter()
                .map(|c| (c.payment_date, c.notional, c.fixed_rate, c.accrual_fraction))
                .collect();
            let (fixed_pv_u, fixed_annuity) =
                eval_fixed_coupons(&fixed_tuples, as_of, discount_curve, df_d_asof, curve_clock)?;

            let (mut bma_pv_u, mut bma_annuity, mut taxable_pv_u, mut taxable_annuity) =
                (T::zero(), T::zero(), T::zero(), T::zero());
            let mut coupon_valuations = Vec::with_capacity(self.bma_coupons.len());

            for c in &self.bma_coupons {
                if c.payment_date <= as_of {
                    coupon_valuations.push(FixedBmaCouponValuation {
                        bma_average_rate: T::zero(),
                        coupon_rate: T::zero(),
                        amount: T::zero(),
                        npv: T::zero(),
                        payment_discount_factor: T::zero(),
                        total_days: 0,
                        weekly_resets: 0,
                        known_fixings: 0,
                        projected_fixings: 0,
                    });
                    continue;
                }

                let resets = bma_weekly_resets(c.accrual_start, c.accrual_end, bma_calendar)?;
                let mut total_days = 0u32;
                let mut weighted_sum = T::zero();
                let (mut n_known, mut n_proj) = (0usize, 0usize);

                for r in &resets {
                    total_days += r.weight_days;
                    let rate_w = if r.fixing_date < as_of {
                        let fix = historical_bma_fixing(r.fixing_date)
                            .ok_or(MissingFixing(r.fixing_date))?;
                        ensure!(
                            fix.all_lanes_finite(),
                            Num("non-finite historical BMA fixing")
                        );
                        n_known += 1;
                        fix
                    } else if r.fixing_date == as_of {
                        if let Some(fix) = historical_bma_fixing(r.fixing_date) {
                            ensure!(fix.all_lanes_finite(), Num("non-finite as_of BMA fixing"));
                            n_known += 1;
                            fix
                        } else {
                            n_proj += 1;
                            let w_tau = self.bma_index_day_counter.year_fraction(
                                r.effective_start,
                                r.effective_end,
                                None,
                                None,
                            );
                            ensure!(
                                w_tau.is_finite() && w_tau > 0.0,
                                BadDate("BMA weekly accrual")
                            );
                            let p0 = checked_df(
                                bma_forward_curve,
                                r.effective_start,
                                curve_clock,
                                "BMA df0",
                            )?;
                            let p1 = checked_df(
                                bma_forward_curve,
                                r.effective_end,
                                curve_clock,
                                "BMA df1",
                            )?;
                            (p0 - p1) / (p1 * w_tau)
                        }
                    } else {
                        n_proj += 1;
                        let w_tau = self.bma_index_day_counter.year_fraction(
                            r.effective_start,
                            r.effective_end,
                            None,
                            None,
                        );
                        ensure!(
                            w_tau.is_finite() && w_tau > 0.0,
                            BadDate("BMA weekly accrual")
                        );
                        let p0 = checked_df(
                            bma_forward_curve,
                            r.effective_start,
                            curve_clock,
                            "BMA df0",
                        )?;
                        let p1 =
                            checked_df(bma_forward_curve, r.effective_end, curve_clock, "BMA df1")?;
                        (p0 - p1) / (p1 * w_tau)
                    };
                    weighted_sum += rate_w * f64::from(r.weight_days);
                }

                ensure!(total_days > 0, Num("zero total BMA period days"));
                let bma_avg = weighted_sum / f64::from(total_days);
                let cpn_rate = c.gearing * bma_avg + c.spread;
                let df_pay = rel_df(
                    discount_curve,
                    df_d_asof,
                    c.payment_date,
                    curve_clock,
                    "BMA pay df",
                )?;
                let n_tau = c.notional * c.accrual_fraction;
                let amount = n_tau * cpn_rate;
                let c_npv = amount * df_pay;

                // Equivalent taxable floating coupon on [max(accrual_start, as_of), accrual_end] for implied_bma_ratio.
                let tax_start = c.accrual_start.max(as_of);
                if c.accrual_end > tax_start {
                    let pt0 =
                        checked_df(taxable_forward_curve, tax_start, curve_clock, "taxable df0")?;
                    let pt1 = checked_df(
                        taxable_forward_curve,
                        c.accrual_end,
                        curve_clock,
                        "taxable df1",
                    )?;
                    let rem_tau = self.bma_index_day_counter.year_fraction(
                        tax_start,
                        c.accrual_end,
                        None,
                        None,
                    );
                    let full_tau = self.bma_index_day_counter.year_fraction(
                        c.accrual_start,
                        c.accrual_end,
                        None,
                        None,
                    );
                    if rem_tau > 0.0 && full_tau > 0.0 {
                        let w_tax = n_tau * (rem_tau / full_tau).clamp(0.0, 1.0) * df_pay;
                        taxable_annuity += w_tax;
                        taxable_pv_u += w_tax * ((pt0 - pt1) / (pt1 * rem_tau));
                    }
                }

                bma_annuity += n_tau * df_pay;
                bma_pv_u += c_npv;
                coupon_valuations.push(FixedBmaCouponValuation {
                    bma_average_rate: bma_avg,
                    coupon_rate: cpn_rate,
                    amount,
                    npv: c_npv,
                    payment_discount_factor: df_pay,
                    total_days,
                    weekly_resets: resets.len(),
                    known_fixings: n_known,
                    projected_fixings: n_proj,
                });
            }

            let sgn_fix = fixed_sign::<T>(self.swap_type);
            let fixed_leg_npv = sgn_fix * fixed_pv_u;
            let bma_leg_npv = -sgn_fix * bma_pv_u;
            let npv = fixed_leg_npv + bma_leg_npv;
            let fixed_leg_bps = sgn_fix * fixed_annuity * 1e-4;
            let bma_leg_bps = -sgn_fix * bma_annuity * 1e-4;
            let fair_fixed_rate = (fixed_annuity.val() > 0.0).then(|| bma_pv_u / fixed_annuity);
            let taxable_fair_fixed_rate = (fixed_annuity.val() > 0.0
                && taxable_annuity.val() > 0.0)
                .then(|| (taxable_pv_u / taxable_annuity) * (bma_annuity / fixed_annuity));
            let implied_bma_ratio = match (fair_fixed_rate, taxable_fair_fixed_rate) {
                (Some(bf), Some(tf)) if tf.val().abs() > 1e-14 => Some(bf / tf),
                _ => None,
            };

            let ok = [npv, fixed_leg_npv, bma_leg_npv, fixed_annuity, bma_annuity]
                .iter()
                .all(|v| v.all_lanes_finite())
                && fair_fixed_rate.is_none_or(|v| v.all_lanes_finite())
                && taxable_fair_fixed_rate.is_none_or(|v| v.all_lanes_finite())
                && implied_bma_ratio.is_none_or(|v| v.all_lanes_finite());
            ensure!(ok, Num("non-finite fixed-BMA swap valuation"));

            Ok(FixedBmaSwapValuation {
                npv,
                fixed_leg_npv,
                bma_leg_npv,
                fixed_annuity,
                bma_annuity,
                fixed_leg_bps,
                bma_leg_bps,
                fair_fixed_rate,
                taxable_fair_fixed_rate,
                implied_bma_ratio,
                coupon_valuations,
            })
        })
    }

    pub fn npv<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        bma_calendar: &BitsetCalendar,
        bma_forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_bma_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<T> {
        Ok(self
            .evaluate(
                as_of,
                bma_calendar,
                bma_forward_curve,
                discount_curve,
                curve_clock,
                historical_bma_fixing,
            )?
            .npv)
    }

    pub fn bma_leg_npv<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        bma_calendar: &BitsetCalendar,
        bma_forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_bma_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<T> {
        Ok(self
            .evaluate(
                as_of,
                bma_calendar,
                bma_forward_curve,
                discount_curve,
                curve_clock,
                historical_bma_fixing,
            )?
            .bma_leg_npv)
    }

    pub fn fixed_leg_npv<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        bma_calendar: &BitsetCalendar,
        bma_forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_bma_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<T> {
        Ok(self
            .evaluate(
                as_of,
                bma_calendar,
                bma_forward_curve,
                discount_curve,
                curve_clock,
                historical_bma_fixing,
            )?
            .fixed_leg_npv)
    }

    pub fn fair_fixed_rate<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        bma_calendar: &BitsetCalendar,
        bma_forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_bma_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<Option<T>> {
        Ok(self
            .evaluate(
                as_of,
                bma_calendar,
                bma_forward_curve,
                discount_curve,
                curve_clock,
                historical_bma_fixing,
            )?
            .fair_fixed_rate)
    }

    pub fn implied_bma_ratio<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        bma_calendar: &BitsetCalendar,
        bma_forward_curve: &F,
        discount_curve: &D,
        curve_clock: &DayCounter,
        historical_bma_fixing: impl FnMut(Date) -> Option<T>,
    ) -> Res<Option<T>> {
        Ok(self
            .evaluate(
                as_of,
                bma_calendar,
                bma_forward_curve,
                discount_curve,
                curve_clock,
                historical_bma_fixing,
            )?
            .implied_bma_ratio)
    }
}
