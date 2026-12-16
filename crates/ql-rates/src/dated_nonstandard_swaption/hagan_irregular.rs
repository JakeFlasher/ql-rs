//! Hagan ("Callable Swaps and Bermudan 'Exercise into Swaptions'") / Hunt–Kennedy static
//! replication of an irregular-notional / irregular-coupon European swaption via standard
//! market-quoted co-initial European swaptions (`HaganIrregularSwaptionEngine`).

use super::{DatedNonstandardSwap, DatedNonstandardSwaptionError};
use crate::{DatedEuropeanSwaption, DatedSwaptionSettlement, SwaptionVolQuery, SwaptionVolQuote};
use ql_ad::{Real, try_ift_lift_1d};
use ql_curves::{CashflowDiscount, YieldTermStructure, forecast_log_growth};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IndexMarket, SwapPayment, SwapType,
};
use ql_math::brent_solve;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct HaganIrregularComponent<T: Real = f64> {
    pub maturity: Date,
    pub weight: T,
    pub strike: T,
    pub forward: T,
    pub standard_annuity: T,
    pub component_npv: T,
}

#[derive(Clone, Debug)]
pub struct HaganIrregularSwaptionValue<T: Real = f64> {
    pub npv: T,
    pub lambda: T,
    pub spread_adjustment: T,
    pub components: Vec<HaganIrregularComponent<T>>,
}

/// Conventions of the standard market-quoted vanilla swaps used to replicate an irregular swap.
#[derive(Clone, Debug)]
pub struct HaganStandardSwapConvention {
    pub fixed_tenor: Period,
    pub fixed_clock: DayCounter,
    pub fixed_convention: BusinessDayConvention,
    pub fixed_calendar: Arc<BitsetCalendar>,
    pub settlement: DatedSwaptionSettlement,
}

/// Solve the upper-triangular $n \times n$ Hagan replication system $M(\lambda) w = b$:
/// - $M_{r, r} = 1 + (S_r + \lambda)\tau_r$
/// - $M_{r, c} = (S_c + \lambda)\tau_r$ for $c > r$
fn solve_hagan_weights<T: Real>(
    fair_rates: &[T],
    fixed_taus: &[f64],
    rhs: &[T],
    lambda: T,
) -> Option<Vec<T>> {
    let n = fair_rates.len();
    let mut w = vec![T::zero(); n];
    for r in (0..n).rev() {
        let tau_r = fixed_taus[r];
        let diag = (fair_rates[r] + lambda).mul_add(T::from_f64(tau_r), T::one());
        if !diag.all_lanes_finite() || diag.val().abs() <= 1e-14 {
            return None;
        }
        let mut s = rhs[r];
        for c in (r + 1)..n {
            s -= (fair_rates[c] + lambda) * tau_r * w[c];
        }
        let wr = s / diag;
        if !wr.all_lanes_finite() {
            return None;
        }
        w[r] = wr;
    }
    Some(w)
}

/// Replicate and price an irregular-notional / irregular-coupon European swaption via Hagan's
/// co-initial vanilla swaption decomposition (`HaganIrregularSwaptionEngine`).
///
/// Works for both `OptionletModel::Normal` (matching QuantLib `HaganIrregularSwaptionEngine`)
/// and `OptionletModel::ShiftedLognormal`, and propagates exact `Dual`/`Dual2` AD sensitivities
/// through the replicating basket weights and shift $\lambda^*$.
#[allow(clippy::too_many_arguments)]
pub fn price_hagan_irregular_swaption<
    T: Real,
    F: YieldTermStructure<T> + ?Sized,
    D: YieldTermStructure<T> + ?Sized,
>(
    irregular_swap: &DatedNonstandardSwap<T>,
    exercise: Date,
    convention: &HaganStandardSwapConvention,
    market: &IndexMarket<'_, F>,
    discount: &D,
    discount_clock: &DayCounter,
    vol_reference: Date,
    vol_clock: &DayCounter,
    mut lookup: impl FnMut(
        SwaptionVolQuery<T>,
    ) -> Result<SwaptionVolQuote<T>, DatedNonstandardSwaptionError>,
) -> Result<HaganIrregularSwaptionValue<T>, DatedNonstandardSwaptionError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let origin = discount.reference_date();
        if exercise <= market.as_of || origin > exercise || vol_reference > exercise {
            return Err(DatedNonstandardSwaptionError::InvalidClock);
        }

        let fixed_periods: Vec<_> = irregular_swap
            .fixed_leg()
            .iter()
            .filter(|f| f.redemption.is_none() && f.accrual_start >= exercise)
            .collect();
        let float_periods: Vec<_> = irregular_swap
            .floating_leg()
            .iter()
            .filter(|c| c.redemption.is_none() && c.coupon.accrual_start() >= exercise)
            .collect();

        if fixed_periods.is_empty() || float_periods.is_empty() {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }
        if fixed_periods
            .windows(2)
            .any(|w| w[0].payment_date >= w[1].payment_date)
        {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }

        let start_date = fixed_periods[0]
            .accrual_start
            .min(float_periods[0].coupon.accrual_start());
        if start_date < exercise {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }

        let disc = CashflowDiscount::new(discount, discount_clock, origin)?;

        // Step 1: Reshuffle floating-leg spreads onto the fixed leg preserving swap NPV.
        let mut fxd_annuity = T::zero();
        for fp in &fixed_periods {
            fxd_annuity += disc.at(fp.payment_date)? * (fp.notional * fp.accrual_fraction);
        }
        if !fxd_annuity.all_lanes_finite() || fxd_annuity.val().abs() <= 1e-15 {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }

        let mut flt_no_spread_npv = T::zero();
        let mut spread_leg_npv = T::zero();
        for cp in &float_periods {
            let c = &cp.coupon;
            let df_p = disc.at(c.payment_date())?;
            let fwd = if let Some(h) = c.index().historical_fixing(
                c.fixing_date(),
                market.as_of,
                market.policy,
                market.history,
            )? {
                T::from_f64(h)
            } else {
                let s = c.fixing_value_date();
                let e = c.fixing_end_date();
                let tau = c.index().day_counter().year_fraction(s, e, None, None);
                forecast_log_growth(s, e, market.forward, market.curve_clock)?.exp_m1() / tau
            };
            let scale = cp.notional * c.accrual_fraction();
            flt_no_spread_npv += cp.gearing * fwd * scale * df_p;
            spread_leg_npv += cp.spread * scale * df_p;
        }

        let spread_adjustment = spread_leg_npv / fxd_annuity;
        let adj_fixed_rates: Vec<T> = fixed_periods
            .iter()
            .map(|fp| fp.fixed_rate - spread_adjustment)
            .collect();

        let mut adj_fxd_npv = T::zero();
        for (fp, &r_adj) in fixed_periods.iter().zip(&adj_fixed_rates) {
            adj_fxd_npv += r_adj * (fp.notional * fp.accrual_fraction) * disc.at(fp.payment_date)?;
        }
        let side_sign = if irregular_swap.side() == SwapType::Payer {
            1.0
        } else {
            -1.0
        };
        let target_npv = (flt_no_spread_npv - adj_fxd_npv) * side_sign;

        // Step 2: Build unit-notional co-initial swaplet annuities A_i and fair swap rates S_i
        // up to each fixed coupon payment date T_i.
        let n = fixed_periods.len();
        let mut expiries = Vec::with_capacity(n);
        let mut fixed_taus = Vec::with_capacity(n);
        let mut annuities = Vec::with_capacity(n);
        let mut fair_rates = Vec::with_capacity(n);

        let mut cum_ann = T::zero();
        for fp in &fixed_periods {
            let pay_i = fp.payment_date;
            expiries.push(pay_i);
            fixed_taus.push(fp.accrual_fraction);
            cum_ann += disc.at(pay_i)? * fp.accrual_fraction;
            if cum_ann.val() <= 0.0 {
                return Err(DatedNonstandardSwaptionError::InvalidValue);
            }
            annuities.push(cum_ann);

            let mut unit_flt = T::zero();
            for cp in &float_periods {
                let c = &cp.coupon;
                if c.payment_date() <= pay_i {
                    let fwd = if let Some(h) = c.index().historical_fixing(
                        c.fixing_date(),
                        market.as_of,
                        market.policy,
                        market.history,
                    )? {
                        T::from_f64(h)
                    } else {
                        let s = c.fixing_value_date();
                        let e = c.fixing_end_date();
                        let tau = c.index().day_counter().year_fraction(s, e, None, None);
                        forecast_log_growth(s, e, market.forward, market.curve_clock)?.exp_m1()
                            / tau
                    };
                    unit_flt += fwd * c.accrual_fraction() * disc.at(c.payment_date())?;
                }
            }
            fair_rates.push(unit_flt / cum_ann);
        }

        let mut rhs = Vec::with_capacity(n);
        for r in 0..n {
            let n_r = fixed_periods[r].notional;
            let tau_r = fixed_periods[r].accrual_fraction;
            let principal_step = if r + 1 < n {
                n_r - fixed_periods[r + 1].notional
            } else {
                n_r
            };
            rhs.push(
                adj_fixed_rates[r].mul_add(T::from_f64(n_r * tau_r), T::from_f64(principal_step)),
            );
        }

        // Step 3: Solve defect(lambda) = -target_npv - side_sign * lambda * \sum_i w_i(lambda) * A_i = 0.
        let fair_f64: Vec<f64> = fair_rates.iter().map(|v| v.val()).collect();
        let rhs_f64: Vec<f64> = rhs.iter().map(|v| v.val()).collect();
        let ann_f64: Vec<f64> = annuities.iter().map(|v| v.val()).collect();
        let target_f64 = target_npv.val();

        let defect_primal = |lam: f64| -> f64 {
            let Some(w) = solve_hagan_weights(&fair_f64, &fixed_taus, &rhs_f64, lam) else {
                return f64::NAN;
            };
            let sum_wa: f64 = w.iter().zip(&ann_f64).map(|(wi, ai)| wi * ai).sum();
            -target_f64 - side_sign * lam * sum_wa
        };

        // Bracket lambda around [-0.5, 0.5] (matching QuantLib HaganIrregularSwaptionEngine), widening if needed.
        let mut lo = -0.5;
        let mut hi = 0.5;
        if defect_primal(lo) * defect_primal(hi) > 0.0 {
            lo = -0.95;
            hi = 2.0;
        }
        let lambda_root = brent_solve(defect_primal, lo, hi, 1e-13, 300)
            .map_err(|_| DatedNonstandardSwaptionError::InvalidValue)?;

        // Exact 1st derivative F_lambda(theta, lambda*) over T (preserving mixed partials F_{theta,lambda}
        // for Dual2 Hessians!) and scalar 2nd derivative F_{lambda,lambda} for `try_ift_lift_1d`:
        let lam_t0 = T::from_f64(lambda_root);
        let w_t0 = solve_hagan_weights(&fair_rates, &fixed_taus, &rhs, lam_t0)
            .ok_or(DatedNonstandardSwaptionError::InvalidValue)?;
        let mut drhs_dlam = Vec::with_capacity(n);
        for r in 0..n {
            let mut tail = T::zero();
            for &wc in &w_t0[r..] {
                tail += wc;
            }
            drhs_dlam.push(-tail * fixed_taus[r]);
        }
        let dw_dlam_t0 = solve_hagan_weights(&fair_rates, &fixed_taus, &drhs_dlam, lam_t0)
            .ok_or(DatedNonstandardSwaptionError::InvalidValue)?;
        let sum_wa_t0 = w_t0
            .iter()
            .zip(&annuities)
            .fold(T::zero(), |acc, (&wi, &ai)| acc + wi * ai);
        let sum_dwa_t0 = dw_dlam_t0
            .iter()
            .zip(&annuities)
            .fold(T::zero(), |acc, (&dwi, &ai)| acc + dwi * ai);
        let f_x_t = -(sum_wa_t0 + sum_dwa_t0 * lambda_root) * side_sign;

        let fair_d2: Vec<ql_ad::Dual2<1>> = fair_f64
            .iter()
            .map(|&x| ql_ad::Dual2::from_value(x))
            .collect();
        let rhs_d2: Vec<ql_ad::Dual2<1>> = rhs_f64
            .iter()
            .map(|&x| ql_ad::Dual2::from_value(x))
            .collect();
        let lam_d2 = ql_ad::Dual2::<1>::variable(lambda_root, 0);
        let w_d2 = solve_hagan_weights(&fair_d2, &fixed_taus, &rhs_d2, lam_d2)
            .ok_or(DatedNonstandardSwaptionError::InvalidValue)?;
        let sum_wa_d2 = w_d2
            .iter()
            .zip(&ann_f64)
            .fold(ql_ad::Dual2::<1>::from_value(0.0), |acc, (wi, &ai)| {
                acc + *wi * ai
            });
        let def_d2 = ql_ad::Dual2::from_value(-target_f64) - lam_d2 * sum_wa_d2 * side_sign;

        let lambda = try_ift_lift_1d(
            lambda_root,
            |lam_t: T| {
                let Some(wt) = solve_hagan_weights(&fair_rates, &fixed_taus, &rhs, lam_t) else {
                    return T::from_f64(f64::NAN);
                };
                let sum_wa = wt
                    .iter()
                    .zip(&annuities)
                    .fold(T::zero(), |acc, (&wi, &ai)| acc + wi * ai);
                -target_npv - lam_t * sum_wa * side_sign
            },
            f_x_t,
            def_d2.d2[0][0],
        )
        .map_err(|_| DatedNonstandardSwaptionError::InvalidValue)?;

        let weights = solve_hagan_weights(&fair_rates, &fixed_taus, &rhs, lambda)
            .ok_or(DatedNonstandardSwaptionError::InvalidValue)?;

        // Step 4: Price replicating standard vanilla swaptions and sum weighted PVs.
        let index = irregular_swap.index().clone();
        let float_cal = Arc::new(index.fixing_calendar().clone());
        let float_bdc = index.business_day_convention();

        let mut total_npv = T::zero();
        let mut components = Vec::with_capacity(n);

        for i in 0..n {
            let w_i = weights[i];
            let term_date = expiries[i];
            let fixed_sched = ScheduleBuilder::new(
                start_date,
                term_date,
                convention.fixed_tenor,
                convention.fixed_calendar.clone(),
            )
            .rule(DateGenerationRule::Backward)
            .convention(convention.fixed_convention)
            .termination_convention(convention.fixed_convention)
            .end_of_month(false)
            .try_build()?;
            let float_sched =
                ScheduleBuilder::new(start_date, term_date, index.tenor(), float_cal.clone())
                    .rule(DateGenerationRule::Backward)
                    .convention(float_bdc)
                    .termination_convention(float_bdc)
                    .end_of_month(false)
                    .try_build()?;

            let std_swap = DatedIborSwap::from_schedules(
                &fixed_sched,
                &float_sched,
                DatedIborSwapTerms {
                    side: irregular_swap.side(),
                    notional: 1.0,
                    index: index.clone(),
                    fixed_tenor: convention.fixed_tenor,
                    float_tenor: index.tenor(),
                    fixed_clock: convention.fixed_clock.clone(),
                    float_clock: index.day_counter().clone(),
                    fixed_payment: SwapPayment {
                        calendar: &convention.fixed_calendar,
                        convention: convention.fixed_convention,
                        lag_business_days: 0,
                    },
                    float_payment: SwapPayment {
                        calendar: &float_cal,
                        convention: float_bdc,
                        lag_business_days: 0,
                    },
                    coupon_convention: IborCouponConvention::default(),
                },
            )?;

            let mut std_ann = T::zero();
            for f in std_swap.fixed_leg() {
                std_ann += disc.at(f.payment_date)? * f.fraction;
            }
            if !std_ann.all_lanes_finite() || std_ann.val() <= 0.0 {
                return Err(DatedNonstandardSwaptionError::InvalidValue);
            }

            let transformed_strike = (fair_rates[i] + lambda) * annuities[i] / std_ann;
            let euro = DatedEuropeanSwaption::new(
                std_swap,
                exercise,
                transformed_strike,
                T::zero(),
                convention.settlement,
            )?;
            let val = euro.price(
                market,
                discount,
                discount_clock,
                vol_reference,
                vol_clock,
                false,
                |q| lookup(q).map_err(|_| crate::DatedSwaptionError::InvalidValue),
            )?;
            let forward_i = val
                .details
                .as_ref()
                .map(|d| d.forward)
                .unwrap_or(fair_rates[i]);

            total_npv += w_i * val.npv;
            components.push(HaganIrregularComponent {
                maturity: term_date,
                weight: w_i,
                strike: transformed_strike,
                forward: forward_i,
                standard_annuity: std_ann,
                component_npv: val.npv,
            });
        }

        if !total_npv.all_lanes_finite()
            || !lambda.all_lanes_finite()
            || !spread_adjustment.all_lanes_finite()
            || components.iter().any(|c| {
                ![
                    c.weight,
                    c.strike,
                    c.forward,
                    c.standard_annuity,
                    c.component_npv,
                ]
                .iter()
                .all(|v| v.all_lanes_finite())
            })
        {
            return Err(DatedNonstandardSwaptionError::InvalidValue);
        }

        Ok(HaganIrregularSwaptionValue {
            npv: total_npv,
            lambda,
            spread_adjustment,
            components,
        })
    })
}
