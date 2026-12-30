//! Hagan ("Callable Swaps and Bermudan 'Exercise into Swaptions'") / Hunt–Kennedy static
//! replication of an irregular-notional / irregular-coupon European swaption via standard
//! market-quoted co-initial European swaptions (`HaganIrregularSwaptionEngine`).

use super::{DatedNonstandardSwap, DatedNonstandardSwaptionError};
use crate::{DatedEuropeanSwaption, DatedSwaptionSettlement, SwaptionVolQuery, SwaptionVolQuote};
use ql_ad::{Dual, Real, ScaledJetCoeff, try_ift_lift_1d_fallible};
use ql_curves::{CashflowDiscount, SwapValuationDates, YieldTermStructure};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IborCouponError, IndexMarket,
    SwapPayment,
};
use ql_math::{solve_monotone_spread_brent, try_brent_solve};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::collections::BTreeMap;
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

const MIN_DIAGONAL: f64 = 1e-14;

// The same triangular system determines the scalar root, its slope and
// the response to curve and contract inputs.
struct Basket<'a, T> {
    fair_rates: &'a [T],
    fixed_taus: &'a [f64],
    rhs: &'a [T],
    annuities: &'a [T],
    fixed_minus_float: T,
}

impl<T: Real> Basket<'_, T> {
    fn weights<U: Real>(
        &self,
        lambda: U,
        lift: impl Fn(T) -> U,
    ) -> Result<Vec<U>, DatedNonstandardSwaptionError> {
        let n = self.fair_rates.len();
        let mut w = vec![U::zero(); n];
        for r in (0..n).rev() {
            let tau = self.fixed_taus[r];
            let diag = (lift(self.fair_rates[r]) + lambda).mul_add(U::from_f64(tau), U::one());
            if !diag.all_lanes_finite() || diag.val() <= MIN_DIAGONAL {
                return Err(DatedNonstandardSwaptionError::InvalidValue);
            }
            let mut s = lift(self.rhs[r]);
            for (&rate, &weight) in self.fair_rates[r + 1..].iter().zip(&w[r + 1..]) {
                s -= (lift(rate) + lambda) * tau * weight;
            }
            w[r] = s / diag;
            if !w[r].all_lanes_finite() {
                return Err(DatedNonstandardSwaptionError::InvalidValue);
            }
        }
        Ok(w)
    }

    fn defect<U: Real>(
        &self,
        lambda: U,
        lift: impl Fn(T) -> U,
    ) -> Result<U, DatedNonstandardSwaptionError> {
        let w = self.weights(lambda, &lift)?;
        let annuity = w
            .iter()
            .zip(self.annuities)
            .fold(U::zero(), |sum, (&w, &a)| sum + w * lift(a));
        Ok(lift(self.fixed_minus_float) - lambda * annuity)
    }

    fn shift(&self) -> Result<T, DatedNonstandardSwaptionError> {
        use DatedNonstandardSwaptionError::InvalidValue;
        let scalar = |x| self.defect(x, T::val);
        // Keep the QuantLib bracket when valid. A long accrual can
        // put a pole inside it. Search from zero on the positive branch.
        let root = match (scalar(-0.5), scalar(0.5)) {
            (Ok(lo), Ok(hi))
                if lo.is_finite()
                    && hi.is_finite()
                    && (lo == 0. || hi == 0. || lo.is_sign_positive() != hi.is_sign_positive()) =>
            {
                try_brent_solve(scalar, -0.5, 0.5, 1e-13, 300, |_| InvalidValue)?
            }
            _ => {
                let initial = scalar(0.)?;
                let search = |dir| {
                    solve_monotone_spread_brent(initial, dir, 300, InvalidValue, |x| {
                        Ok(if (-0.95..=2.).contains(&x) {
                            scalar(x).ok()
                        } else {
                            None
                        })
                    })
                };
                search(initial.signum()).or_else(|_| search(-initial.signum()))?
            }
        };
        let slope = self
            .defect(Dual::<1>::variable(root, 0), |x| Dual::from_value(x.val()))?
            .d[0];
        try_ift_lift_1d_fallible(root, slope, |x| self.defect(x, |v| v), |_| InvalidValue)
    }
}

/// Replicate and price an irregular-notional / irregular-coupon European swaption via Hagan's
/// co-initial vanilla swaption decomposition (`HaganIrregularSwaptionEngine`).
///
/// Works for both `OptionletModel::Normal` (matching QuantLib `HaganIrregularSwaptionEngine`)
/// and `OptionletModel::ShiftedLognormal`, and propagates implicit quote sensitivities
/// through the replicating basket weights and shift $\lambda^*$.
/// The shift stays on the branch with positive replication diagonals.
/// A detached coupon or nonzero net exchange of principal on any exercise-leg
/// payment date returns `InvalidTerms`. Unfixed arrears coupons requiring a
/// timing model return `Coupon(IborCouponError::MissingTimingModel)`.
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

        let dates = SwapValuationDates::at(exercise);
        let mut fixed_periods = Vec::new();
        let mut float_periods = Vec::new();
        // Redemption amounts are already cash. Only opposite flows on
        // the same date can disappear from a coupon-only basket.
        let mut principal = BTreeMap::<Date, Vec<_>>::new();
        let mut exchange = |date, amount| {
            principal
                .entry(date)
                .or_default()
                .push((ScaledJetCoeff::from_f64(1.), [amount]));
        };
        for f in irregular_swap.fixed_leg() {
            if f.accrual_start < exercise || !dates.entitled(f.payment_date) {
                continue;
            }
            if let Some(amount) = f.redemption {
                exchange(f.payment_date, amount);
            } else {
                fixed_periods.push(f);
            }
        }
        for f in irregular_swap.floating_leg() {
            let payment = f.coupon.payment_date();
            if f.coupon.accrual_start() < exercise || !dates.entitled(payment) {
                continue;
            }
            if let Some(amount) = f.redemption {
                exchange(payment, -amount);
            } else if !f.entitled(dates) {
                return Err(DatedNonstandardSwaptionError::InvalidTerms);
            } else {
                float_periods.push(f);
            }
        }
        if fixed_periods.is_empty()
            || float_periods.is_empty()
            || principal
                .values()
                .any(|cash| ql_ad::sum_products(cash) != 0.)
        {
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
        let disc = CashflowDiscount::new(discount, discount_clock, origin)?;

        // The shift is invariant under a common change of cash units.
        let peak = fixed_periods
            .iter()
            .map(|f| f.notional.abs())
            .chain(float_periods.iter().map(|f| f.notional.abs()))
            .fold(0., f64::max);
        let unit = f64::from_bits(peak.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE);

        // Reshuffle floating spreads onto the fixed coupons at equal NPV.
        let n = fixed_periods.len();
        let mut discounts = Vec::with_capacity(n);
        let mut fxd_annuity = T::zero();
        for fp in &fixed_periods {
            let df = disc.at(fp.payment_date)?;
            discounts.push(df);
            fxd_annuity += df * ((fp.notional / unit) * fp.accrual_fraction);
        }
        if !fxd_annuity.all_lanes_finite() || fxd_annuity.val() == 0. {
            return Err(DatedNonstandardSwaptionError::InvalidTerms);
        }

        let mut unit_coupons = Vec::with_capacity(float_periods.len());
        let mut flt_no_spread_npv = T::zero();
        let mut spread_leg_npv = T::zero();
        for cp in &float_periods {
            let c = &cp.coupon;
            let df_p = disc.at(c.payment_date())?;
            let fwd = c
                .value(market, 1., T::one(), T::zero())
                .map_err(|error| match error {
                    IborCouponError::Index(e) => DatedNonstandardSwaptionError::Index(e),
                    e => DatedNonstandardSwaptionError::Coupon(e),
                })?
                .adjusted_fixing;
            unit_coupons.push((c.payment_date(), fwd * c.accrual_fraction() * df_p));
            let scale = (cp.notional / unit) * c.accrual_fraction();
            flt_no_spread_npv += cp.gearing * fwd * scale * df_p;
            spread_leg_npv += cp.spread * scale * df_p;
        }

        let spread_adjustment = spread_leg_npv / fxd_annuity;
        let mut adj_fxd_npv = T::zero();
        let mut fixed_taus = Vec::with_capacity(n);
        let mut annuities = Vec::with_capacity(n);
        let mut fair_rates = Vec::with_capacity(n);
        let mut rhs = Vec::with_capacity(n);
        let mut cum_ann = T::zero();
        for (r, fp) in fixed_periods.iter().enumerate() {
            let rate = fp.fixed_rate - spread_adjustment;
            let nominal = fp.notional / unit;
            let next = fixed_periods.get(r + 1).map_or(0., |p| p.notional / unit);
            let scale = nominal * fp.accrual_fraction;
            rhs.push(rate.mul_add(T::from_f64(scale), T::from_f64(nominal - next)));
            adj_fxd_npv += rate * scale * discounts[r];

            // Unit-notional annuity and par rate to this payment date.
            fixed_taus.push(fp.accrual_fraction);
            cum_ann += discounts[r] * fp.accrual_fraction;
            if cum_ann.val() <= 0.0 {
                return Err(DatedNonstandardSwaptionError::InvalidValue);
            }
            annuities.push(cum_ann);

            let mut unit_flt = T::zero();
            for &(pay, pv) in &unit_coupons {
                if pay <= fp.payment_date {
                    unit_flt += pv;
                }
            }
            fair_rates.push(unit_flt / cum_ann);
        }

        // A change of side negates both terms in the shift equation.
        let basket = Basket {
            fair_rates: &fair_rates,
            fixed_taus: &fixed_taus,
            rhs: &rhs,
            annuities: &annuities,
            fixed_minus_float: adj_fxd_npv - flt_no_spread_npv,
        };
        let lambda = basket.shift()?;
        let weights = basket.weights(lambda, |v| v)?;

        // Price standard swaptions in the original exercise direction.
        let index = irregular_swap.index().clone();
        let float_cal = Arc::new(index.fixing_calendar().clone());
        let float_bdc = index.business_day_convention();

        let mut total_npv = T::zero();
        let mut components = Vec::with_capacity(n);

        for i in 0..n {
            let w_i = weights[i];
            let term_date = fixed_periods[i].payment_date;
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
            let mut failure = None;
            let val = euro
                .price(
                    market,
                    discount,
                    discount_clock,
                    vol_reference,
                    vol_clock,
                    false,
                    |q| {
                        lookup(q).map_err(|e| {
                            failure = Some(e);
                            crate::DatedSwaptionError::InvalidValue
                        })
                    },
                )
                .map_err(|e| failure.unwrap_or_else(|| e.into()))?;
            let forward_i = val
                .details
                .as_ref()
                .map(|d| d.forward)
                .unwrap_or(fair_rates[i]);

            total_npv += w_i * val.npv;
            components.push(HaganIrregularComponent {
                maturity: term_date,
                weight: w_i * unit,
                strike: transformed_strike,
                forward: forward_i,
                standard_annuity: std_ann,
                component_npv: val.npv,
            });
        }

        let total_npv = total_npv * unit;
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
