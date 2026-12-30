//! Calibration helpers for dated swaps and coupons.

use crate::{
    IborCoupon, IborCouponConvention, IborCouponError, OvernightConvention, OvernightCoupon,
    OvernightCouponError, SwapPayment,
};
use ql_curves::{DatedCashflowError, RateIndex};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError};
use std::sync::Arc;

// Keep each leg's index cash and quoted spread separate until the two
// legs have netted. A common spread can dwarf the whole swap value.
pub(crate) fn net_coupon_cash<T: ql_ad::Real>(
    (received, spread, annuity): (T, T, T),
    (paid, other_spread, other_annuity): (T, T, T),
) -> T {
    if [spread, other_spread]
        .iter()
        .all(|v| v.val() == 0. && !v.has_nonzero_derivative_lanes())
    {
        return received - paid;
    }
    let a = spread.val() * annuity.val();
    let b = other_spread.val() * other_annuity.val();
    let gap = ((received.val() + a) - (paid.val() + b)).abs();
    let peak = received
        .val()
        .abs()
        .max(paid.val().abs())
        .max(a.abs())
        .max(b.abs());
    if gap.is_finite()
        && gap > 1e-6 * peak
        && [received, spread, annuity, paid, other_spread, other_annuity]
            .iter()
            .all(|v| !v.has_nonzero_derivative_lanes())
    {
        return T::from_f64((received.val() + a) - (paid.val() + b));
    }
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    T::sum_products(&[
        (one, [received, T::one()]),
        (one, [spread, annuity]),
        (-one, [paid, T::one()]),
        (-one, [other_spread, other_annuity]),
    ])
}

// Use the same discounted accrual units as CashflowDiscount::fixed_annuity_on.
pub(crate) fn discounted_accrual<T: ql_ad::Real>(df: T, tau: f64, notional: f64) -> T {
    // In the regular range both product remainders fit. Fall back to the
    // same wide contraction as the fixed leg at the limits or a half tick.
    const MIN: f64 = f64::MIN_POSITIVE / (f64::EPSILON * f64::EPSILON);
    let face = tau * notional;
    let pv = face * df.val();
    if !df.has_nonzero_derivative_lanes() && face >= MIN && pv >= MIN && pv.is_finite() {
        let residual = face.mul_add(df.val(), -pv) + tau.mul_add(notional, -face) * df.val();
        let tick = if residual > 0. {
            pv.next_up() - pv
        } else {
            pv - pv.next_down()
        };
        if (2. * residual.abs() - tick).abs() > 8. * f64::EPSILON * tick {
            return T::from_f64(pv + residual);
        }
    }
    T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(tau) * notional, [df])])
}

// QuantLib FloatingLeg uses the schedule roll for term IBOR stubs.
// OvernightLeg uses the payment adjustment for its reference periods.
pub(crate) fn funding_references(
    schedule: &Schedule,
    tenor: Period,
    overnight: bool,
    payment: BusinessDayConvention,
) -> Result<Vec<(Date, Date)>, TimeError> {
    let adjustment = if overnight {
        payment
    } else {
        schedule.convention
    };
    schedule.floating_coupon_reference_periods(tenor, adjustment)
}

pub(crate) fn resolve_funding_leg<C, E>(
    schedule: &Schedule,
    tenor: Period,
    index: Arc<RateIndex>,
    clock: &DayCounter,
    payment: SwapPayment<'_>,
    ibor: (IborCouponConvention, fn(IborCoupon) -> C),
    overnight: (OvernightConvention, fn(OvernightCoupon) -> C),
) -> Result<(Vec<C>, Date), E>
where
    E: From<TimeError>
        + From<DatedCashflowError>
        + From<IborCouponError>
        + From<OvernightCouponError>,
{
    let is_on = index.is_overnight();
    let refs = funding_references(schedule, tenor, is_on, payment.convention)?;
    let mut latest = schedule.dates()[0];
    let mut coupons = Vec::with_capacity(refs.len());
    for (w, rr) in schedule.dates().windows(2).zip(refs) {
        let pay = payment.pay(w[1])?;
        latest = latest.max(pay);
        if is_on {
            let c = OvernightCoupon::resolve_with_periods(
                index.clone(),
                w[0],
                w[1],
                pay,
                clock.clone(),
                overnight.0,
                Some(rr),
                None,
            )?;
            latest = latest.max(c.latest_observation_maturity());
            coupons.push(overnight.1(c));
        } else {
            let c = IborCoupon::resolve(
                index.clone(),
                w[0],
                w[1],
                pay,
                clock.clone(),
                Some(rr),
                ibor.0,
            )?;
            latest = latest.max(c.fixing_end_date());
            coupons.push(ibor.1(c));
        }
    }
    Ok((coupons, latest))
}

macro_rules! impl_single_curve_helper {
    ($ty:ty, clock: $clock:ident, pillar: |$self_id:ident| $pillar:expr) => {
        ql_curves::impl_single_curve_helper!($ty, |$self_id| (
            &$self_id.$clock,
            $pillar,
            $self_id.quote
        ));
    };
}

macro_rules! dated_swap_rate_helper {
    ($helper:ident, $swap:ident, $err:ident) => {
        /// Fixed-rate par quote, in decimal annual rate units. The pillar covers the
        /// final payment of either leg and every deposit needed to project the coupon.
        #[derive(Clone)]
        pub struct $helper {
            swap: $swap,
            as_of: ql_time::Date,
            history: ql_curves::IndexFixings,
            policy: ql_curves::FixingPolicy,
            projection_clock: ql_time::DayCounter,
            spread: f64,
            quote: f64,
            discount: Option<(
                std::sync::Arc<dyn ql_curves::YieldTermStructure<f64>>,
                ql_time::DayCounter,
            )>,
        }

        impl $helper {
            pub fn try_new(
                swap: $swap,
                as_of: ql_time::Date,
                history: ql_curves::IndexFixings,
                policy: ql_curves::FixingPolicy,
                projection_clock: ql_time::DayCounter,
                spread: f64,
                quote: f64,
            ) -> Result<Self, $err> {
                if !spread.is_finite() || !quote.is_finite() {
                    return Err($err::InvalidValue);
                }
                if !swap.fixed.iter().any(|p| p.payment_date > as_of) {
                    return Err($err::InvalidTerms);
                }
                Ok(Self {
                    swap,
                    as_of,
                    history,
                    policy,
                    projection_clock,
                    spread,
                    quote,
                    discount: None,
                })
            }
            crate::dated_swap_helper::fixed_quote_methods!(
                $swap, $err, price, |h, T| T::from_f64(h.spread)
            );
        }
        crate::dated_swap_helper::impl_single_curve_helper!(
            $helper,
            clock: projection_clock,
            pillar: |s| s.latest_relevant_date()
        );
    };
}

// The product supplies its pricing method and floating-rate arguments.
macro_rules! fixed_quote_methods {
    ($swap:ident, $err:ident, $price:ident, |$this:ident, $t:ident| $($arg:expr),+ $(,)?) => {
        /// Discount on a separate curve and clock instead of the trial curve.
        pub fn with_discount_curve(
            mut self,
            curve: std::sync::Arc<dyn ql_curves::YieldTermStructure<f64>>,
            clock: ql_time::DayCounter,
        ) -> Result<Self, $err> {
            if !self
                .swap
                .fixed
                .iter()
                .any(|p| p.payment_date > curve.reference_date())
            {
                return Err($err::InvalidTerms);
            }
            self.discount = Some((curve, clock));
            Ok(self)
        }
        pub fn latest_relevant_date(&self) -> ql_time::Date {
            self.swap.latest_relevant_date()
        }
        pub fn swap(&self) -> &$swap {
            &self.swap
        }
        pub fn as_of(&self) -> ql_time::Date {
            self.as_of
        }
        pub fn quote(&self) -> f64 {
            self.quote
        }
        pub fn with_quote(mut self, quote: f64) -> Result<Self, $err> {
            if !quote.is_finite() {
                return Err($err::InvalidValue);
            }
            self.quote = quote;
            Ok(self)
        }

        pub fn implied_quote<$t: ql_ad::Real>(
            &self,
            trial: &impl ql_curves::YieldTermStructure<$t>,
        ) -> Result<$t, $err> {
            ql_ad::TapeScope::rollback_on_err(|| {
                let market = crate::IndexMarket {
                    as_of: self.as_of,
                    history: &self.history,
                    policy: self.policy,
                    forward: trial,
                    curve_clock: &self.projection_clock,
                };
                let external;
                let (discount, dc): (
                    &dyn ql_curves::YieldTermStructure<$t>,
                    &ql_time::DayCounter,
                ) = match &self.discount {
                    Some((curve, clock)) => {
                        external = ql_curves::FrozenDiscount(curve.as_ref());
                        (&external, clock)
                    }
                    None => (trial, &self.projection_clock),
                };
                // Spot curves can start after the fixing cut-off. The discount
                // origin sets the first possible settlement, while the trial
                // forward curve must cover only deposits actually forecast.
                let settlement = self.as_of.max(discount.reference_date());
                // The par quote is invariant to the NPV numeraire. In particular,
                // when all remaining payments coincide their common DF must cancel
                // exactly, not supply spurious information through rounding.
                let npv_date = self
                    .swap
                    .fixed
                    .iter()
                    .map(|p| p.payment_date)
                    .find(|&pay| pay > settlement)
                    .ok_or($err::InvalidTerms)?;
                let $this = self;
                self.swap
                    .$price(
                        &market,
                        discount,
                        dc,
                        crate::SwapValuationDates {
                            npv_date,
                            ..crate::SwapValuationDates::at(settlement)
                        },
                        $t::zero(),
                        $t::one(),
                        $($arg),+,
                    )?
                    .fair_fixed_rate
                    .ok_or($err::InvalidTerms)
            })
        }
        pub fn residual<T: ql_ad::Real>(
            &self,
            curve: &impl ql_curves::YieldTermStructure<T>,
        ) -> Result<T, $err> {
            ql_ad::TapeScope::rollback_on_err(|| {
                let x = self.implied_quote(curve)? - self.quote;
                x.all_lanes_finite().then_some(x).ok_or($err::InvalidValue)
            })
        }
    };
}

pub(crate) use {dated_swap_rate_helper, fixed_quote_methods, impl_single_curve_helper};
