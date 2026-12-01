//! Common calibration equation for swaps with a dated fixed leg.
macro_rules! dated_swap_rate_helper {
    ($helper:ident, $swap:ident, $err:ident) => {
        use super::{$err, $swap};
        use crate::IndexMarket;
        use crate::SwapValuationDates;
        use ql_ad::{Dual, Real};
        use ql_curves::FrozenDiscount;
        use ql_curves::{
            DiscountCurve, FixingPolicy, IndexFixings, SingleCurveHelper, YieldTermStructure,
        };
        use ql_time::{Date, DayCounter};
        use std::any::Any;
        use std::sync::Arc;

        /// Fixed-rate par quote, in decimal annual rate units. The pillar covers the
        /// final payment of either leg and every deposit needed to project the coupon.
        #[derive(Clone)]
        pub struct $helper {
            swap: $swap,
            as_of: Date,
            history: IndexFixings,
            policy: FixingPolicy,
            projection_clock: DayCounter,
            spread: f64,
            quote: f64,
            discount: Option<(Arc<dyn YieldTermStructure<f64>>, DayCounter)>,
        }

        impl $helper {
            pub fn try_new(
                swap: $swap,
                as_of: Date,
                history: IndexFixings,
                policy: FixingPolicy,
                projection_clock: DayCounter,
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
            /// Discount on a separate curve and clock instead of the trial curve.
            pub fn with_discount_curve(
                mut self,
                curve: Arc<dyn YieldTermStructure<f64>>,
                clock: DayCounter,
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
            pub fn latest_relevant_date(&self) -> Date {
                self.swap.latest_relevant_date()
            }

            pub fn implied_quote<T: Real>(
                &self,
                trial: &impl YieldTermStructure<T>,
            ) -> Result<T, $err> {
                let market = IndexMarket {
                    as_of: self.as_of,
                    history: &self.history,
                    policy: self.policy,
                    forward: trial,
                    curve_clock: &self.projection_clock,
                };
                let external;
                let (discount, dc): (&dyn YieldTermStructure<T>, &DayCounter) = match &self.discount
                {
                    Some((curve, clock)) => {
                        external = FrozenDiscount(curve.as_ref());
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
                self.swap
                    .price(
                        &market,
                        discount,
                        dc,
                        SwapValuationDates {
                            npv_date,
                            ..SwapValuationDates::at(settlement)
                        },
                        T::zero(),
                        T::one(),
                        T::from_f64(self.spread),
                    )?
                    .fair_fixed_rate
                    .ok_or($err::InvalidTerms)
            }
            pub fn residual<T: Real>(&self, curve: &impl YieldTermStructure<T>) -> Result<T, $err> {
                let x = self.implied_quote(curve)? - self.quote;
                x.all_lanes_finite().then_some(x).ok_or($err::InvalidValue)
            }
        }
        impl SingleCurveHelper for $helper {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn pillar_time(&self, reference_date: Date) -> f64 {
                self.projection_clock.year_fraction(
                    reference_date,
                    self.latest_relevant_date(),
                    None,
                    None,
                )
            }
            fn quote_value(&self) -> f64 {
                self.quote
            }
            fn residual_curve(&self, curve: &DiscountCurve<f64>) -> f64 {
                self.residual(curve).unwrap_or(f64::NAN)
            }
            fn residual_curve_dual(&self, curve: &DiscountCurve<Dual<1>>) -> Dual<1> {
                self.residual(curve)
                    .unwrap_or_else(|_| Dual::from_value(f64::NAN))
            }
        }
    };
}
pub(crate) use dated_swap_rate_helper;
