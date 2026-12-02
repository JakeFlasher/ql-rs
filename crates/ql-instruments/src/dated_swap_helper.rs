//! Common calibration helpers, ex-coupon accrual fractions, and monotone spread
//! solvers for dated swaps and coupons.
use ql_time::{Date, DayCounter};

macro_rules! impl_single_curve_helper {
    ($ty:ty, clock: $clock:ident, pillar: |$self_id:ident| $pillar:expr) => {
        impl ql_curves::SingleCurveHelper for $ty {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn pillar_time(&self, reference_date: ql_time::Date) -> f64 {
                let $self_id = self;
                self.$clock
                    .year_fraction(reference_date, $pillar, None, None)
            }
            fn quote_value(&self) -> f64 {
                self.quote
            }
            fn residual_curve(&self, curve: &ql_curves::DiscountCurve<f64>) -> f64 {
                self.residual(curve).unwrap_or(f64::NAN)
            }
            fn residual_curve_dual(
                &self,
                curve: &ql_curves::DiscountCurve<ql_ad::Dual<1>>,
            ) -> ql_ad::Dual<1> {
                self.residual(curve)
                    .unwrap_or_else(|_| ql_ad::Dual::from_value(f64::NAN))
            }
        }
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

            pub fn implied_quote<T: ql_ad::Real>(
                &self,
                trial: &impl ql_curves::YieldTermStructure<T>,
            ) -> Result<T, $err> {
                let market = crate::IndexMarket {
                    as_of: self.as_of,
                    history: &self.history,
                    policy: self.policy,
                    forward: trial,
                    curve_clock: &self.projection_clock,
                };
                let external;
                let (discount, dc): (
                    &dyn ql_curves::YieldTermStructure<T>,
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
                self.swap
                    .price(
                        &market,
                        discount,
                        dc,
                        crate::SwapValuationDates {
                            npv_date,
                            ..crate::SwapValuationDates::at(settlement)
                        },
                        T::zero(),
                        T::one(),
                        T::from_f64(self.spread),
                    )?
                    .fair_fixed_rate
                    .ok_or($err::InvalidTerms)
            }
            pub fn residual<T: ql_ad::Real>(
                &self,
                curve: &impl ql_curves::YieldTermStructure<T>,
            ) -> Result<T, $err> {
                let x = self.implied_quote(curve)? - self.quote;
                x.all_lanes_finite().then_some(x).ok_or($err::InvalidValue)
            }
        }
        crate::dated_swap_helper::impl_single_curve_helper!(
            $helper,
            clock: projection_clock,
            pillar: |s| s.latest_relevant_date()
        );
    };
}

pub(crate) use {dated_swap_rate_helper, impl_single_curve_helper};

/// Signed accrual year fraction on `date` for a dated coupon, accounting for
/// ex-coupon dates. Returns `Ok(None)` when accrued interest is identically zero,
/// `Ok(Some(fraction))` when non-zero, or `Err(())` for invalid/non-finite fractions.
pub(crate) fn ex_coupon_accrual_fraction(
    date: Date,
    start: Date,
    end: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    coupon_dc: &DayCounter,
    reference: (Date, Date),
) -> Result<Option<f64>, ()> {
    if date <= start || date > payment {
        return Ok(None);
    }
    let stop = date.min(end);
    let is_ex = ex_coupon.is_some_and(|ex| ex <= date);
    let (a, b) = if is_ex { (stop, end) } else { (start, stop) };
    if a == b {
        return Ok(None);
    }
    let raw = coupon_dc.year_fraction(a, b, Some(reference.0), Some(reference.1));
    if !raw.is_finite() || raw < 0.0 {
        return Err(());
    }
    if raw == 0.0 {
        return Ok(None);
    }
    Ok(Some(if is_ex { -raw } else { raw }))
}

pub(crate) enum MonotoneBracket {
    Exact { root: f64, lo: f64, hi: f64 },
    Bracket { lo: f64, hi: f64 },
}

impl MonotoneBracket {
    pub(crate) fn bounds(self) -> (f64, f64) {
        match self {
            Self::Exact { lo, hi, .. } | Self::Bracket { lo, hi } => (lo, hi),
        }
    }
}

/// Outward-doubling + domain-boundary bisection bracket search from `0.0` in
/// direction `dir` for a monotone residual with non-zero value `at_zero` at `0.0`.
/// `eval(trial)` returns `Ok(Some(val))` inside the domain, `Ok(None)` outside
/// the valid growth/finite domain, or `Err(e)` for fatal errors.
pub(crate) fn bracket_monotone_spread<E>(
    at_zero: f64,
    dir: f64,
    mut eval: impl FnMut(f64) -> Result<Option<f64>, E>,
) -> Result<Option<MonotoneBracket>, E> {
    let mut good = 0.0;
    let mut trial = 0.01 * dir;
    let mut bad = None;
    for _ in 0..1150 {
        if !trial.is_finite() || trial == good {
            break;
        }
        match eval(trial)? {
            Some(0.0) => {
                return Ok(Some(MonotoneBracket::Exact {
                    root: trial,
                    lo: good.min(trial),
                    hi: good.max(trial),
                }));
            }
            Some(v) if v.is_sign_positive() != at_zero.is_sign_positive() => {
                return Ok(Some(MonotoneBracket::Bracket {
                    lo: good.min(trial),
                    hi: good.max(trial),
                }));
            }
            Some(_) => good = trial,
            None => bad = Some(trial),
        }
        trial = bad.map_or(2.0 * trial, |stop| good + 0.5 * (stop - good));
    }
    Ok(None)
}

/// Bracket a monotone spread root with `bracket_monotone_spread` and refine with Brent.
pub(crate) fn solve_monotone_spread_brent<E>(
    at_zero: f64,
    dir: f64,
    max_iter: usize,
    no_root: E,
    mut eval: impl FnMut(f64) -> Result<Option<f64>, E>,
) -> Result<f64, E> {
    if at_zero == 0.0 {
        return Ok(0.0);
    }
    match bracket_monotone_spread(at_zero, dir, &mut eval)? {
        Some(MonotoneBracket::Exact { root, .. }) => Ok(root),
        Some(MonotoneBracket::Bracket { lo, hi }) => ql_math::brent_solve(
            |s| eval(s).ok().flatten().unwrap_or(f64::NAN),
            lo,
            hi,
            0.0,
            max_iter,
        )
        .map_err(|_| no_root),
        None => Err(no_root),
    }
}
