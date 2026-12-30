//! Convexity-adjusted overnight index futures rate helpers (`OvernightIndexFutureRateHelper`)
//! with analytical 1-factor Hull-White convexity adjustments and exact `Dual`/`Dual2` calibration
//! sensitivities across single-curve, spread-curve, and simultaneous multi-curve systems.

use crate::{
    DatedOvernightFuture, OvernightAveraging, OvernightCouponError, OvernightFutureError,
    OvernightMarket,
};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::{
    DiscountCurve, FixingPolicy, IndexFixings, MultiCurveHelper, MultiCurveJet2Evaluator,
    RateIndexError, SingleCurveHelper, TodayFixing, YieldTermStructure,
};
use ql_math::ou_moments::{decay_moment2, decay_ratio, integrated_decay_square};
use ql_time::{Date, DayCounter};
use std::sync::Arc;

/// Convexity adjustment specification for an overnight index future.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OvernightFutureConvexity<T: Real = f64> {
    /// Direct additive rate adjustment (`R_fut = R_fwd + c`).
    Constant(T),
    /// Exact 1-factor Hull-White analytical convexity adjustment over `[t1, t2]`
    /// for both compounded (3M IMM) and arithmetic-average (1M) overnight futures.
    HullWhite { mean_reversion: T, sigma: T },
}

impl<T: Real> Default for OvernightFutureConvexity<T> {
    fn default() -> Self {
        Self::Constant(T::zero())
    }
}

impl OvernightFutureConvexity<f64> {
    /// Lift a scalar convexity specification into any generic AD scalar `T`.
    #[inline]
    pub fn lift<T: Real>(self) -> OvernightFutureConvexity<T> {
        match self {
            Self::Constant(c) => OvernightFutureConvexity::Constant(T::from_f64(c)),
            Self::HullWhite {
                mean_reversion,
                sigma,
            } => OvernightFutureConvexity::HullWhite {
                mean_reversion: T::from_f64(mean_reversion),
                sigma: T::from_f64(sigma),
            },
        }
    }
}

impl<T: Real> OvernightFutureConvexity<T> {
    /// Validate finite lanes and non-negative Hull-White volatility `sigma >= 0`.
    pub fn validate(&self) -> Result<(), OvernightFutureError> {
        match *self {
            Self::Constant(c) => {
                if !c.all_lanes_finite() {
                    return Err(OvernightFutureError::InvalidQuote);
                }
            }
            Self::HullWhite {
                mean_reversion,
                sigma,
            } => {
                if !mean_reversion.all_lanes_finite()
                    || !sigma.all_lanes_finite()
                    || sigma.val() < 0.0
                {
                    return Err(OvernightFutureError::InvalidQuote);
                }
            }
        }
        Ok(())
    }

    /// Exact Hull-White 1F integrated log-convexity $\Gamma_{\text{comp}}(t_1, t_2)$ over
    /// $0 \le t_1 \le t_2$, decomposing into forward-start convexity on $[0, t_1]$ plus
    /// backward-looking in-arrears compounding variance on $[t_1, t_2]$.
    pub fn hull_white_compounded_log_convexity(
        mean_reversion: T,
        sigma: T,
        t1: f64,
        t2: f64,
    ) -> Result<T, OvernightFutureError> {
        TapeScope::rollback_on_err(|| {
            if !mean_reversion.all_lanes_finite()
                || !sigma.all_lanes_finite()
                || sigma.val() < 0.0
                || !t1.is_finite()
                || !t2.is_finite()
                || t1 < 0.0
                || t2 < t1
            {
                return Err(OvernightFutureError::InvalidQuote);
            }
            let delta = t2 - t1;
            if delta == 0.0 {
                return Ok(T::zero());
            }
            let gamma = ql_curves::hull_white_compounded_log_convexity_per_year(
                mean_reversion,
                sigma,
                T::from_f64(t1),
                T::from_f64(delta),
            ) * delta;
            gamma
                .all_lanes_finite()
                .then_some(gamma)
                .ok_or(OvernightFutureError::InvalidQuote)
        })
    }

    /// Exact Hull-White 1F integrated arithmetic short-rate drift excess
    /// $\int_{t_1}^{t_2} \frac{\sigma^2}{2 a^2}(1 - e^{-a s})^2\,ds$ over $0 \le t_1 \le t_2$.
    pub fn hull_white_arithmetic_integrated_convexity(
        mean_reversion: T,
        sigma: T,
        t1: f64,
        t2: f64,
    ) -> Result<T, OvernightFutureError> {
        TapeScope::rollback_on_err(|| {
            if !mean_reversion.all_lanes_finite()
                || !sigma.all_lanes_finite()
                || sigma.val() < 0.0
                || !t1.is_finite()
                || !t2.is_finite()
                || t1 < 0.0
                || t2 < t1
            {
                return Err(OvernightFutureError::InvalidQuote);
            }
            let delta = t2 - t1;
            if delta == 0.0 {
                return Ok(T::zero());
            }
            let a = mean_reversion;
            let b1 = decay_ratio(a * t1) * t1;
            let e1 = (-a * t1).exp();
            let e2 = e1 * e1;
            let term = b1 * b1 * delta
                + e1 * b1 * decay_moment2(a * delta) * (2.0 * delta * delta)
                + e2 * integrated_decay_square(a * delta) * (delta * delta * delta);
            let integral = sigma * sigma * term * 0.5;
            integral
                .all_lanes_finite()
                .then_some(integral)
                .ok_or(OvernightFutureError::InvalidQuote)
        })
    }

    /// Additive rate adjustment `R_fut - R_fwd` over `[t1, t2]` for a contract with
    /// accrual/compounding span `tau > 0` and unadjusted forward rate `forward_rate`.
    pub fn rate_adjustment(
        &self,
        t1: f64,
        t2: f64,
        tau: f64,
        forward_rate: T,
        averaging: OvernightAveraging,
    ) -> Result<T, OvernightFutureError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t1.is_finite()
                || !t2.is_finite()
                || !tau.is_finite()
                || t1 < 0.0
                || t2 < t1
                || tau <= 0.0
                || !forward_rate.all_lanes_finite()
            {
                return Err(OvernightFutureError::InvalidQuote);
            }
            let adj = match *self {
                Self::Constant(c) => c,
                Self::HullWhite {
                    mean_reversion,
                    sigma,
                } => match averaging {
                    OvernightAveraging::Compounded => {
                        let gamma = Self::hull_white_compounded_log_convexity(
                            mean_reversion,
                            sigma,
                            t1,
                            t2,
                        )?;
                        let growth = T::one() + forward_rate * tau;
                        if growth.val() <= 0.0 {
                            return Err(OvernightFutureError::InvalidQuote);
                        }
                        growth * gamma.exp_m1() / tau
                    }
                    OvernightAveraging::Arithmetic => {
                        let integral = Self::hull_white_arithmetic_integrated_convexity(
                            mean_reversion,
                            sigma,
                            t1,
                            t2,
                        )?;
                        integral / tau
                    }
                },
            };
            adj.all_lanes_finite()
                .then_some(adj)
                .ok_or(OvernightFutureError::InvalidQuote)
        })
    }
}

/// Dated overnight index future calibration helper supporting constant or analytical
/// Hull-White 1F convexity, `SingleCurveHelper` (`CalibratedCurveSystem` &
/// `CalibratedSpreadCurveSystem`), and `MultiCurveHelper` (`MultiCurveSystem`).
///
/// Market quotes are stored in standard futures price points (`100 * (1 - R_fut)`),
/// while calibration residuals are expressed in annual decimal rate units
/// (`R_fut_implied - (100 - price_quote) / 100`) so Jacobian rows share the natural
/// scale of OIS and IRS swap helpers (`dF / d(price_quote) = +0.01`).
#[derive(Clone, Debug)]
pub struct DatedOvernightFutureRateHelper {
    future: DatedOvernightFuture,
    rate_tau: f64,
    as_of: Date,
    fixings: Arc<IndexFixings>,
    fixing_policy: FixingPolicy,
    curve_dc: DayCounter,
    price_quote: f64,
    convexity: OvernightFutureConvexity<f64>,
    curve_idx: usize,
}

impl DatedOvernightFutureRateHelper {
    fn validate_quote<T: Real>(price: T) -> Result<(), OvernightFutureError> {
        if !price.all_lanes_finite() || !(0.0..200.0).contains(&price.val()) {
            return Err(OvernightFutureError::InvalidQuote);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        future: DatedOvernightFuture,
        as_of: Date,
        fixings: Arc<IndexFixings>,
        fixing_policy: FixingPolicy,
        today_fixing: TodayFixing,
        curve_dc: DayCounter,
        price_quote: f64,
        convexity: OvernightFutureConvexity<f64>,
    ) -> Result<Self, OvernightFutureError> {
        Self::validate_quote(price_quote)?;
        convexity.validate()?;
        if as_of >= future.maturity_date() {
            return Err(OvernightFutureError::Expired);
        }

        let t2 = curve_dc.year_fraction(as_of, future.maturity_date(), None, None);
        let t_pillar = curve_dc.year_fraction(as_of, future.latest_relevant_date(), None, None);
        if !t2.is_finite() || t2 <= 0.0 || !t_pillar.is_finite() || t_pillar <= 0.0 {
            return Err(OvernightFutureError::InvalidQuote);
        }

        let coupon = &future.coupon;
        if coupon.index() != fixings.index() {
            return Err(OvernightCouponError::Index(RateIndexError::WrongHistory).into());
        }
        let rate_tau = match coupon.convention().averaging {
            OvernightAveraging::Compounded => coupon.compounding_fraction()?,
            OvernightAveraging::Arithmetic => coupon.accrual_fraction(),
        };

        Ok(Self {
            future,
            rate_tau,
            as_of,
            fixings,
            fixing_policy: FixingPolicy {
                today: today_fixing,
                ..fixing_policy
            },
            curve_dc,
            price_quote,
            convexity,
            curve_idx: 0,
        })
    }

    /// Construct using `fixing_policy.today` directly as `today_fixing`.
    pub fn try_with_policy(
        future: DatedOvernightFuture,
        as_of: Date,
        fixings: Arc<IndexFixings>,
        fixing_policy: FixingPolicy,
        curve_dc: DayCounter,
        price_quote: f64,
        convexity: OvernightFutureConvexity<f64>,
    ) -> Result<Self, OvernightFutureError> {
        let today = fixing_policy.today;
        Self::try_new(
            future,
            as_of,
            fixings,
            fixing_policy,
            today,
            curve_dc,
            price_quote,
            convexity,
        )
    }

    /// Configure the target curve index in a [`ql_curves::MultiCurveSystem`] (defaults to `0`).
    pub fn with_curve_index(mut self, curve_idx: usize) -> Self {
        self.curve_idx = curve_idx;
        self
    }

    /// Return a copy with an updated futures price quote (`100 * (1 - R_fut)`).
    pub fn with_price_quote(mut self, price_quote: f64) -> Result<Self, OvernightFutureError> {
        Self::validate_quote(price_quote)?;
        self.price_quote = price_quote;
        Ok(self)
    }

    /// Return a copy with an updated convexity specification.
    pub fn with_convexity(
        mut self,
        convexity: OvernightFutureConvexity<f64>,
    ) -> Result<Self, OvernightFutureError> {
        convexity.validate()?;
        self.convexity = convexity;
        Ok(self)
    }

    pub fn future(&self) -> &DatedOvernightFuture {
        &self.future
    }

    pub fn averaging(&self) -> OvernightAveraging {
        self.future.coupon.convention().averaging
    }

    pub fn as_of(&self) -> Date {
        self.as_of
    }

    pub fn fixings(&self) -> &Arc<IndexFixings> {
        &self.fixings
    }

    pub fn fixing_policy(&self) -> FixingPolicy {
        self.fixing_policy
    }

    pub fn today_fixing(&self) -> TodayFixing {
        self.fixing_policy.today
    }

    pub fn curve_dc(&self) -> &DayCounter {
        &self.curve_dc
    }

    pub fn price_quote(&self) -> f64 {
        self.price_quote
    }

    /// Market-implied futures rate `(100 - price_quote) / 100`.
    pub fn market_futures_rate(&self) -> f64 {
        (100.0 - self.price_quote) * 0.01
    }

    pub fn convexity(&self) -> OvernightFutureConvexity<f64> {
        self.convexity
    }

    pub fn latest_relevant_date(&self) -> Date {
        self.future.latest_relevant_date()
    }

    /// Unadjusted realized/projected overnight rate on `curve`.
    pub fn forward_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
    ) -> Result<T, OvernightFutureError> {
        TapeScope::rollback_on_err(|| {
            let market = OvernightMarket {
                as_of: self.as_of,
                history: &self.fixings,
                policy: self.fixing_policy(),
                forward: curve,
                curve_clock: &self.curve_dc,
            };
            self.future.rate(&market)
        })
    }

    // A known Friday fixing can cover the whole weekend. Earlier observations
    // end by as_of, and later fixing dates cannot yet be known.
    fn model_start(&self) -> Result<Date, OvernightFutureError> {
        let coupon = &self.future.coupon;
        let resets = coupon.resets();
        let cut = resets.partition_point(|r| r.observation.fixing_date <= self.as_of);
        if let Some(r) = resets[..cut].last()
            && r.interest_end > self.as_of
            && coupon
                .index()
                .historical_fixing(
                    r.observation.fixing_date,
                    self.as_of,
                    self.fixing_policy,
                    &self.fixings,
                )
                .map_err(OvernightCouponError::from)?
                .is_some()
        {
            return Ok(r.interest_end);
        }
        Ok(self.future.start_date().max(self.as_of))
    }

    /// Convexity-adjusted futures rate `R_fut = R_fwd + convexity_adjustment` on `curve`.
    /// Hull-White covers only the unfixed interval, using the full contract's
    /// annualization. An explicit constant adjustment is applied as supplied.
    pub fn implied_futures_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        convexity: OvernightFutureConvexity<T>,
    ) -> Result<T, OvernightFutureError> {
        TapeScope::rollback_on_err(|| {
            convexity.validate()?;
            let fwd_rate = self.forward_rate(curve)?;
            let adj = match convexity {
                OvernightFutureConvexity::Constant(c) => c,
                OvernightFutureConvexity::HullWhite { .. } => {
                    let time = |d| ql_curves::curve_time(&self.curve_dc, self.as_of, d);
                    convexity.rate_adjustment(
                        time(self.model_start()?),
                        time(self.future.maturity_date()),
                        self.rate_tau,
                        fwd_rate,
                        self.averaging(),
                    )?
                }
            };
            let r_fut = fwd_rate + adj;
            r_fut
                .all_lanes_finite()
                .then_some(r_fut)
                .ok_or(OvernightFutureError::InvalidQuote)
        })
    }

    /// Implied futures price `100 * (1 - R_fut)` on `curve` under `convexity`.
    pub fn implied_price<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        convexity: OvernightFutureConvexity<T>,
    ) -> Result<T, OvernightFutureError> {
        TapeScope::rollback_on_err(|| {
            let r_fut = self.implied_futures_rate(curve, convexity)?;
            let price = (T::one() - r_fut) * 100.0;
            price
                .all_lanes_finite()
                .then_some(price)
                .ok_or(OvernightFutureError::InvalidQuote)
        })
    }

    /// Calibration residual in decimal rate units:
    /// `implied_futures_rate(curve) - (100 - quote) / 100`, where `quote` is in price points.
    pub fn residual_generic<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        quote: T,
    ) -> Result<T, OvernightFutureError> {
        TapeScope::rollback_on_err(|| {
            Self::validate_quote(quote)?;
            let r_fut = self.implied_futures_rate(curve, self.convexity.lift::<T>())?;
            let target_rate = (T::from_f64(100.0) - quote) * 0.01;
            let res = r_fut - target_rate;
            res.all_lanes_finite()
                .then_some(res)
                .ok_or(OvernightFutureError::InvalidQuote)
        })
    }

    /// Calibration residual against `self.price_quote` in decimal rate units.
    pub fn residual<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
    ) -> Result<T, OvernightFutureError> {
        self.residual_generic(curve, T::from_f64(self.price_quote))
    }
}

ql_curves::impl_single_curve_helper!(
    DatedOvernightFutureRateHelper,
    |h| (&h.curve_dc, h.latest_relevant_date(), h.price_quote),
    |h, c, q| h
        .residual_generic(c, q)
        .unwrap_or_else(|_| ql_ad::Real::from_f64(f64::NAN))
);

impl MultiCurveHelper for DatedOvernightFutureRateHelper {
    fn curve_index(&self) -> usize {
        self.curve_idx
    }

    fn pillar_time(&self, reference_date: Date) -> f64 {
        <Self as SingleCurveHelper>::pillar_time(self, reference_date)
    }

    fn quote_value(&self) -> f64 {
        self.price_quote
    }

    fn residual_curves(&self, curves: &[DiscountCurve<f64>]) -> f64 {
        let Some(c) = curves.get(self.curve_idx) else {
            return f64::NAN;
        };
        self.residual(c).unwrap_or(f64::NAN)
    }

    fn residual_curves_dual(&self, curves: &[DiscountCurve<Dual<1>>]) -> Dual<1> {
        let Some(c) = curves.get(self.curve_idx) else {
            return Dual::from_value(f64::NAN);
        };
        self.residual(c)
            .unwrap_or_else(|_| Dual::from_value(f64::NAN))
    }

    fn quote_derivative(&self, _curves: &[DiscountCurve<f64>]) -> f64 {
        0.01
    }

    fn residual_curves_jet2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        let c = curves.get(self.curve_idx)?;
        Some(
            self.residual_generic(c, quote)
                .unwrap_or_else(|_| Dual2::from_value(f64::NAN)),
        )
    }

    fn boxed_multicurve_jet2(&self) -> Option<MultiCurveJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curves, quote| {
            let Some(c) = curves.get(this.curve_idx) else {
                return Dual2::from_value(f64::NAN);
            };
            this.residual_generic(c, quote)
                .unwrap_or_else(|_| Dual2::from_value(f64::NAN))
        }))
    }
}
