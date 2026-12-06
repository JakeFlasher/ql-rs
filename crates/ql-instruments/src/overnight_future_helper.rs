//! Convexity-adjusted overnight index futures rate helpers (`OvernightIndexFutureRateHelper`)
//! with analytical 1-factor Hull-White convexity adjustments and exact `Dual`/`Dual2` calibration
//! sensitivities across single-curve, spread-curve, and simultaneous multi-curve systems.

use crate::{
    DatedOvernightFuture, OvernightAveraging, OvernightConvention, OvernightCoupon,
    OvernightCouponError, OvernightFutureError, OvernightMarket,
};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::{
    DiscountCurve, FixingPolicy, IndexFixings, MultiCurveHelper, MultiCurveJet2Evaluator,
    RateIndexError, SingleCurveHelper, SingleCurveJet2Evaluator, SingleCurveYtsJet2Evaluator,
    TodayFixing, YieldTermStructure,
};
use ql_time::{Date, DayCounter};
use std::any::Any;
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

/// Evaluates $\varphi_1(x) = \frac{1 - e^{-x}}{x} = \sum_{n=0}^{\infty} \frac{(-x)^n}{(n+1)!}$
/// smoothly across $x = 0$ while preserving `Dual`/`Dual2`/`TapeVar` derivative lanes.
#[inline]
fn phi1<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.25 {
        // 16-term Horner series; truncation error at |x| = 0.25 is < 4e-26 (and < 2e-22 in d2).
        const C: [f64; 17] = [
            1.0,
            -1.0 / 2.0,
            1.0 / 6.0,
            -1.0 / 24.0,
            1.0 / 120.0,
            -1.0 / 720.0,
            1.0 / 5_040.0,
            -1.0 / 40_320.0,
            1.0 / 362_880.0,
            -1.0 / 3_628_800.0,
            1.0 / 39_916_800.0,
            -1.0 / 479_001_600.0,
            1.0 / 6_227_020_800.0,
            -1.0 / 87_178_291_200.0,
            1.0 / 1_307_674_368_000.0,
            -1.0 / 20_922_789_888_000.0,
            1.0 / 355_687_428_096_000.0,
        ];
        let mut acc = T::from_f64(C[16]);
        for &c in C[..16].iter().rev() {
            acc = acc * x + c;
        }
        acc
    } else {
        -(-x).exp_m1() / x
    }
}

/// Evaluates $\varphi_2(x) = \frac{x - (1 - e^{-x})}{x^2} = \sum_{n=0}^{\infty} \frac{(-x)^n}{(n+2)!}$
/// smoothly across $x = 0$ while preserving `Dual`/`Dual2`/`TapeVar` derivative lanes.
#[inline]
fn phi2<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.25 {
        const C: [f64; 17] = [
            1.0 / 2.0,
            -1.0 / 6.0,
            1.0 / 24.0,
            -1.0 / 120.0,
            1.0 / 720.0,
            -1.0 / 5_040.0,
            1.0 / 40_320.0,
            -1.0 / 362_880.0,
            1.0 / 3_628_800.0,
            -1.0 / 39_916_800.0,
            1.0 / 479_001_600.0,
            -1.0 / 6_227_020_800.0,
            1.0 / 87_178_291_200.0,
            -1.0 / 1_307_674_368_000.0,
            1.0 / 20_922_789_888_000.0,
            -1.0 / 355_687_428_096_000.0,
            1.0 / 6_402_373_705_728_000.0,
        ];
        let mut acc = T::from_f64(C[16]);
        for &c in C[..16].iter().rev() {
            acc = acc * x + c;
        }
        acc
    } else {
        (x + (-x).exp_m1()) / (x * x)
    }
}

/// Evaluates $\psi_3(x) = \int_0^1 v^2 \varphi_1(x v)^2\,dv = \frac{2x + 4(e^{-x}-1) - (e^{-2x}-1)}{2x^3}$
/// smoothly across $x = 0$ via $\sum_{n=0}^{\infty} \frac{(-1)^n (2^{n+2} - 2)}{(n+3)!} x^n$.
#[inline]
fn psi3<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.25 {
        const C: [f64; 17] = [
            2.0 / 6.0,
            -6.0 / 24.0,
            14.0 / 120.0,
            -30.0 / 720.0,
            62.0 / 5_040.0,
            -126.0 / 40_320.0,
            254.0 / 362_880.0,
            -510.0 / 3_628_800.0,
            1_022.0 / 39_916_800.0,
            -2_046.0 / 479_001_600.0,
            4_094.0 / 6_227_020_800.0,
            -8_190.0 / 87_178_291_200.0,
            16_382.0 / 1_307_674_368_000.0,
            -32_766.0 / 20_922_789_888_000.0,
            65_534.0 / 355_687_428_096_000.0,
            -131_070.0 / 6_402_373_705_728_000.0,
            262_142.0 / 121_645_100_408_832_000.0,
        ];
        let mut acc = T::from_f64(C[16]);
        for &c in C[..16].iter().rev() {
            acc = acc * x + c;
        }
        acc
    } else {
        let two_x = x * 2.0;
        (two_x + (-x).exp_m1() * 4.0 - (-two_x).exp_m1()) / (two_x * x * x)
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
            let a = mean_reversion;
            let b1 = phi1(a * t1) * t1;
            let b_delta = phi1(a * delta) * delta;
            let two_t1_phi = phi1(a * (2.0 * t1)) * t1;
            let gamma_fwd = b_delta * (b1 * b1 * 0.5 + b_delta * two_t1_phi);
            let gamma_arrears = psi3(a * delta) * (delta * delta * delta);
            let gamma = sigma * sigma * (gamma_fwd + gamma_arrears);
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
            let b1 = phi1(a * t1) * t1;
            let e1 = (-a * t1).exp();
            let e2 = e1 * e1;
            let term = b1 * b1 * delta
                + e1 * b1 * phi2(a * delta) * (2.0 * delta * delta)
                + e2 * psi3(a * delta) * (delta * delta * delta);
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
    averaging: OvernightAveraging,
    rate_tau: f64,
    as_of: Date,
    fixings: Arc<IndexFixings>,
    fixing_policy: FixingPolicy,
    today_fixing: TodayFixing,
    curve_dc: DayCounter,
    price_quote: f64,
    convexity: OvernightFutureConvexity<f64>,
    curve_idx: usize,
}

impl DatedOvernightFutureRateHelper {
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
        if !price_quote.is_finite() || !(0.0..200.0).contains(&price_quote) {
            return Err(OvernightFutureError::InvalidQuote);
        }
        convexity.validate()?;
        if as_of >= future.maturity_date() {
            return Err(OvernightFutureError::Expired);
        }

        let t2 = curve_dc.year_fraction(as_of, future.maturity_date(), None, None);
        let t_pillar = curve_dc.year_fraction(as_of, future.latest_relevant_date(), None, None);
        if !t2.is_finite() || t2 <= 0.0 || !t_pillar.is_finite() || t_pillar <= 0.0 {
            return Err(OvernightFutureError::InvalidQuote);
        }

        let index = Arc::new(fixings.index().clone());
        let start = future.start_date();
        let end = future.maturity_date();
        let comp_candidate = DatedOvernightFuture::try_new(
            index.clone(),
            start,
            end,
            OvernightAveraging::Compounded,
        )?;
        let averaging = if future == comp_candidate {
            OvernightAveraging::Compounded
        } else {
            let arith_candidate = DatedOvernightFuture::try_new(
                index.clone(),
                start,
                end,
                OvernightAveraging::Arithmetic,
            )?;
            if future == arith_candidate {
                OvernightAveraging::Arithmetic
            } else {
                return Err(OvernightCouponError::Index(RateIndexError::WrongHistory).into());
            }
        };

        let coupon = OvernightCoupon::resolve(
            index.clone(),
            start,
            end,
            end,
            index.day_counter().clone(),
            OvernightConvention {
                averaging,
                ..Default::default()
            },
        )?;
        let rate_tau = match averaging {
            OvernightAveraging::Compounded => coupon.compounding_fraction()?,
            OvernightAveraging::Arithmetic => coupon.accrual_fraction(),
        };

        Ok(Self {
            future,
            averaging,
            rate_tau,
            as_of,
            fixings,
            fixing_policy,
            today_fixing,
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
        if !price_quote.is_finite() || !(0.0..200.0).contains(&price_quote) {
            return Err(OvernightFutureError::InvalidQuote);
        }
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
        self.averaging
    }

    pub fn as_of(&self) -> Date {
        self.as_of
    }

    pub fn fixings(&self) -> &Arc<IndexFixings> {
        &self.fixings
    }

    pub fn fixing_policy(&self) -> FixingPolicy {
        FixingPolicy {
            today: self.today_fixing,
            ..self.fixing_policy
        }
    }

    pub fn today_fixing(&self) -> TodayFixing {
        self.today_fixing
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

    /// Convexity-adjusted futures rate `R_fut = R_fwd + convexity_adjustment` on `curve`.
    pub fn implied_futures_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        convexity: OvernightFutureConvexity<T>,
    ) -> Result<T, OvernightFutureError> {
        TapeScope::rollback_on_err(|| {
            convexity.validate()?;
            let fwd_rate = self.forward_rate(curve)?;
            let t1 = self
                .curve_dc
                .year_fraction(self.as_of, self.future.start_date(), None, None)
                .max(0.0);
            let t2 =
                self.curve_dc
                    .year_fraction(self.as_of, self.future.maturity_date(), None, None);
            let adj = convexity.rate_adjustment(t1, t2, self.rate_tau, fwd_rate, self.averaging)?;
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
            if !quote.all_lanes_finite() {
                return Err(OvernightFutureError::InvalidQuote);
            }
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

impl SingleCurveHelper for DatedOvernightFutureRateHelper {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.curve_dc
            .year_fraction(reference_date, self.latest_relevant_date(), None, None)
    }

    fn quote_value(&self) -> f64 {
        self.price_quote
    }

    fn residual_curve(&self, curve: &DiscountCurve<f64>) -> f64 {
        self.residual(curve).unwrap_or(f64::NAN)
    }

    fn residual_curve_dual(&self, curve: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(curve)
            .unwrap_or_else(|_| Dual::from_value(f64::NAN))
    }

    fn residual_curve_jet2(
        &self,
        curve: &DiscountCurve<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        Some(
            self.residual_generic(curve, quote)
                .unwrap_or_else(|_| Dual2::from_value(f64::NAN)),
        )
    }

    fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curve, quote| {
            this.residual_generic(curve, quote)
                .unwrap_or_else(|_| Dual2::from_value(f64::NAN))
        }))
    }

    fn residual_yts(&self, curve: &dyn YieldTermStructure<f64>) -> Option<f64> {
        Some(self.residual(curve).unwrap_or(f64::NAN))
    }

    fn residual_yts_dual(&self, curve: &dyn YieldTermStructure<Dual<1>>) -> Option<Dual<1>> {
        Some(
            self.residual(curve)
                .unwrap_or_else(|_| Dual::from_value(f64::NAN)),
        )
    }

    fn residual_yts_jet2(
        &self,
        curve: &dyn YieldTermStructure<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        Some(
            self.residual_generic(curve, quote)
                .unwrap_or_else(|_| Dual2::from_value(f64::NAN)),
        )
    }

    fn boxed_yts_jet2_evaluator(&self) -> Option<SingleCurveYtsJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curve, quote| {
            this.residual_generic(curve, quote)
                .unwrap_or_else(|_| Dual2::from_value(f64::NAN))
        }))
    }
}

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
