//! Native coupon dispatch and genuine daily-compounded spread inversion.
use super::{DatedXccyError, XccyCouponConvention};
use ql_ad::{Dual, Real};
use ql_curves::{RateIndex, YieldTermStructure};
use ql_instruments::{IborCoupon, IndexMarket, OvernightCoupon, OvernightCouponError};
use ql_time::{Date, DayCounter};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Coupon {
    Ibor(IborCoupon),
    Overnight(OvernightCoupon),
}
impl Coupon {
    pub(crate) fn resolve(
        index: Arc<RateIndex>,
        w: &[Date],
        payment: Date,
        dc: DayCounter,
        convention: XccyCouponConvention,
        reference: (Date, Date),
    ) -> Result<Self, DatedXccyError> {
        Ok(match convention {
            XccyCouponConvention::Ibor(c) => Self::Ibor(IborCoupon::resolve(
                index,
                w[0],
                w[1],
                payment,
                dc,
                Some(reference),
                c,
            )?),
            XccyCouponConvention::Overnight(c) => {
                Self::Overnight(OvernightCoupon::resolve_with_periods(
                    index,
                    w[0],
                    w[1],
                    payment,
                    dc,
                    c,
                    Some(reference),
                    None,
                )?)
            }
        })
    }
    pub(crate) fn index(&self) -> &RateIndex {
        match self {
            Self::Ibor(c) => c.index(),
            Self::Overnight(c) => c.index(),
        }
    }
    pub(crate) fn accrual_start(&self) -> Date {
        match self {
            Self::Ibor(c) => c.accrual_start(),
            Self::Overnight(c) => c.accrual_start(),
        }
    }
    pub(crate) fn accrual_end(&self) -> Date {
        match self {
            Self::Ibor(c) => c.accrual_end(),
            Self::Overnight(c) => c.accrual_end(),
        }
    }
    pub(crate) fn end_projection(&self) -> Date {
        match self {
            Self::Ibor(c) => c.fixing_end_date(),
            Self::Overnight(c) => c.latest_observation_maturity(),
        }
    }
    pub(crate) fn payment_date(&self) -> Date {
        match self {
            Self::Ibor(c) => c.payment_date(),
            Self::Overnight(c) => c.payment_date(),
        }
    }
    pub(crate) fn ex_coupon_date(&self) -> Option<Date> {
        match self {
            Self::Ibor(c) => c.ex_coupon_date(),
            Self::Overnight(c) => c.ex_coupon_date(),
        }
    }
    pub(crate) fn accrual_fraction(&self) -> f64 {
        match self {
            Self::Ibor(c) => c.accrual_fraction(),
            Self::Overnight(c) => c.accrual_fraction(),
        }
    }
    pub(crate) fn zero_spread<T: Real>(
        &self,
        m: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
        g: f64,
    ) -> Result<T, DatedXccyError> {
        if g == 0. {
            return Ok(T::zero());
        }
        Ok(match self {
            Self::Ibor(c) => c.value(m, 1., T::from_f64(g), T::zero())?.amount,
            Self::Overnight(c) => c.value(m, 1., T::from_f64(g), T::zero())?.amount,
        })
    }
    pub(crate) fn unit_amount<T: Real>(
        &self,
        m: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
        gearing: T,
        spread: T,
    ) -> Result<T, DatedXccyError> {
        if gearing.val() == 0.0 && !gearing.has_nonzero_derivative_lanes() {
            let daily = matches!(self, Self::Overnight(on) if on.convention().daily_spread);
            let amt = if daily {
                T::zero()
            } else {
                spread * self.accrual_fraction()
            };
            return amt
                .all_lanes_finite()
                .then_some(amt)
                .ok_or(DatedXccyError::InvalidValue);
        }
        Ok(match self {
            Self::Ibor(c) => {
                if gearing.val() == 0.0 {
                    let adj = c.value(m, 1.0, T::one(), T::zero())?.adjusted_fixing;
                    let out = gearing.mul_add(adj, spread) * c.accrual_fraction();
                    if !out.all_lanes_finite() {
                        return Err(DatedXccyError::InvalidValue);
                    }
                    out
                } else {
                    c.value(m, 1.0, gearing, spread)?.amount
                }
            }
            Self::Overnight(c) => c.value(m, 1.0, gearing, spread)?.amount,
        })
    }
    pub(crate) fn unit_accrued_amount<T: Real>(
        &self,
        date: Date,
        m: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
        gearing: f64,
        spread: T,
    ) -> Result<T, DatedXccyError> {
        Ok(match self {
            Self::Ibor(c) if gearing == 0.0 => {
                if c.index() != m.history.index() {
                    return Err(ql_instruments::IborCouponError::Index(
                        ql_curves::RateIndexError::WrongHistory,
                    )
                    .into());
                }
                c.signed_accrual_fraction(date)?
                    .map_or_else(T::zero, |fraction| spread * fraction)
            }
            Self::Ibor(c) => c.accrued_amount(date, m, 1.0, T::from_f64(gearing), spread)?,
            Self::Overnight(c) => c.accrued_amount(date, m, 1.0, T::from_f64(gearing), spread)?,
        })
    }
}

pub(crate) struct LegValue<'a, T: Real> {
    pub base: T,
    pub annuity: T,
    pub inner: Vec<(&'a OvernightCoupon, T)>,
    pub gearing: f64,
    pub has_cash: bool,
}
impl<T: Real> LegValue<'_, T> {
    fn inner_value<U: Real>(
        &self,
        market: &IndexMarket<'_, dyn YieldTermStructure<U> + '_>,
        spread: U,
        weight: impl Fn(T) -> U,
    ) -> Result<U, DatedXccyError> {
        let mut v = U::zero();
        for &(c, n) in &self.inner {
            v += weight(n)
                * c.value(market, 1., U::from_f64(self.gearing), spread)?
                    .amount;
        }
        Ok(v)
    }
    pub(crate) fn pv(
        &self,
        m: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
        spread: T,
    ) -> Result<T, DatedXccyError> {
        let affine = self.annuity.mul_add(spread, self.base);
        if self.inner.is_empty() {
            Ok(affine)
        } else {
            Ok(affine + self.inner_value(m, spread, |x| x)?)
        }
    }
    pub(crate) fn fair(
        &self,
        m: &IndexMarket<'_, dyn YieldTermStructure<T> + '_>,
        spread: T,
        other: T,
        fx: T,
    ) -> Result<Option<T>, DatedXccyError> {
        if self.inner.is_empty() {
            return Ok((self.annuity.val() != 0.).then(|| {
                // Invert in native units if conversion loses the spread or annuity.
                let base = self.base.val() * fx.val();
                if (!(self.annuity.val() * fx.val()).is_normal()
                    || (self.base.val() != 0. && !base.is_normal()))
                    && (other.val() / fx.val()).is_finite()
                {
                    let native = ql_math::scaled_math::mul_ratio(other, T::one(), fx);
                    -(self.base + native) / self.annuity
                } else {
                    -(self.base * fx + other) / (self.annuity * fx)
                }
            }));
        }
        let offset = self.base + other / fx;
        // Every daily gross product is positive: a leg cannot compensate an
        // opposite PV beyond even the all-zero-product limit.
        let mut limit = offset.val();
        for &(c, w) in &self.inner {
            limit -= w.val() * self.gearing * c.accrual_fraction() / c.compounding_fraction()?;
        }
        let Some((_, nonzero)) = self.inner.iter().find(|(_, w)| w.val() != 0.) else {
            return Ok(None);
        };
        let increasing = (nonzero.val() > 0.) == (self.gearing > 0.);
        if limit.is_finite() && (if increasing { limit >= 0. } else { limit <= 0. }) {
            return Ok(None);
        }
        // The signed coefficient and gearing are common in sign across the leg.
        // Solve the actual coupon product, retaining the raw FX notionals/DFs.
        let projection = SpreadProjection(m.forward);
        let market = IndexMarket {
            as_of: m.as_of,
            forward: &projection as &dyn YieldTermStructure<Dual<1>>,
            curve_clock: m.curve_clock,
            history: m.history,
            policy: m.policy,
        };
        let residual = |x: f64| -> Result<Dual<1>, DatedXccyError> {
            Ok(self.inner_value(&market, Dual { val: x, d: [1.] }, |w| {
                Dual::from_value(w.val())
            })? + offset.val())
        };
        let mut x = spread.val();
        let mut r = residual(x)?;
        for _ in 0..64 {
            let slope = r.d[0];
            if !r.all_lanes_finite() || slope == 0. {
                return Err(DatedXccyError::FairSpread);
            }
            let step = r.val / slope;
            if step.abs() <= 8. * f64::EPSILON * (1. + x.abs()) {
                return ql_ad::try_ift_lift_1d_fallible(
                    x,
                    slope,
                    |s| Ok(self.inner_value(m, s, |w| w)? + offset),
                    |_| DatedXccyError::FairSpread,
                )
                .map(Some);
            }
            let mut next = None;
            let mut delta = step;
            for _ in 0..48 {
                let candidate = x - delta;
                if candidate == x {
                    break;
                }
                if candidate.is_finite() {
                    match residual(candidate) {
                        Ok(z) if z.all_lanes_finite() && z.val.abs() < r.val.abs() => {
                            next = Some((candidate, z));
                            break;
                        }
                        Ok(_)
                        | Err(DatedXccyError::Overnight(
                            OvernightCouponError::InvalidGrowth
                            | OvernightCouponError::InvalidValue,
                        )) => {}
                        Err(e) => return Err(e),
                    }
                }
                delta *= 0.5;
            }
            let Some((v, new_r)) = next else {
                return Err(DatedXccyError::FairSpread);
            };
            x = v;
            r = new_r;
        }
        Err(DatedXccyError::FairSpread)
    }
}
/// A trial spread carries its own unit seed; all observed market inputs stay fixed in this scan.
struct SpreadProjection<'a, T: Real>(&'a dyn YieldTermStructure<T>);
impl<T: Real> YieldTermStructure<Dual<1>> for SpreadProjection<'_, T> {
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> Dual<1> {
        Dual::from_value(self.0.discount_factor(t).val())
    }
    fn zero_rate(&self, t: f64) -> Dual<1> {
        Dual::from_value(self.0.zero_rate(t).val())
    }
    fn instantaneous_forward(&self, t: f64) -> Dual<1> {
        Dual::from_value(self.0.instantaneous_forward(t).val())
    }
    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
    }
}
