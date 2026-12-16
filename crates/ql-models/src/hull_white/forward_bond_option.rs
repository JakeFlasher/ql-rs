//! Single-crossing coupon-bond options with delivery on or after option expiry.
use super::HullWhite1F;
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_math::brent_solve;
use thiserror::Error;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwBondCashflow<T: Real = f64> {
    /// Time from valuation on the model clock.
    pub payment_time: f64,
    /// Discount factor to payment (normalized to valuation).
    pub discount: T,
    pub amount: T,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum HwBondOptionError {
    #[error(
        "invalid option/settlement dates, cashflows, Hull-White parameters, or discount factors"
    )]
    InvalidTerms,
    #[error("moving moneyness at a deterministic payoff kink")]
    UndefinedRisk,
    #[error("unrepresentable price or exercise boundary")]
    Numerical,
}
#[derive(Clone, Copy)]
struct Term<T: Real> {
    pv: T,
    vol: T,
}

// Include the strike in compensated accumulation: rounding a coupon sum
// first can spuriously move a deterministic or tiny-volatility ATM kink.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct CashSum<T: Real> {
    sum: T,
    err: T,
}
impl<T: Real> CashSum<T> {
    pub fn new(s: T) -> Self {
        Self {
            sum: s,
            err: T::zero(),
        }
    }
    pub fn add(&mut self, x: T) {
        let t = self.sum + x;
        self.err += if self.sum.val().abs() >= x.val().abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }
    pub fn value(self) -> T {
        self.sum + self.err
    }
}
fn gaussian_interval<T: Real>(z: T, v: T) -> T {
    let mid = z + v * 0.5;
    if mid.val().abs() < 37. && v.val().abs() * (1. + mid.val().abs()) < 0.01 {
        let h = v * v;
        let x = mid * mid;
        mid.norm_pdf() * v * (T::one() + h * ((x - 1.) / 24. + h * (x * x - x * 6. + 3.) / 1920.))
    } else if z.val() > 0. {
        (-z).norm_cdf() - (-(z + v)).norm_cdf()
    } else {
        (z + v).norm_cdf() - z.norm_cdf()
    }
}

/// Shared single-crossing critical-state solver for 1-factor Gaussian coupon-bond options
/// (used by both [`HullWhite1F`] and `DatedGsrModel`).
#[doc(hidden)]
pub fn price_gaussian_coupon_bond_option_core<T: Real>(
    start: f64,
    start_discount: T,
    cashflows: &[HwBondCashflow<T>],
    strike: T,
    is_call: bool,
    mut bond_vol: impl FnMut(f64) -> T,
) -> Result<T, HwBondOptionError> {
    TapeScope::rollback_on_err(|| {
        use HwBondOptionError::*;
        let mut strike_pv = CashSum::new(strike * start_discount);
        let mut net = CashSum::new(-strike_pv.sum);
        let mut terms = Vec::with_capacity(cashflows.len());
        for p in cashflows {
            if !p.payment_time.is_finite()
                || p.payment_time < start
                || !p.amount.all_lanes_finite()
                || p.amount.val() < 0.
                || !p.discount.all_lanes_finite()
                || p.discount.val() <= 0.
            {
                return Err(InvalidTerms);
            }
            if p.payment_time == start {
                if p.discount != start_discount {
                    return Err(InvalidTerms);
                }
                let pv = p.amount * p.discount;
                net.add(pv);
                strike_pv.add(-pv);
            } else if p.amount.val() != 0. || p.amount.has_nonzero_derivative_lanes() {
                let pv = p.amount * p.discount;
                let vol = bond_vol(p.payment_time);
                if !pv.all_lanes_finite() || !vol.all_lanes_finite() {
                    return Err(Numerical);
                }
                net.add(pv);
                terms.push(Term { pv, vol });
            }
        }
        let k = strike_pv.value();
        let diff = net.value();
        if !diff.all_lanes_finite() {
            return Err(Numerical);
        }
        let intrinsic = || {
            if is_call {
                diff.max_val(T::zero())
            } else {
                (-diff).max_val(T::zero())
            }
        };
        if k.val() <= 0.
            || terms.is_empty()
            || terms.iter().all(|t| t.vol.val() == 0. || t.pv.val() == 0.)
        {
            if diff.val() != 0. {
                return Ok(intrinsic());
            }
            if diff.has_nonzero_derivative_lanes()
                || terms.iter().any(|p| {
                    p.pv.val() == 0. && p.pv.has_nonzero_derivative_lanes() && p.vol.val() > 0.
                })
            {
                return Err(UndefinedRisk);
            }
            return Ok(terms.iter().fold(T::zero(), |p, t| t.pv.mul_add(t.vol, p))
                / std::f64::consts::TAU.sqrt());
        }
        // Monotone critical-state equation. Removing the largest exponent
        // keeps the scalar bracket finite. Around ATM preserve small changes
        // using expm1 instead of subtracting nearly equal bond values.
        let scale = |z: f64| {
            terms
                .iter()
                .filter(|p| p.pv.val() != 0.)
                .map(|p| -p.vol.val() * (z + 0.5 * p.vol.val()))
                .fold(0., f64::max)
        };
        let f = |z: f64| {
            let sc = scale(z);
            if sc < 0.25 {
                terms.iter().fold(diff.val(), |a, p| {
                    p.pv.val()
                        .mul_add((-p.vol.val() * (z + 0.5 * p.vol.val())).exp_m1(), a)
                }) * (-sc).exp()
            } else {
                terms
                    .iter()
                    .filter(|p| p.pv.val() != 0.)
                    .fold(-k.val() * (-sc).exp(), |a, p| {
                        p.pv.val()
                            .mul_add((-p.vol.val() * (z + 0.5 * p.vol.val()) - sc).exp(), a)
                    })
            }
        };
        let vmax = terms.iter().map(|p| p.vol.val().abs()).fold(0., f64::max);
        // Beyond these endpoints every discarded (tilted or untilted) Gaussian
        // probability is below even the ratio of a subnormal PV to f64::MAX.
        let bound = 56. + vmax;
        let f0 = f(0.);
        let root = if f0 == 0. {
            0.
        } else {
            let sign = f0.signum();
            let mut edge = 1_f64.min(bound);
            while f(edge * sign) * sign > 0. && edge < bound {
                edge = (edge * 2.).min(bound);
            }
            if f(edge * sign) * sign > 0. {
                return Ok(intrinsic());
            }
            let end = edge * sign;
            brent_solve(f, end.min(0.), end.max(0.), 1e-14, 200).map_err(|_| Numerical)?
        };
        let sc = scale(root);
        let w = |p: &Term<T>, z: T| p.pv * (-p.vol * (z + p.vol * 0.5) - sc).exp();
        let slope = terms
            .iter()
            .fold(T::zero(), |a, p| a - w(p, T::from_f64(root)) * p.vol);
        let curvature = terms
            .iter()
            .map(|p| w(p, T::from_f64(root)).val() * p.vol.val().powi(2))
            .sum();
        let residual = |z: T| {
            if sc < 0.25 {
                terms.iter().fold(diff, |a, p| {
                    p.pv.mul_add((-p.vol * (z + p.vol * 0.5)).exp_m1(), a)
                }) * (-sc).exp()
            } else {
                terms.iter().fold(-k * (-sc).exp(), |a, p| a + w(p, z))
            }
        };
        let z = try_ift_lift_1d(root, residual, slope, curvature).map_err(|_| Numerical)?;
        let time_value = terms.iter().fold(T::zero(), |a, p| {
            p.pv.mul_add(gaussian_interval(z, p.vol), a)
        });
        let value = if is_call {
            diff.mul_add(z.norm_cdf(), time_value)
        } else {
            (-diff).mul_add((-z).norm_cdf(), time_value)
        };
        if !value.all_lanes_finite() || value.val() < 0. {
            return Err(Numerical);
        }
        Ok(value)
    })
}

impl<T: Real> HullWhite1F<T> {
    /// PV of a call/put to exchange a coupon bond for `strike` units of
    /// the start-date discount bond. Nonnegative coupon amounts make the
    /// exercise boundary unique. Cashflows (including any final principal)
    /// and both kinds of discount factors are supplied explicitly.
    pub fn forward_coupon_bond_option(
        &self,
        expiry: f64,
        start: f64,
        start_discount: T,
        cashflows: &[HwBondCashflow<T>],
        strike: T,
        is_call: bool,
    ) -> Result<T, HwBondOptionError> {
        TapeScope::rollback_on_err(|| {
            use HwBondOptionError::*;
            if !self.a.all_lanes_finite()
                || self.a.val() < 0.
                || !self.sigma.all_lanes_finite()
                || self.sigma.val() < 0.
                || !expiry.is_finite()
                || expiry < 0.
                || !start.is_finite()
                || start < expiry
                || cashflows.is_empty()
                || !strike.all_lanes_finite()
                || !start_discount.all_lanes_finite()
                || start_discount.val() <= 0.
            {
                return Err(InvalidTerms);
            }
            let sd = if expiry == 0. {
                T::zero()
            } else {
                self.sigma * self.short_rate_variance(expiry).sqrt()
            };
            let delay = (-self.a * (start - expiry)).exp();
            price_gaussian_coupon_bond_option_core(
                start,
                start_discount,
                cashflows,
                strike,
                is_call,
                |payment_time| sd * delay * self.b_factor(start, payment_time),
            )
        })
    }
}
