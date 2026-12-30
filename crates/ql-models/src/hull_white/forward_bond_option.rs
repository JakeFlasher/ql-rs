//! Gaussian cashflow options, exercise regions and coupon-bond exchanges.
use super::HullWhite1F;
use ql_ad::{Real, TapeScope};

use ql_vol::gaussian_exposure::positive_basket_option;
pub(crate) use ql_vol::gaussian_exposure::single_boundary;
pub use ql_vol::gaussian_exposure::{
    CashSum, GaussianExposureError as HwBondOptionError, GaussianTerm, gaussian_exposure_pair,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwBondCashflow<T: Real = f64> {
    /// Time from valuation on the model clock.
    pub payment_time: f64,
    /// Discount factor to payment (normalized to valuation).
    pub discount: T,
    pub amount: T,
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
        if !start.is_finite()
            || start < 0.
            || !start_discount.all_lanes_finite()
            || start_discount.val() <= 0.
            || cashflows.is_empty()
            || !strike.all_lanes_finite()
        {
            return Err(InvalidTerms);
        }
        let mut strike_pv = CashSum::new(strike * start_discount);
        let mut net = CashSum::new(-strike_pv.value());
        let mut terms = Vec::with_capacity(cashflows.len() + 1);
        for p in cashflows {
            if p.payment_time < start
                || !p.payment_time.is_finite()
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
                if vol.val() < 0. {
                    return Err(InvalidTerms);
                }
                net.add(pv);
                terms.push(GaussianTerm { pv, vol });
            }
        }
        positive_basket_option(terms, strike_pv.value(), net.value(), is_call)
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
