#[doc(hidden)]
pub mod forward_bond_option;
pub use forward_bond_option::{HwBondCashflow, HwBondOptionError};

use crate::short_rate::decay_integral_ratio;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::MathError;

pub(crate) fn zcb_option_from_factors<T: Real>(
    pe: T,
    pm: T,
    strike: T,
    sigma_p: T,
    is_call: bool,
) -> T {
    if sigma_p.val() <= 0.0 {
        let intrinsic = if is_call {
            pm - strike * pe
        } else {
            strike * pe - pm
        };
        if intrinsic.val() != 0.0 {
            return intrinsic.max_val(T::zero());
        }
        // 1^NaN = 1: zero primal correction, NaN only on moving moneyness
        // jets. Real equality compares primals, not derivative lanes.
        let kink = (T::one() + intrinsic).powf(f64::NAN) - T::one();
        if sigma_p.val() == 0.0 {
            // Fixed-ATM right-volatility jet, including mixed factor risk.
            return pm * (sigma_p - sigma_p * sigma_p * sigma_p / 24.0)
                / std::f64::consts::TAU.sqrt()
                + kink;
        }
        return kink;
    }
    if pe.val() <= 0.0 || pm.val() <= 0.0 || strike.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    // Both legs are already discounted and sigma_p is the total deviation.
    ql_vol::black76_undiscounted(pm, strike * pe, sigma_p, T::one(), is_call)
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HullWhite1F<T: Real> {
    pub a: T,
    pub sigma: T,
}
impl<T: Real> HullWhite1F<T> {
    pub fn b_factor(&self, t: f64, big_t: f64) -> T {
        let dt = big_t - t;
        decay_integral_ratio(self.a * dt) * dt
    }
    fn short_rate_variance(&self, t: f64) -> T {
        // Unit-sigma variance factor; callers supply sigma squared.
        decay_integral_ratio(self.a * (2.0 * t)) * t
    }
    pub fn zcb_affine_coeffs(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
    ) -> (T, T) {
        let b = self.b_factor(t, big_t);
        let p0t = curve.discount_factor(t);
        let p0_t = curve.discount_factor(big_t);
        let f = curve.instantaneous_forward(t);
        let var_r = self.short_rate_variance(t);
        let a = (p0_t / p0t)
            * (f * b - T::from_f64(0.5) * self.sigma * self.sigma * b * b * var_r).exp();
        (a, b)
    }
    pub fn zcb_price(&self, curve: &impl YieldTermStructure<T>, t: f64, big_t: f64, r_t: T) -> T {
        let (a, b) = self.zcb_affine_coeffs(curve, t, big_t);
        a * (-b * r_t).exp()
    }
    pub fn zcb_call_put(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        maturity: f64,
        strike: T,
        is_call: bool,
    ) -> T {
        let pe = curve.discount_factor(expiry);
        let pm = curve.discount_factor(maturity);
        let b = self.b_factor(expiry, maturity);
        let var_r = self.short_rate_variance(expiry);
        let sigma_p = self.sigma * b * var_r.sqrt();
        zcb_option_from_factors(pe, pm, strike, sigma_p, is_call)
    }
    pub fn swaption_jamshidian(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        payment_times: &[f64],
        accrual: &[f64],
        fixed: T,
        payer: bool,
    ) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if payment_times.is_empty() {
                return Ok(T::zero());
            }
            if !self.a.all_lanes_finite()
                || !self.sigma.all_lanes_finite()
                || !fixed.all_lanes_finite()
                || !expiry.is_finite()
            {
                return Err(MathError::NonFiniteEvaluation);
            }
            let pe = curve.discount_factor(expiry);
            if !pe.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            let mut cashflows = Vec::with_capacity(payment_times.len());
            let mut all_nonneg_cf = true;
            let mut all_valid_cf =
                self.a.val() >= 0.0 && self.sigma.val() >= 0.0 && expiry >= 0.0 && pe.val() > 0.0;
            for (i, &tm) in payment_times.iter().enumerate() {
                if !tm.is_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                let tau = accrual.get(i).copied().unwrap_or(1.0);
                if !tau.is_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                let ci = if i + 1 == payment_times.len() {
                    fixed * tau + T::one()
                } else {
                    fixed * tau
                };
                let pm = curve.discount_factor(tm);
                if !ci.all_lanes_finite() || !pm.all_lanes_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                if ci.val() < 0.0 {
                    all_nonneg_cf = false;
                }
                if tm < expiry || pm.val() <= 0.0 {
                    all_valid_cf = false;
                }
                cashflows.push(HwBondCashflow {
                    payment_time: tm,
                    discount: pm,
                    amount: ci,
                });
            }
            if all_valid_cf && all_nonneg_cf {
                return self
                    .forward_coupon_bond_option(expiry, expiry, pe, &cashflows, T::one(), !payer)
                    .map_err(|e| match e {
                        HwBondOptionError::UndefinedRisk => MathError::Singular,
                        HwBondOptionError::InvalidTerms | HwBondOptionError::Numerical => {
                            MathError::NonFiniteEvaluation
                        }
                    });
            }
            if expiry <= 0.0 || self.sigma.val() <= 0.0 {
                let bond_pv = cashflows
                    .iter()
                    .fold(T::zero(), |acc, cf| acc + cf.amount * cf.discount);
                let diff = if payer { pe - bond_pv } else { bond_pv - pe };
                return Ok(diff.max_val(T::zero()));
            }
            let f_exp = curve.instantaneous_forward(expiry);
            let var_r = self.short_rate_variance(expiry);
            let sqrt_var_r = var_r.sqrt();
            let affine: Vec<(T, T, T, T)> = cashflows
                .iter()
                .map(|cf| {
                    let b = self.b_factor(expiry, cf.payment_time);
                    let a = (cf.discount / pe)
                        * (f_exp * b - T::from_f64(0.5) * self.sigma * self.sigma * b * b * var_r)
                            .exp();
                    (cf.amount, a, b, cf.discount)
                })
                .collect();
            let f = |r: T| {
                let mut sum = T::zero();
                for &(ci, a, b, _) in &affine {
                    sum += ci * a * (-b * r).exp();
                }
                sum - T::one()
            };
            let derivatives = |r: f64| {
                let mut fx = T::zero();
                let mut fxx = 0.0;
                for &(ci, a, b, _) in &affine {
                    let discounted = ci * a * (-b * T::from_f64(r)).exp();
                    fx -= discounted * b;
                    fxx += discounted.val() * b.val() * b.val();
                }
                (fx, fxx)
            };
            let f_val = |r: f64| -> f64 {
                affine
                    .iter()
                    .map(|&(ci, a, b, _)| ci.val() * a.val() * (-b.val() * r).exp())
                    .sum::<f64>()
                    - 1.0
            };
            let r0 = if f_exp.val().is_finite() {
                f_exp.val()
            } else {
                0.0
            };
            let sigma_r = (self.sigma.val().abs() * sqrt_var_r.val().abs()).max(1e-3);
            let max_span = (56.0 * sigma_r).max(10.0);
            let y0 = f_val(r0);
            if !y0.is_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            let rstar = if y0 == 0.0 {
                ql_math::brent_solve_ad_analytic(f, derivatives, r0, r0, 1e-12, 200)?
            } else {
                let mut step = sigma_r.max(0.05);
                let mut bracket = None;
                let mut lo_prev = r0;
                let mut hi_prev = r0;
                let mut y_lo_prev = y0;
                let mut y_hi_prev = y0;
                while step <= max_span {
                    let hi = r0 + step;
                    let y_hi = f_val(hi);
                    if y_hi.is_finite() && y_hi * y_hi_prev <= 0.0 {
                        bracket = Some((hi_prev, hi));
                        break;
                    }
                    let lo = r0 - step;
                    let y_lo = f_val(lo);
                    if y_lo.is_finite() && y_lo * y_lo_prev <= 0.0 {
                        bracket = Some((lo, lo_prev));
                        break;
                    }
                    if y_hi.is_finite() {
                        hi_prev = hi;
                        y_hi_prev = y_hi;
                    }
                    if y_lo.is_finite() {
                        lo_prev = lo;
                        y_lo_prev = y_lo;
                    }
                    step *= 2.0;
                }
                let Some((lo, hi)) = bracket else {
                    let bond_pv = cashflows
                        .iter()
                        .fold(T::zero(), |acc, cf| acc + cf.amount * cf.discount);
                    if y0 > 0.0 && y_hi_prev > 0.0 && y_lo_prev > 0.0 {
                        return Ok(if payer {
                            T::zero()
                        } else {
                            (bond_pv - pe).max_val(T::zero())
                        });
                    }
                    if y0 < 0.0 && y_hi_prev < 0.0 && y_lo_prev < 0.0 {
                        return Ok(if payer {
                            (pe - bond_pv).max_val(T::zero())
                        } else {
                            T::zero()
                        });
                    }
                    return Err(MathError::NotBracketed);
                };
                ql_math::brent_solve_ad_analytic(f, derivatives, lo, hi, 1e-12, 200)?
            };
            let mut total = T::zero();
            for &(ci, a, b, pm) in &affine {
                let ki = a * (-b * rstar).exp();
                let sigma_p = self.sigma * b * sqrt_var_r;
                let option = zcb_option_from_factors(pe, pm, ki, sigma_p, !payer);
                total += ci * option;
            }
            Ok(total)
        })
    }
}
