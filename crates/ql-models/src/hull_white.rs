mod forward_bond_option;
pub use forward_bond_option::*;

use crate::short_rate::decay_integral_ratio;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::MathError;

fn zcb_option_from_factors<T: Real>(pe: T, pm: T, strike: T, sigma_p: T, is_call: bool) -> T {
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
    let h = ((pm / (pe * strike)).ln() + T::from_f64(0.5) * sigma_p * sigma_p) / sigma_p;
    if is_call {
        pm * h.norm_cdf() - strike * pe * (h - sigma_p).norm_cdf()
    } else {
        strike * pe * (-h + sigma_p).norm_cdf() - pm * (-h).norm_cdf()
    }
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
        if payment_times.is_empty() {
            return Ok(T::zero());
        }
        let pe = curve.discount_factor(expiry);
        let f_exp = curve.instantaneous_forward(expiry);
        let var_r = self.short_rate_variance(expiry);
        let sqrt_var_r = var_r.sqrt();
        let affine: Vec<(T, T, T, T)> = payment_times
            .iter()
            .enumerate()
            .map(|(i, &tm)| {
                let tau = accrual.get(i).copied().unwrap_or(1.0);
                let ci = if i + 1 == payment_times.len() {
                    fixed * tau + T::one()
                } else {
                    fixed * tau
                };
                let b = self.b_factor(expiry, tm);
                let pm = curve.discount_factor(tm);
                let a = (pm / pe)
                    * (f_exp * b - T::from_f64(0.5) * self.sigma * self.sigma * b * b * var_r)
                        .exp();
                (ci, a, b, pm)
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
        let rstar = ql_math::brent_solve_ad_analytic(f, derivatives, -0.5, 1.0, 1e-12, 200)?;
        let mut total = T::zero();
        for &(ci, a, b, pm) in &affine {
            let ki = a * (-b * rstar).exp();
            let sigma_p = self.sigma * b * sqrt_var_r;
            let option = zcb_option_from_factors(pe, pm, ki, sigma_p, !payer);
            total += ci * option;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_ad::{Dual, Dual2, TapeScope};
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;

    fn single_payment_prices<T: Real>([a, sigma, rate, fixed]: [T; 4], payer: bool) -> (T, T) {
        let model = HullWhite1F { a, sigma };
        let curve = FlatForwardCurve::new(Date(0), rate);
        let cashflow = fixed * 2.0 + T::one();
        let actual = model
            .swaption_jamshidian(&curve, 1.0, &[3.0], &[2.0], fixed, payer)
            .unwrap();
        // A one-payment swaption is exactly a bond option with strike 1/c.
        let reference =
            cashflow * model.zcb_call_put(&curve, 1.0, 3.0, T::one() / cashflow, !payer);
        (actual, reference)
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
    }

    #[test]
    fn jamshidian_dual_and_tape_hessians_match_exact_bond_option_identity() {
        for values in [[0.08, 0.012, 0.03, 0.04], [0.0, 0.03, -0.01, 0.02]] {
            for payer in [false, true] {
                let (dual2, reference) = single_payment_prices(
                    std::array::from_fn(|i| Dual2::<4>::variable(values[i], i)),
                    payer,
                );
                let (dual, _) = single_payment_prices(
                    std::array::from_fn(|i| Dual::<4>::variable(values[i], i)),
                    payer,
                );
                let guard = TapeScope::guard_with_hessian();
                let vars = TapeScope::with_active(|t| values.map(|v| t.input(v)));
                let (out, _) = single_payment_prices(vars, payer);
                let (value, gradient, hessian) =
                    guard.stop().unwrap().value_grad_and_hessian(&out, &vars);
                close(value, reference.val);
                close(dual.val, reference.val);
                close(dual2.val, reference.val);
                for (i, row) in hessian.iter().enumerate() {
                    close(gradient[i], reference.d1[i]);
                    close(dual.d[i], reference.d1[i]);
                    close(dual2.d1[i], reference.d1[i]);
                    for (j, &entry) in row.iter().enumerate() {
                        close(entry, reference.d2[i][j]);
                        close(dual2.d2[i][j], reference.d2[i][j]);
                    }
                }
            }
        }
    }
}
