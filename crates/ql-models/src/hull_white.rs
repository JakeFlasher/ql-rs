use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::MathError;

fn zcb_option_from_factors<T: Real>(pe: T, pm: T, strike: T, sigma_p: T, is_call: bool) -> T {
    if sigma_p.val().abs() < 1e-14 {
        let intrinsic = pm - strike * pe;
        return if is_call {
            intrinsic.max_val(T::zero())
        } else {
            (-intrinsic).max_val(T::zero())
        };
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
        if (self.a * dt).val().abs() < 1e-6 {
            let d = T::from_f64(dt);
            d - self.a * d * d * 0.5 + self.a * self.a * d * d * d / 6.0
        } else {
            (T::one() - (-self.a * dt).exp()) / self.a
        }
    }
    fn short_rate_variance(&self, t: f64) -> T {
        if (self.a * t).val().abs() < 1e-6 {
            let tt = T::from_f64(t);
            tt - self.a * tt * tt + self.a * self.a * tt * tt * tt * 2.0 / 3.0
        } else {
            (T::one() - (-self.a * T::from_f64(2.0 * t)).exp()) / (self.a * T::from_f64(2.0))
        }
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
        let rstar = ql_math::brent_solve_ad(f, -0.5, 1.0, 1e-12, 200)?;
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
