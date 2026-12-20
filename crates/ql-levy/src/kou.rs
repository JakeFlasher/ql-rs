use crate::LevyModel;
use ql_ad::Real;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KouJumpDiffusion<T: Real> {
    pub sigma: T,
    pub lambda_j: T,
    pub p_up: T,
    pub eta1: T,
    pub eta2: T,
}
impl<T: Real> KouJumpDiffusion<T> {
    /// Validate the jump parameters and the stock's finite first exponential moment.
    pub fn validate_martingale_domain(&self) -> Result<(), &'static str> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [self.sigma, self.lambda_j, self.p_up, self.eta1, self.eta2]
                .iter()
                .any(|x| !x.all_lanes_finite())
            {
                return Err("Kou parameters must be finite");
            }
            if self.sigma.val() < 0.0
                || self.lambda_j.val() < 0.0
                || !(0.0..=1.0).contains(&self.p_up.val())
                || self.eta2.val() <= 0.0
            {
                return Err("Kou requires sigma >= 0, lambda >= 0, 0 <= p_up <= 1 and eta2 > 0");
            }
            if self.eta1.val() <= 1.0 {
                return Err("Kou martingale requires eta1 > 1");
            }
            Ok(())
        })
    }
}
impl<T: Real> LevyModel<T> for KouJumpDiffusion<T> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.validate_martingale_domain()?;
        Ok(Some(
            beta.is_finite() && beta > -self.eta2.val() && beta < self.eta1.val(),
        ))
    }
    fn gaussian_diffusion_vol(&self) -> Option<T> {
        (self.lambda_j.val() == 0.0 && !self.lambda_j.has_nonzero_derivative_lanes())
            .then_some(self.sigma)
    }
    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid Kou martingale domain");
        -self.sigma * self.sigma * 0.5
            - self.lambda_j
                * (self.p_up * self.eta1 / (self.eta1 - 1.0)
                    + (T::one() - self.p_up) * self.eta2 / (self.eta2 + 1.0)
                    - 1.0)
    }
    fn char_exponent(&self, u: T) -> (T, T) {
        let u2 = u * u;
        let eta1_sq = self.eta1 * self.eta1;
        let eta2_sq = self.eta2 * self.eta2;
        let p_down = T::one() - self.p_up;
        let d1 = eta1_sq + u2;
        let d2 = eta2_sq + u2;
        let r1 = eta1_sq / d1;
        let r2 = eta2_sq / d2;
        let re = -self.sigma * self.sigma * u2 * 0.5
            + self.lambda_j * (self.p_up * r1 + p_down * r2 - 1.0);
        let im = self.lambda_j * u * (self.p_up * self.eta1 / d1 - p_down * self.eta2 / d2);
        (re, im)
    }
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        let u2 = u * u;
        let e1 = self.eta1 - beta;
        let e2 = self.eta2 + beta;
        let sig2 = self.sigma * self.sigma;
        let p_down = T::one() - self.p_up;
        let d1 = (self.eta1 - beta) * (self.eta1 - beta) + u * u;
        let d2 = (self.eta2 + beta) * (self.eta2 + beta) + u * u;
        let b2_u2 = beta * beta - u2;
        let up_ratio = self.p_up * self.eta1 / d1;
        let down_ratio = p_down * self.eta2 / d2;
        let re = sig2 * b2_u2 * 0.5 + self.lambda_j * (up_ratio * e1 + down_ratio * e2 - 1.0);
        let im = sig2 * u * beta + self.lambda_j * u * (up_ratio - down_ratio);
        (re, im)
    }
    fn cumulants(&self, r: T, q: T, t: T) -> (T, T, T) {
        let om = self.martingale_compensator();
        let p_down = T::one() - self.p_up;
        let eta1_2 = self.eta1 * self.eta1;
        let eta2_2 = self.eta2 * self.eta2;
        let eta1_3 = eta1_2 * self.eta1;
        let eta2_3 = eta2_2 * self.eta2;
        let eta1_4 = eta1_3 * self.eta1;
        let eta2_4 = eta2_3 * self.eta2;
        let c1 = (r - q + om + self.lambda_j * (self.p_up / self.eta1 - p_down / self.eta2)) * t;
        let c2 = (self.sigma * self.sigma
            + self.lambda_j * 2.0 * (self.p_up / eta1_2 + p_down / eta2_2))
            * t;
        let c4 = self.lambda_j * 24.0 * (self.p_up / eta1_4 + p_down / eta2_4) * t;
        (c1, c2, c4)
    }
}
