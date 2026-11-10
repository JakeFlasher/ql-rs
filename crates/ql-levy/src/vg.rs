use crate::LevyModel;
use ql_ad::Real;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VarianceGamma<T: Real> {
    pub sigma: T,
    pub nu: T,
    pub theta: T,
}
impl<T: Real> VarianceGamma<T> {
    /// Validate the VG parameters and the stock's finite first exponential moment.
    pub fn validate_martingale_domain(&self) -> Result<(), &'static str> {
        if [self.sigma, self.nu, self.theta]
            .iter()
            .any(|x| !x.val().is_finite())
        {
            return Err("VG parameters must be finite");
        }
        if self.sigma.val() < 0.0 || self.nu.val() < 0.0 {
            return Err("VG requires sigma >= 0 and nu >= 0");
        }
        let moment =
            (T::one() - self.theta * self.nu - self.sigma * self.sigma * self.nu * 0.5).val();
        if !moment.is_finite() || moment <= 0.0 {
            return Err("VG martingale requires 1 - theta*nu - sigma^2*nu/2 > 0");
        }
        Ok(())
    }
}
impl<T: Real> LevyModel<T> for VarianceGamma<T> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.validate_martingale_domain()?;
        let moment = 1.0
            - self.theta.val() * self.nu.val() * beta
            - self.sigma.val().powi(2) * self.nu.val() * beta * beta * 0.5;
        Ok(Some(beta.is_finite() && moment > 0.0))
    }
    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid VG martingale domain");
        if self.nu.val().abs() < 1e-10 {
            // Taylor expansion of log(1-nu*theta-nu*sigma²/2)/nu;
            // retaining nu terms keeps the VG->Black limit differentiable.
            let a = self.theta + self.sigma * self.sigma * 0.5;
            -a - self.nu * a * a * 0.5 - self.nu * self.nu * a * a * a / 3.0
        } else {
            (T::one() - self.theta * self.nu - self.sigma * self.sigma * self.nu * 0.5).ln()
                / self.nu
        }
    }
    fn char_exponent(&self, u: T) -> (T, T) {
        if self.nu.val().abs() < 1e-10 {
            // Polar-form VG exponent expanded around nu=0.  This is the
            // Brownian limit plus its first two variance-gamma corrections.
            let cr = self.sigma * self.sigma * u * u * 0.5;
            let ci = -self.theta * u;
            let c2r = cr * cr - ci * ci;
            let c2i = cr * ci * 2.0;
            let c3r = c2r * cr - c2i * ci;
            let c3i = c2r * ci + c2i * cr;
            return (
                -cr + self.nu * c2r * 0.5 - self.nu * self.nu * c3r / 3.0,
                -ci + self.nu * c2i * 0.5 - self.nu * self.nu * c3i / 3.0,
            );
        }
        let a = T::one() + self.sigma * self.sigma * self.nu * u * u * 0.5;
        let b = -self.theta * self.nu * u;
        let rr = (a * a + b * b).sqrt();
        let ph = (b / a).atan();
        (-rr.ln() / self.nu, -ph / self.nu)
    }
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        let sig2 = self.sigma * self.sigma;
        let u2_b2 = u * u - beta * beta;
        if self.nu.val().abs() < 1e-10 {
            let cr = -self.theta * beta + sig2 * u2_b2 * 0.5;
            let ci = -u * (self.theta + sig2 * beta);
            let c2r = cr * cr - ci * ci;
            let c2i = cr * ci * 2.0;
            let c3r = c2r * cr - c2i * ci;
            let c3i = c2r * ci + c2i * cr;
            return (
                -cr + self.nu * c2r * 0.5 - self.nu * self.nu * c3r / 3.0,
                -ci + self.nu * c2i * 0.5 - self.nu * self.nu * c3i / 3.0,
            );
        }
        let a = T::one() - self.theta * self.nu * beta + sig2 * self.nu * u2_b2 * 0.5;
        let b = -u * self.nu * (self.theta + sig2 * beta);
        let rr = (a * a + b * b).sqrt();
        let ph = (b / a).atan();
        (-rr.ln() / self.nu, -ph / self.nu)
    }
    fn cumulants(&self, r: T, q: T, t: T) -> (T, T, T) {
        let om = self.martingale_compensator();
        let sig2 = self.sigma * self.sigma;
        let sig4 = sig2 * sig2;
        let theta2 = self.theta * self.theta;
        let theta4 = theta2 * theta2;
        let nu2 = self.nu * self.nu;
        let nu3 = nu2 * self.nu;
        (
            (r - q + om + self.theta) * t,
            (sig2 + self.nu * theta2) * t,
            (sig4 * self.nu + theta4 * nu3 * 2.0 + sig2 * theta2 * nu2 * 4.0) * 3.0 * t,
        )
    }
}
