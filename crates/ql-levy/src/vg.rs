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
        ql_ad::TapeScope::rollback_on_err(|| {
            if [self.sigma, self.nu, self.theta]
                .iter()
                .any(|x| !x.all_lanes_finite())
            {
                return Err("VG parameters must be finite");
            }
            if self.sigma.val() < 0.0 || self.nu.val() < 0.0 {
                return Err("VG requires sigma >= 0 and nu >= 0");
            }
            let moment = T::one() - self.theta * self.nu - self.sigma * self.sigma * self.nu * 0.5;
            if !moment.all_lanes_finite() || moment.val() <= 0.0 {
                return Err("VG martingale requires 1 - theta*nu - sigma^2*nu/2 > 0");
            }
            Ok(())
        })
    }
}
// -log(1 + nu*c)/nu. The dimensionless switch also covers shifted frequencies.
fn small_nu_exponent<T: Real>(nu: T, cr: T, ci: T) -> Option<(T, T)> {
    let zr = nu * cr;
    let zi = nu * ci;
    if zr.val().hypot(zi.val()) > 0.05 {
        return None;
    }
    let (mut sr, mut si) = (T::from_f64(1.0 / 25.0), T::zero());
    for k in (0..24).rev() {
        let real = sr * zr - si * zi;
        si = sr * zi + si * zr;
        sr = real + if k % 2 == 0 { 1.0 } else { -1.0 } / (k + 1) as f64;
    }
    Some((-cr * sr + ci * si, -cr * si - ci * sr))
}

impl<T: Real> LevyModel<T> for VarianceGamma<T> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.validate_martingale_domain()?;
        let moment = 1.0
            - self.theta.val() * self.nu.val() * beta
            - self.sigma.val().powi(2) * self.nu.val() * beta * beta * 0.5;
        Ok(Some(beta.is_finite() && moment > 0.0))
    }
    fn gaussian_diffusion_vol(&self) -> Option<T> {
        (self.nu.val() == 0.0 && !self.nu.has_nonzero_derivative_lanes()).then_some(self.sigma)
    }
    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid VG martingale domain");
        let a = self.theta + self.sigma * self.sigma * 0.5;
        let x = a * self.nu;
        if x.val().abs() <= 0.05 {
            // log(1-x)/nu, retaining all first/second jets at nu = 0.
            let mut sum = T::from_f64(1.0 / 25.0);
            for k in (0..24).rev() {
                sum = sum * x + 1.0 / (k + 1) as f64;
            }
            -a * sum
        } else {
            (T::one() - x).ln() / self.nu
        }
    }

    fn char_exponent(&self, u: T) -> (T, T) {
        let cr = self.sigma * self.sigma * u * u * 0.5;
        let ci = -self.theta * u;
        if let Some(value) = small_nu_exponent(self.nu, cr, ci) {
            return value;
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
        let cr = -self.theta * beta + sig2 * u2_b2 * 0.5;
        let ci = -u * (self.theta + sig2 * beta);
        if let Some(value) = small_nu_exponent(self.nu, cr, ci) {
            return value;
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
