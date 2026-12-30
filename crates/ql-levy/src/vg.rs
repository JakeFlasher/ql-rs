use crate::{LevyModel, time_changed_and_sato::Cx};
use ql_ad::Real;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VarianceGamma<T: Real> {
    pub sigma: T,
    pub nu: T,
    pub theta: T,
}

// Keep the distance to the moment boundary consistent in certification and
// pricing. The drift and diffusion may round to one when added separately.
fn moment_margin<T: Real>(sigma: T, nu: T, theta: T, beta: T) -> T {
    let drift = theta * nu * beta;
    let loading = sigma * beta;
    let variance = loading * loading * nu * 0.5;
    let margin = T::one() - drift - variance;
    if margin.val().abs() > 1e-4 * (1. + drift.val().abs() + variance.val().abs()) {
        return margin;
    }
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    T::sum_products(&[
        (one, [T::one(); 5]),
        (-one, [theta, nu, beta, T::one(), T::one()]),
        (one * -0.5, [sigma, sigma, nu, beta, beta]),
    ])
}

fn gamma_clock_half_moment<T: Real>(v: T) -> T {
    if v.val() < 1. / 32. {
        // Stirling series for log(Gamma(x+1/2)/(sqrt(x) Gamma(x))), x=1/v.
        let u = v * v;
        let mut p = T::from_f64(-31. / 18432.);
        for c in [17. / 14336., -1. / 640., 1. / 192., -1. / 8.] {
            p = p * u + c;
        }
        (v * p).exp()
    } else {
        let x = T::one() / v;
        x.sqrt() * ql_vol::gamma_real(x + 0.5) / ql_vol::gamma_real(x + 1.)
    }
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
            let moment = moment_margin(self.sigma, self.nu, self.theta, T::one());
            if !moment.all_lanes_finite() || moment.val() <= 0.0 {
                return Err("VG martingale requires 1 - theta*nu - sigma^2*nu/2 > 0");
            }
            Ok(())
        })
    }

    // When the raw drift dominates the variance, remove theta*z analytically
    // before applying the compensator, using the same convention at every z.
    pub(crate) fn center_drift(&self) -> bool {
        let theta = self.theta.val().abs();
        self.sigma.val().powi(2) + theta * (theta * self.nu.val()) < 1e-4 * theta
    }

    // At fixed forward ATM, condition on G ~ Gamma(1/v, v), v = nu/T.
    // For d = sigma sqrt(T), the first coefficient is E[sqrt(G)]/sqrt(2π).
    // The cubic uses the third and inverse first half moments. Restrict its
    // use to shapes >= 2 so the next inverse moment exists as well.
    pub(crate) fn narrow_atm(
        &self,
        spot: T,
        strikes: &[T],
        rate: T,
        div: T,
        expiry: T,
        kind: impl Fn(usize) -> ql_instruments::OptionType,
    ) -> Option<Result<Vec<T>, crate::QlError>> {
        let d = self.sigma.val() * expiry.val().sqrt();
        if d > 1e-6 || (d > 0. && self.nu.val() > 0.5 * expiry.val()) {
            return None;
        }
        let growth = (rate.val() - div.val()) * expiry.val();
        if d > 0.
            && strikes
                .iter()
                .any(|k| crate::cos::forward_log_ratio(spot.val(), k.val(), growth) != 0.)
        {
            return None;
        }
        let v = self.nu / expiry;
        let width = self.sigma * expiry.sqrt();
        let asset = crate::fft::discount(div, expiry)(spot);
        let a = gamma_clock_half_moment(v) / std::f64::consts::TAU.sqrt();
        let atm = asset * a * width;
        let mut prices = if d == 0. {
            match crate::fft::gaussian_strip(spot, strikes, rate, div, expiry, &kind, T::zero()) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            }
        } else {
            let cubic = (v - 1.) / 6. + T::one() / (T::from_f64(8.) - v * 4.);
            vec![atm * (T::one() + width * width * cubic); strikes.len()]
        };
        let carry = (rate - div) * expiry;
        for (i, (p, &k)) in prices.iter_mut().zip(strikes).enumerate() {
            let x = crate::cos::forward_log_ratio(spot, k, carry);
            if d == 0. {
                if x.val() == 0. && !x.has_nonzero_derivative_lanes() {
                    *p = atm;
                }
            } else if x.has_nonzero_derivative_lanes() {
                // In gap = 1-K/F the payoff derivatives at zero are the
                // exercise probability and the density at the threshold.
                let gap = -(-x).exp_m1();
                let h = width * (v * width * width * 0.125 + 0.5);
                let curvature = h * h / (T::one() - v * 1.5);
                let f0 = a / (T::one() - v * 0.5);
                let slope = T::from_f64(if kind(i).is_call() { 0.5 } else { -0.5 })
                    - f0 * h * (T::one() - curvature / 6.);
                let density = f0 * (T::one() - curvature * 0.5);
                *p += asset * gap * (slope + gap * density * 0.5 / width);
            }
            if !p.all_lanes_finite() {
                return Some(Err(crate::QlError::InvalidArgument(
                    "non-finite VG ATM price",
                )));
            }
        }
        Some(Ok(prices))
    }

    // -log(1-x)/nu = a + a*x*(1/2 + x/3 + ...), x = nu*a.
    fn small_log_remainder(a: Cx<T>, x: Cx<T>) -> Cx<T> {
        let mut sum = Cx::from_real(T::from_f64(1.0 / 25.0));
        for k in (2..25).rev() {
            sum = x.mul(sum).add(Cx::from_real(T::from_f64(1.0 / k as f64)));
        }
        a.mul(x).mul(sum)
    }

    fn exponent(&self, u: T, beta: T, centered: bool) -> (T, T) {
        let z = Cx::new(beta, u);
        let diffusion = crate::diffusion_exponent(self.sigma, z);
        let drift = z.scale(self.theta);
        let a = diffusion.add(drift);
        let x = a.scale(self.nu);
        let result = if x.abs_val() <= 0.05 {
            let first = if centered { diffusion } else { a };
            first.add(Self::small_log_remainder(a, x))
        } else {
            let re = if x.re.val() > 0.5 {
                moment_margin(self.sigma, self.nu, self.theta, beta)
                    + (self.sigma * u) * (self.sigma * u) * self.nu * 0.5
            } else {
                T::one() - x.re
            };
            let log = Cx::new(re, -x.im).ln();
            let raw = Cx::new(-log.re / self.nu, -log.im / self.nu);
            if centered { raw.sub(drift) } else { raw }
        };
        (result.re, result.im)
    }
}

impl<T: Real> LevyModel<T> for VarianceGamma<T> {
    fn centered_increment(&self, u: T, eta: T, a: T, b: T, step: T) -> Option<(T, T)> {
        let z = Cx::new(eta, u);
        let drift = z.scale(self.theta);
        let diffusion = crate::diffusion_exponent(self.sigma, z);
        let xb = drift.add(diffusion.scale(b)).scale(b * self.nu);
        let mut margin = Cx::one().sub(xb);
        if xb.re.val() > 0.5 {
            margin.re = moment_margin(self.sigma, self.nu, self.theta, z.re * b)
                + (self.sigma * u) * (self.sigma * u) * self.nu * b * b * 0.5;
        }
        let quadratic = diffusion.scale(a + b);
        let change = quadratic.add(drift).scale(step).div(margin);
        let x = change.scale(self.nu);
        let psi = if x.abs_val() > 0.05 {
            // The ratio of the two moment margins is 1+x.
            Cx::one()
                .add(x)
                .ln()
                .scale(T::one() / self.nu)
                .sub(drift.scale(step))
        } else {
            let first = quadratic.add(drift.mul(xb)).scale(step).div(margin);
            first.add(Self::small_log_remainder(change, x.neg()))
        };
        Some((psi.re, psi.im))
    }

    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.validate_martingale_domain()?;
        let moment = moment_margin(self.sigma.val(), self.nu.val(), self.theta.val(), beta);
        Ok(Some(beta.is_finite() && moment > 0.0))
    }
    fn gaussian_diffusion_vol(&self) -> Option<T> {
        (self.nu.val() == 0.0 && !self.nu.has_nonzero_derivative_lanes()).then_some(self.sigma)
    }
    fn conditional_component(&self) -> Option<crate::LevyComponent<T>> {
        (self.theta.val() == 0. && !self.theta.has_nonzero_derivative_lanes())
            .then_some((*self).into())
    }
    fn tilted_real_exponent(&self, u: T, beta: T) -> Option<T> {
        let d = moment_margin(self.sigma, self.nu, self.theta, beta);
        let tilted = Self {
            theta: (self.theta + self.sigma * (self.sigma * beta)) / d,
            sigma: self.sigma / d.sqrt(),
            nu: self.nu,
        };
        Some(tilted.char_exponent(u).0)
    }
    fn centered_exponent(&self, u: T, beta: T) -> Option<(T, T)> {
        self.center_drift().then(|| self.exponent(u, beta, true))
    }
    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid VG martingale domain");
        -self.char_exponent_shifted(T::zero(), T::one()).0
    }

    fn char_exponent(&self, u: T) -> (T, T) {
        self.char_exponent_shifted(u, T::zero())
    }
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        self.exponent(u, beta, false)
    }
    fn cumulants(&self, r: T, q: T, t: T) -> (T, T, T) {
        self.validate_martingale_domain()
            .expect("invalid VG martingale domain");
        let centered_stock = self.exponent(T::zero(), T::one(), true).0;
        let scale = self
            .sigma
            .val()
            .powi(2)
            .max(self.theta.val() * (self.theta.val() * self.nu.val()));
        let (c2, c4) = if (self.sigma.val() == 0. && self.theta.val() == 0.)
            || (1e-150..=1e150).contains(&scale)
        {
            let sig2 = self.sigma * self.sigma;
            let skew_var = self.theta * (self.theta * self.nu);
            (
                (sig2 + skew_var) * t,
                (sig2 * sig2 + skew_var * skew_var * 2.0 + sig2 * skew_var * 4.0)
                    * self.nu
                    * 3.0
                    * t,
            )
        } else {
            // A fourth power can overflow or underflow before the clock
            // scale brings the cumulant back into the representable range.
            let (s, h, n, one) = (self.sigma, self.theta, self.nu, T::one());
            let w = ql_ad::ScaledJetCoeff::from_f64(1.);
            (
                T::sum_products(&[(w, [s, s, t, one]), (w, [h, h, n, t])]),
                T::sum_products(&[
                    (w * 3., [s, s, s, s, n, t, one, one]),
                    (w * 6., [h, h, h, h, n, n, n, t]),
                    (w * 12., [s, s, h, h, n, n, t, one]),
                ]),
            )
        };
        ((r - q - centered_stock) * t, c2, c4)
    }
}
