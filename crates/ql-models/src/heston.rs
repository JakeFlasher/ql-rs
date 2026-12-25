use crate::Complex;
use ql_ad::Real;

// Dimensionless Riccati perturbation integrals: B1, integral B1, the
// rho² part of B2/integral B2, and the B0² part of B2/integral B2.
// B = B0 + sigma*B1 + sigma²*B2; B2 is a coefficient, not a derivative.
pub(crate) fn cir_riccati_integrals<T: Real>(x: T) -> [T; 6] {
    if x.val().abs() < 1.0 {
        let mut out = [T::zero(); 6];
        let mut power_over_factorial = T::one();
        let mut two_power = 8.0;
        for n in 0..=24 {
            let n2 = (n + 2) as f64;
            let n3 = (n + 3) as f64;
            let n4 = (n + 4) as f64;
            let g1 = power_over_factorial / n2;
            let g2 = power_over_factorial / (2.0 * n3);
            let g11 = power_over_factorial * ((two_power - 2.0 * n3) / ((n + 1) as f64 * n2 * n3));
            for (sum, term) in out
                .iter_mut()
                .zip([g1, g1 / n3, g2, g2 / n4, g11, g11 / n4])
            {
                *sum += term;
            }
            power_over_factorial *= -x / (n + 1) as f64;
            two_power *= 2.0;
        }
        out
    } else {
        let e = (-x).exp();
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x3 * x;
        [
            (T::one() - (T::one() + x) * e) / x2,
            (x - 2.0 + (x + 2.0) * e) / x3,
            (T::one() - (T::one() + x + x2 * 0.5) * e) / x3,
            (x - 3.0 + (T::from_f64(3.0) + x * 2.0 + x2 * 0.5) * e) / x4,
            (T::one() - e * e - x * e * 2.0) / x3,
            (x - 2.5 + (T::one() + x) * e * 2.0 + e * e * 0.5) / x4,
        ]
    }
}

#[inline]
pub(crate) fn complex_expm1<T: Real>(w: Complex<T>) -> Complex<T> {
    if w.re.val() < -0.5 {
        return w.exp() - Complex::one();
    }
    let half_im = w.im * 0.5;
    let sin_half = half_im.sin();
    let re = w.re.exp_m1() * w.im.cos() - sin_half * sin_half * 2.0;
    let im = w.re.exp() * w.im.sin();
    Complex::new(re, im)
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HestonParams<T: Real> {
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma_v: T,
    pub rho: T,
}
impl<T: Real> HestonParams<T> {
    pub(crate) fn average_variance(&self, expiry: T) -> T {
        use ql_math::ou_moments::{decay_moment2, decay_ratio};
        let x = self.kappa * expiry;
        let initial_weight = decay_ratio(x);
        // 1 - initial_weight loses the entire drift for small kappa * expiry.
        let drift_weight = if x.val().abs() < 0.5 {
            x * decay_moment2(x)
        } else {
            T::one() - initial_weight
        };
        self.v0 * initial_weight + self.theta * drift_weight
    }

    /// Parameter domain for Heston pricing, including zero variance and
    /// attainable variance boundaries. The Feller condition is optional.
    pub fn is_valid(&self) -> bool {
        [self.v0, self.kappa, self.theta, self.sigma_v]
            .iter()
            .all(|x| x.all_lanes_finite() && x.val() >= 0.0)
            && self.rho.all_lanes_finite()
            && self.rho.val().abs() <= 1.0
    }

    pub fn feller_ratio(&self) -> T {
        if self.sigma_v.val().abs() < 1e-14 {
            T::from_f64(f64::INFINITY)
        } else {
            self.kappa * self.theta * 2. / (self.sigma_v * self.sigma_v)
        }
    }
    pub fn satisfies_feller(&self) -> bool {
        self.feller_ratio().val() >= 1.
    }
    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let drift = Complex::i() * u * (rate - div) * tau;
        self.log_char_func(u, tau, drift).exp()
    }

    // The spot and unit-forward characteristic functions differ only by carry.
    pub(crate) fn log_char_func(&self, u: Complex<T>, tau: T, drift: Complex<T>) -> Complex<T> {
        let i = Complex::i();
        let sig_abs = self.sigma_v.val().abs();
        let u_norm = u.re.val().hypot(u.im.val());
        if sig_abs == 0.0
            || (sig_abs < 1e-11 && sig_abs * u_norm <= 1e-2)
            || (!self.sigma_v.has_nonzero_derivative_lanes()
                && sig_abs <= 1e-6
                && sig_abs * u_norm <= 1e-2)
        {
            let (d, c) = crate::heston_small_sigma_step(
                self.kappa,
                self.theta,
                self.sigma_v,
                self.rho,
                tau,
                u,
                Complex::zero(),
            );
            return drift + d * self.v0 + c;
        }
        // Andersen--Lake cancellation-free form with the Little Heston Trap
        // logarithm.  Rationalising xi-d avoids catastrophic cancellation for
        // large |u| and the branch-stable y representation avoids 1-g poles.
        let xi = Complex::from_real(self.kappa) - i * self.rho * self.sigma_v * u;
        let sig2 = self.sigma_v * self.sigma_v;
        let u2iu = u * u + i * u;
        // At high frequencies and near perfect correlation the quadratic
        // terms nearly cancel. Keep 1-rho² explicit there.
        let d2 = if self.rho.val().abs() > 0.9 && u_norm > 2. {
            let quadratic = sig2 * (T::one() - self.rho) * (T::one() + self.rho);
            let linear = self.sigma_v * (self.sigma_v - self.kappa * self.rho * 2.);
            u * u * quadratic + i * u * linear + self.kappa * self.kappa
        } else {
            xi * xi + Complex::from_real(sig2) * u2iu
        };
        let z = d2 * tau * tau;
        if xi.re.val().hypot(xi.im.val()) * tau.val().abs() < 0.1
            && u2iu.re.val().hypot(u2iu.im.val()) * (sig2 * tau * tau).val().abs() < 0.01
        {
            // Near the joint kappa/sigma origin, integrate the Riccati time
            // series directly: subtracting log(psi) from xi*T loses the
            // sigma² factor and its mixed kappa jets even with entire B.
            let mut b = [Complex::zero(); 18];
            b[1] = -u2iu * (tau * 0.5);
            for n in 1..17 {
                let mut square = Complex::zero();
                for j in 1..n {
                    square = square + b[j] * b[n - j];
                }
                b[n + 1] = (square * (sig2 * 0.5) - xi * b[n]) * (tau / (n + 1) as f64);
            }
            let (mut terminal, mut integral) = (Complex::zero(), Complex::zero());
            for (n, coefficient) in b.into_iter().enumerate().skip(1) {
                terminal = terminal + coefficient;
                integral = integral + coefficient / T::from_f64((n + 1) as f64);
            }
            return drift + terminal * self.v0 + integral * (self.kappa * self.theta * tau);
        }
        if z.re.val().hypot(z.im.val()) < 1e-10 {
            // Entire functions of d² retain frequency jets at d=0, unlike
            // taking Complex::sqrt first. B = -q*sinh(dt/2)/(d*psi_plus).
            let one = Complex::one();
            let sinhc = one
                + z * (one / T::from_f64(24.0)
                    + z * (one / T::from_f64(1920.0) + z / T::from_f64(322560.0)));
            let cosh = one
                + z * (one / T::from_f64(8.0)
                    + z * (one / T::from_f64(384.0) + z / T::from_f64(46080.0)));
            let psi_minus = sinhc * tau;
            let psi_plus = cosh + xi * psi_minus * T::from_f64(0.5);
            let a =
                (xi * tau - psi_plus.ln() * T::from_f64(2.0)) * (self.kappa * self.theta / sig2);
            let b = -u2iu * psi_minus / (psi_plus * T::from_f64(2.0));
            return drift + a + b * self.v0;
        }
        let d = d2.sqrt();
        let dot = xi.re.val() * d.re.val() + xi.im.val() * d.im.val();
        let r_over_sig2 = if dot > 0.0 {
            -u2iu / (xi + d)
        } else {
            (xi - d) / sig2
        };
        let r = r_over_sig2 * sig2;
        let y = complex_expm1(-d * tau) / (d * T::from_f64(2.0));
        let ry = r * y;
        let one_minus_ry = Complex::one() - ry;
        let a = if ry.re.val().hypot(ry.im.val()) < 0.01 {
            // Factor sigma² before the logarithm to avoid cancellation and
            // singular quotient jets just outside the perturbation branch.
            let mut log_ratio = Complex::one();
            let mut power = Complex::one();
            for n in 1..=14 {
                power = power * ry;
                log_ratio = log_ratio + power / T::from_f64((n + 1) as f64);
            }
            r_over_sig2
                * (Complex::from_real(tau) + y * log_ratio * T::from_f64(2.0))
                * (self.kappa * self.theta)
        } else {
            Complex::from_real(self.kappa * self.theta / sig2)
                * (r * tau - one_minus_ry.ln() * T::from_f64(2.0))
        };
        let b = (u2iu * y) / one_minus_ry;
        drift + a + b * self.v0
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DoubleHestonParams<T: Real> {
    pub factor1: HestonParams<T>,
    pub factor2: HestonParams<T>,
}
impl<T: Real> DoubleHestonParams<T> {
    pub fn satisfies_feller(&self) -> bool {
        self.factor1.satisfies_feller() && self.factor2.satisfies_feller()
    }
    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let i = Complex::i();
        (i * u * (rate - div) * tau).exp()
            * self
                .factor1
                .char_func_unit_spot(u, T::zero(), T::zero(), tau)
            * self
                .factor2
                .char_func_unit_spot(u, T::zero(), T::zero(), tau)
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BatesParams<T: Real> {
    pub heston: HestonParams<T>,
    pub lambda: T,
    pub mu_j: T,
    pub sigma_j: T,
}
impl<T: Real> BatesParams<T> {
    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let i = Complex::i();
        let half_sig_j2 = self.sigma_j * self.sigma_j * 0.5;
        let jump = (i * u * self.mu_j - Complex::from_real(half_sig_j2) * u * u).exp();
        let comp = (self.mu_j + half_sig_j2).exp() - 1.;
        self.heston.char_func_unit_spot(u, rate, div, tau)
            * (Complex::from_real(self.lambda * tau) * (jump - Complex::one() - i * u * comp)).exp()
    }
}
