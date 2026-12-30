use crate::Complex;
use ql_ad::Real;

pub(crate) use ql_math::ou_moments::{cir_riccati_integrals, mean_reverting_weights};
pub use ql_math::ou_moments::{mean_reverting_average, variance_of_cir_average};

/// Complex `exp(w) - 1` with cancellation-free real part at the origin.
#[inline]
pub fn complex_expm1<T: Real>(w: Complex<T>) -> Complex<T> {
    if w.re.val() < -0.5 {
        return w.exp() - Complex::one();
    }
    let half_im = w.im * 0.5;
    let sin_half = half_im.sin();
    let re = w.re.exp_m1() * w.im.cos() - sin_half * sin_half * 2.0;
    let im = w.re.exp() * w.im.sin();
    Complex::new(re, im)
}

pub(crate) fn use_small_sigma<T: Real>(sigma: T, tau: T, u: f64, previous: f64) -> bool {
    let vol = sigma.val().abs();
    // Both frequency forcing and incoming Riccati exposure accumulate over time.
    let duration = tau.val().abs().max(1.);
    vol == 0.
        || ((vol < 1e-11 || (vol <= 1e-6 && !sigma.has_nonzero_derivative_lanes()))
            && vol * (u * duration + (previous * duration).sqrt()) <= 1e-2)
}

pub(crate) fn cir_feller_ratio<T: Real>(kappa: T, theta: T, sigma: T) -> T {
    if sigma.val() == 0. {
        T::from_f64(f64::INFINITY)
    } else if (sigma.val() * sigma.val()).is_normal()
        && (kappa.val() * theta.val() * 2.).is_normal()
    {
        kappa * theta * 2. / (sigma * sigma)
    } else if (kappa.val() * theta.val()).is_normal() || kappa.val() == 0. || theta.val() == 0. {
        kappa * theta / sigma / sigma * 2.
    } else {
        (kappa / sigma) * (theta / sigma) * 2.
    }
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
        mean_reverting_average(self.v0, self.theta, self.kappa * expiry)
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
        cir_feller_ratio(self.kappa, self.theta, self.sigma_v)
    }
    pub fn satisfies_feller(&self) -> bool {
        cir_feller_ratio(self.kappa.val(), self.theta.val(), self.sigma_v.val()) >= 1.
    }
    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let drift = Complex::i() * u * (rate - div) * tau;
        self.log_char_func(u, tau, drift).exp()
    }

    // The spot and unit-forward characteristic functions differ only by carry.
    pub(crate) fn log_char_func(&self, u: Complex<T>, tau: T, drift: Complex<T>) -> Complex<T> {
        if u.re.val() == 0.
            && (u.im.val() == 0. || u.im.val() == -1.)
            && !u.re.has_nonzero_derivative_lanes()
            && !u.im.has_nonzero_derivative_lanes()
            && self.is_valid()
        {
            return drift;
        }
        let u_norm = u.re.val().hypot(u.im.val());
        // The small-sigma expansion contains fourth powers of u. On a
        // very narrow distribution keep the Riccati solution in variance
        // units D/m², with m chosen passively from the frequency. This
        // substitution is exact, including the linear drift term iu/m².
        if u_norm > 1e50 {
            let m = u_norm.min(1e150);
            let scaled = Self {
                v0: self.v0 * m * m,
                theta: self.theta * m * m,
                sigma_v: self.sigma_v * m,
                ..*self
            };
            return scaled.affine_log(u / T::from_f64(m), tau, drift, 1. / m);
        }
        if use_small_sigma(self.sigma_v, tau, u_norm, 0.) {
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
        self.affine_log(u, tau, drift, 1.)
    }

    fn affine_log(&self, u: Complex<T>, tau: T, drift: Complex<T>, inv_scale: f64) -> Complex<T> {
        let i = Complex::i();
        // Andersen--Lake cancellation-free form with the Little Heston Trap
        // logarithm.  Rationalising xi-d avoids catastrophic cancellation for
        // large |u| and the branch-stable y representation avoids 1-g poles.
        let xi = Complex::from_real(self.kappa) - i * self.rho * self.sigma_v * u;
        let sig2 = self.sigma_v * self.sigma_v;
        let u2iu = u * u + i * u * T::from_f64(inv_scale);
        // At high frequencies and near perfect correlation the quadratic
        // terms nearly cancel. Keep 1-rho² explicit there.
        let d2 = if self.rho.val().abs() > 0.9 && u.re.val().hypot(u.im.val()) > 2. * inv_scale {
            let quadratic = sig2 * (T::one() - self.rho) * (T::one() + self.rho);
            let linear = self.sigma_v * (self.sigma_v * inv_scale - self.kappa * self.rho * 2.);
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
        let mut one_minus_ry = Complex::one() - ry;
        if dot < 0. && one_minus_ry.re.val().hypot(one_minus_ry.im.val()) < 0.1 {
            // Near -i with negative share-measure speed, 1 - r*y can
            // round to zero. Retain the exponential and rationalize d+xi.
            one_minus_ry = (-d * tau).exp() - u2iu * sig2 / (d - xi) * y;
        }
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
/// Compensated log drift per unit jump intensity for a normal log jump
/// with mean `mu` and variance `2 * half_var`. This is E[J − (exp(J) − 1)].
pub fn merton_log_drift<T: Real>(mu: T, half_var: T) -> T {
    let b = mu + half_var;
    if b.val().abs() < 0.01 {
        -half_var - b * b * ql_math::ou_moments::decay_moment2(-b)
    } else {
        mu - b.exp_m1()
    }
}

// Keep the integrated count inside products. The per-jump second
// moment can vanish while aggregate variance and its risk remain finite.
pub(crate) fn merton_jump_drift<T: Real>(mu: T, sigma: T, count: T) -> T {
    let v = sigma * sigma * 0.5;
    let b = mu + v;
    if b.val().abs() < 0.01 {
        let half = (count * sigma) * sigma * 0.5;
        -half - (count * mu + half) * b * ql_math::ou_moments::decay_moment2(-b)
    } else if b.val() > 700. {
        count * (mu + 1.) - crate::cross_asset_model::apply_log_growth(count, b)
    } else {
        count * merton_log_drift(mu, v)
    }
}

pub(crate) fn merton_jump_variance<T: Real>(mu: T, sigma: T, count: T) -> T {
    count * mu * mu + count * sigma * sigma
}

// A compound Poisson cumulant is the count times a raw jump moment.
// Use the normal moment recursion for orders 3 and higher.
pub(crate) fn merton_jump_cumulants<T: Real, const N: usize>(mu: T, sigma: T, count: T) -> [T; N] {
    let mut prev = count * mu;
    let mut last = merton_jump_variance(mu, sigma, count);
    std::array::from_fn(|i| match i {
        0 => merton_jump_drift(mu, sigma, count),
        1 => last,
        _ => {
            let next = last * mu + prev * sigma * sigma * i as f64;
            (prev, last) = (last, next);
            next
        }
    })
}

pub(crate) fn merton_jump_ln_cf<T: Real>(mu: T, sigma: T, count: T, z: Complex<T>) -> Complex<T> {
    let g = Complex::i() * z;
    let b = mu + sigma * sigma * 0.5;
    // Around g=1 switch to the stock measure. The reflected jump has
    // mean −μ−σ², count I·exp(b), and argument 1−g, keeping both roots
    // exact without discarding the frequency derivatives at the roots.
    let h = Complex::one() - g;
    let (mu, g, b, count) = if h.re.val().hypot(h.im.val()) < 0.25
        && b.val() > -32.
        && count.val().ln() + b.val() < f64::MAX.ln()
    {
        (
            -mu - sigma * sigma,
            h,
            -b,
            crate::cross_asset_model::apply_log_growth(count, b),
        )
    } else {
        (mu, g, b, count)
    };
    let gs = g * sigma;
    let a = g * mu + gs * gs * T::from_f64(0.5);
    if b.val().abs() < 0.01 && a.re.val().hypot(a.im.val()) < 0.01 {
        let tail = (3..=11).rev().fold(Complex::one(), |p, n| {
            Complex::one() + a * p / T::from_f64(n as f64)
        });
        let half = count * sigma * sigma * 0.5;
        let ia = g * (g * half + count * mu);
        (ia * a * tail) * T::from_f64(0.5) + g * (g * half + merton_jump_drift(mu, sigma, count))
    } else if a.re.val() > 700. || b.val() > 700. {
        let shifted = crate::cross_asset_model::apply_log_growth(count, b);
        let value = crate::cross_asset_model::apply_log_growth(count, a.re);
        Complex::new(value * a.im.cos() - count, value * a.im.sin()) - g * (shifted - count)
    } else {
        (complex_expm1(a) - g * b.exp_m1()) * count
    }
}

impl<T: Real> BatesParams<T> {
    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        self.heston.char_func_unit_spot(u, rate, div, tau)
            * merton_jump_ln_cf(self.mu_j, self.sigma_j, self.lambda * tau, u).exp()
    }
}
