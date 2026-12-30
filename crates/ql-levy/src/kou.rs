use crate::{
    LevyModel, QlError,
    cos::{forward_log_ratio, prepaid_difference},
    multi_asset_fourier::norm_cdf_diff_small,
    time_changed_and_sato::Cx,
};
use ql_ad::Real;
use ql_instruments::OptionType;
use ql_math::scaled_math::mul_ratio;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KouJumpDiffusion<T: Real> {
    pub sigma: T,
    pub lambda_j: T,
    pub p_up: T,
    pub eta1: T,
    pub eta2: T,
}
// Real loss and imaginary part of mass * iu / (rate - iu).
// Apply the mass before squaring a small frequency ratio.
fn exponential_jump<T: Real>(mass: T, rate: T, u: T) -> (T, T) {
    let high = u.val().abs() > rate.val().abs();
    let ratio = if high { rate / u } else { u / rate };
    let weight = mass / (T::one() + ratio * ratio);
    let im = weight * ratio;
    (if high { weight } else { im * ratio }, im)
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
    fn conditional_component(&self) -> Option<crate::LevyComponent<T>> {
        Some((*self).into())
    }
    fn tilted_real_exponent(&self, u: T, beta: T) -> Option<T> {
        let leg = |p: T, r: T, shift: T| {
            let a = r - shift;
            mul_ratio(exponential_jump(self.lambda_j * p, a, u).0, r, a)
        };
        let jumps = leg(self.p_up, self.eta1, beta) + leg(T::one() - self.p_up, self.eta2, -beta);
        let w = self.sigma * u;
        Some(-w * 0.5 * w - jumps)
    }
    fn centered_exponent(&self, u: T, beta: T) -> Option<(T, T)> {
        let cutoff = 1. / f64::EPSILON.sqrt();
        if self.eta1.val().max(self.eta2.val()) < cutoff {
            return None;
        }
        let z = Cx::new(beta, u);
        // Center each leg independently. A large negative jump can have a
        // huge log mean even though its exponential moment stays bounded.
        let leg = |p: T, signed_rate: T| {
            let raw = z.scale(p).div(Cx::from_real(signed_rate).sub(z));
            if signed_rate.val().abs() >= cutoff {
                raw.mul(z).scale(T::one() / signed_rate)
            } else {
                raw
            }
        };
        let jumps = leg(self.p_up, self.eta1).add(leg(T::one() - self.p_up, -self.eta2));
        let value = crate::diffusion_exponent(self.sigma, z).add(jumps.scale(self.lambda_j));
        Some((value.re, value.im))
    }
    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid Kou martingale domain");
        -self.char_exponent_shifted(T::zero(), T::one()).0
    }
    fn char_exponent(&self, u: T) -> (T, T) {
        let up = exponential_jump(self.lambda_j * self.p_up, self.eta1, u);
        let down = exponential_jump(self.lambda_j * (T::one() - self.p_up), self.eta2, u);
        let w = self.sigma * u;
        (-w * 0.5 * w - (up.0 + down.0), up.1 - down.1)
    }
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        // Combine E[exp(z J)] - 1 before evaluation to retain small jumps.
        let z = Cx::new(beta, u);
        let diffusion = crate::diffusion_exponent(self.sigma, z);
        if self.gaussian_diffusion_vol().is_some() {
            return (diffusion.re, diffusion.im);
        }
        let skew = self.p_up * self.eta2 - (T::one() - self.p_up) * self.eta1;
        let p = Cx::new(self.eta1 - beta, -u);
        let q = Cx::new(self.eta2 + beta, u);
        let v = Cx::new(skew + beta, u);
        let jump = if u.val().abs() > 1e150 || beta.val().abs() > 1e150 || v.re.val().abs() > 1e150
        {
            z.div(p).mul(v.div(q))
        } else {
            z.mul(v).div(p).div(q)
        };
        let re = diffusion.re + self.lambda_j * jump.re;
        let im = diffusion.im + self.lambda_j * jump.im;
        (re, im)
    }
    fn cumulants(&self, r: T, q: T, t: T) -> (T, T, T) {
        self.validate_martingale_domain()
            .expect("invalid Kou martingale domain");
        let up = mul_ratio(self.lambda_j, self.p_up, self.eta1);
        let down = mul_ratio(self.lambda_j, T::one() - self.p_up, self.eta2);
        let up2 = mul_ratio(up, t, self.eta1);
        let down2 = mul_ratio(down, t, self.eta2);
        let jump_drift = mul_ratio(up, t, self.eta1 - 1.) + mul_ratio(down, t, self.eta2 + 1.);
        let variance = self.sigma * self.sigma;
        let c1 = (r - q - variance * 0.5) * t - jump_drift;
        let c2 = variance * t + (up2 + down2) * 2.;
        let c4 = (up2 / self.eta1 / self.eta1 + down2 / self.eta2 / self.eta2) * 24.;
        (c1, c2, c4)
    }
}

// Kou (2002), Theorem 2 and Appendix B. On a narrow diffusion the Fourier
// grid can miss the no-jump atom. Sum the signed Erlang mixture instead.
impl<T: Real> KouJumpDiffusion<T> {
    pub(crate) fn conditional_strip(
        &self,
        spot: T,
        strikes: &[T],
        rate: T,
        div: T,
        expiry: T,
        kind: impl Fn(usize) -> OptionType,
    ) -> Option<Result<Vec<T>, QlError>> {
        let sd = self.sigma.val() * expiry.val().sqrt();
        let active_up = self.p_up.val() != 0. || self.p_up.has_nonzero_derivative_lanes();
        let active_down = self.p_up.val() != 1. || self.p_up.has_nonzero_derivative_lanes();
        // Keep the normal/Erlang recurrence in its well-conditioned region.
        if self.gaussian_diffusion_vol().is_some()
            || sd > 0.25
            || (active_up && sd * (self.eta1.val() - 1.) > 0.75)
            || (active_down && sd * self.eta2.val() > 0.75)
        {
            return None;
        }
        let m = self.lambda_j.val() * expiry.val();
        let tilted = m
            * (self.p_up.val() * self.eta1.val() / (self.eta1.val() - 1.)
                + (1. - self.p_up.val()) * self.eta2.val() / (self.eta2.val() + 1.));
        let n = poisson_cutoff(m.max(tilted), T::derivative_order())?;
        if strikes.len().checked_add(n)? > 8_388_608 / n {
            return None;
        }

        let mean = self.lambda_j * expiry;
        let up = mean * self.p_up;
        let down = mean * (T::one() - self.p_up);
        let shift = up / (self.eta1 - 1.) - down / (self.eta2 + 1.);
        let (plus, minus) = self.erlang_coefficients(up, down, mean, shift, n);
        let s = self.sigma * expiry.sqrt();
        let asset = crate::fft::discount(div, expiry)(spot);
        let df = crate::fft::discount(rate, expiry);
        Some(
            strikes
                .iter()
                .enumerate()
                .map(|(i, &k)| {
                    let cash = df(k);
                    let log_m = forward_log_ratio(spot, k, (rate - div) * expiry);
                    let diff = prepaid_difference(asset, cash, log_m);
                    let x = log_m - shift;
                    let sign = if kind(i).is_call() { 1. } else { -1. };
                    // Partition on whether the no-jump terminal log spot clears the
                    // strike. The two positive corrections account for jumps that
                    // cross the strike from the other side.
                    let (mid, prob, gap) = if x.val().abs() > 42. * sd {
                        (
                            None,
                            if sign * x.val() > 0. {
                                T::one()
                            } else {
                                T::zero()
                            },
                            T::zero(),
                        )
                    } else {
                        let z = if sd == 0. { T::zero() } else { x / s };
                        let d2 = z - s * 0.5;
                        let gap = if sd < 0.01 {
                            norm_cdf_diff_small(z, s)
                        } else {
                            (z + s * 0.5).norm_cdf() - d2.norm_cdf()
                        };
                        (Some(z), (d2 * sign).norm_cdf(), gap)
                    };
                    let a = if active_up {
                        erlang_tail(&plus, self.eta1 - 1., -x, mid.map(|z| -z), s)
                    } else {
                        T::zero()
                    };
                    let b = if active_down {
                        erlang_tail(&minus, self.eta2, x, mid, s)
                    } else {
                        T::zero()
                    };
                    let price = diff * prob * sign + asset * (gap + a) + cash * b;
                    if !price.all_lanes_finite() {
                        return Err(QlError::InvalidArgument("non-finite conditional Kou price"));
                    }
                    Ok(price.max_val(T::zero()))
                })
                .collect(),
        )
    }

    fn erlang_coefficients(&self, up: T, down: T, mean: T, shift: T, n: usize) -> (Vec<T>, Vec<T>) {
        // A positive and a negative exponential cancel to one exponential,
        // positive with probability b/(a+b). Index j stores order j+1.
        // Tilt positive weights by (a/(a-1))^(j+1) as they are generated.
        let (a, b) = (self.eta1, self.eta2);
        let u = b / (a + b);
        let v = a / (a + b);
        let w = (a - 1.) / (a + b);
        let asset_up = up * (a / (a - 1.));
        let mut p = vec![T::zero(); n];
        let mut q = p.clone();
        p[0] = asset_up;
        q[0] = down;
        let mut plus = p.clone();
        let mut minus = q.clone();
        for count in 2..=n {
            let (mut tp, mut tq) = (T::zero(), T::zero());
            for j in (0..count).rev() {
                tp = p[j] + w * tp;
                tq = q[j] + u * tq;
                let (next_p, next_q) = if j == 0 {
                    let residual = asset_up * tq + down * tp;
                    (u * residual, w * residual)
                } else {
                    (
                        asset_up * p[j - 1] + down * u * tp,
                        down * q[j - 1] + up * v * tq,
                    )
                };
                p[j] = next_p / count as f64;
                q[j] = next_q / count as f64;
                plus[j] += p[j];
                minus[j] += q[j];
            }
        }
        // For each order k the normal tail moment j<k carries a factor
        // 1-(r/(r+1))^(k-j). Sum those coefficients backward in linear time.
        for (row, r, weight) in [
            (&mut plus, a - 1., (-mean - shift).exp()),
            (&mut minus, b, (-mean).exp()),
        ] {
            let (mut tail, mut coeff) = (T::zero(), T::zero());
            for x in row.iter_mut().rev() {
                tail += *x;
                coeff = (tail + r * coeff) / (r + 1.);
                *x = weight * coeff;
            }
        }
        (plus, minus)
    }
}

fn poisson_cutoff(mean: f64, order: usize) -> Option<usize> {
    if !(0.0..=64.).contains(&mean) {
        return None;
    }
    let mut p = (-mean).exp();
    for n in 1usize..=250 {
        p *= mean / n as f64;
        let ratio = mean / (n + 1) as f64;
        // Differentiating the Poisson weights shifts the omitted tail by
        // one count per order, even at zero intensity.
        if ratio < 1. && p / (1. - ratio) < 1e-23 {
            return (n - 1).checked_add(order.max(2));
        }
    }
    None
}

// Weighted truncated normal moments E[1_{Y>0} exp(-r Y) (r Y)^j / j!]
// for Y = x - s²/2 + sZ. The stock tilt gives the same form on the up leg.
fn erlang_tail<T: Real>(weights: &[T], r: T, x: T, mid: Option<T>, s: T) -> T {
    if mid.is_none() && x.val() < 0. {
        return T::zero();
    }
    let width = r * s;
    let var = width * width;
    let loc = r * (x - s * s * 0.5);
    let (cdf, pdf) = if let Some(z) = mid {
        let d = z - s * 0.5;
        ((d - width).norm_cdf(), d.norm_pdf())
    } else {
        (T::one(), T::zero())
    };
    let mut prior = (var * 0.5 - loc).exp() * cdf;
    let mut sum = weights[0] * prior;
    let mut extra = width * pdf;
    for (j, &w) in weights.iter().enumerate().skip(1) {
        let term = ((loc - var) * prior + extra) / j as f64;
        sum += w * term;
        extra = var * prior;
        prior = term;
    }
    sum
}
