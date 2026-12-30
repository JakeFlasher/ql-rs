use crate::{LevyModel, time_changed_and_sato::Cx};
use ql_ad::Real;
use ql_instruments::OptionType;
use ql_vol::{black_scholes_price, gamma_real};

const GL8_NODES: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.525532409916329,
    -0.1834346424956498,
    0.1834346424956498,
    0.525532409916329,
    0.7966664774136267,
    0.9602898564975363,
];
const GL8_WEIGHTS: [f64; 8] = [
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.362683783378362,
    0.362683783378362,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
];
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgmyProcess<T: Real> {
    pub sigma: T,
    pub c: T,
    pub g: T,
    pub m: T,
    pub y: T,
}
impl<T: Real> CgmyProcess<T> {
    /// Validate the CGMY parameters and the stock's finite first exponential moment.
    pub fn validate_martingale_domain(&self) -> Result<(), &'static str> {
        if [self.sigma, self.c, self.g, self.m, self.y]
            .iter()
            .any(|x| !x.all_lanes_finite())
        {
            return Err("CGMY parameters must be finite");
        }
        if self.sigma.val() < 0.0
            || self.c.val() < 0.0
            || self.g.val() <= 0.0
            || self.y.val() <= 0.0
            || self.y.val() >= 2.0
        {
            return Err("CGMY requires sigma >= 0, C >= 0, G > 0 and 0 < Y < 2");
        }
        if self.m.val() <= 1.0 {
            return Err("CGMY martingale requires M > 1");
        }
        Ok(())
    }

    pub(crate) fn center_drift(&self) -> bool {
        self.m.val().max(self.g.val()) > 128.
    }

    // (x^p - a^p)/p, including both derivatives at p = 0.
    fn power_difference(x: Cx<T>, a: T, p: T) -> Cx<T> {
        Self::power_difference_shifted(x, x.sub(Cx::from_real(a)), a, p)
    }

    fn power_difference_shifted(x: Cx<T>, diff: Cx<T>, a: T, p: T) -> Cx<T> {
        let log_ratio = if diff.abs_val() < a.val() * 0.5 {
            let z = diff.scale(T::one() / a);
            Cx::new(
                (z.re * 2. + z.re * z.re + z.im * z.im).ln_1p() * 0.5,
                (z.im / (T::one() + z.re)).atan(),
            )
        } else {
            x.ln().sub(Cx::from_real(a.ln()))
        };
        let w = log_ratio.scale(p);
        if w.abs_val() < 0.05 {
            log_ratio.mul(w.neg().phi1()).scale(a.pow(p))
        } else {
            x.ln()
                .scale(p)
                .exp()
                .sub(Cx::from_real(a.pow(p)))
                .scale(T::one() / p)
        }
    }

    fn mean_difference(&self, x: T, a: T) -> T {
        Self::power_difference(Cx::from_real(x), a, self.y - 1.).re
    }

    fn centered_series(&self, u: Cx<T>) -> Cx<T> {
        // The terms from n=2 have ratio (n-Y) u / (n+1).
        let mut sum = Cx::one();
        for n in (2..=18).rev() {
            let ratio = (T::from_f64(n as f64) - self.y) / (n + 1) as f64;
            sum = Cx::one().add(u.mul(sum).scale(ratio));
        }
        sum
    }

    // With d = Y-1, evaluate [(r-z)^Y - r^Y + Y A^d z]/(Y d).
    // For r >= 1, A=r removes the mean. For r < 1 keep A=1 so a
    // potentially huge negative log mean never enters the pricing exponent.
    fn centered_leg(&self, r: T, z: Cx<T>) -> Cx<T> {
        let d = self.y - 1.;
        let anchor = r.max_val(T::one());
        if z.abs_val() <= 0.05 * r.val() {
            let u = Cx::new(z.re / r, z.im / r);
            let centered = z.mul(u).mul(self.centered_series(u)).scale(r.pow(d) * 0.5);
            return if r.val() < 1. {
                centered.add(z.scale(self.mean_difference(anchor, r)))
            } else {
                centered
            };
        }
        let x = Cx::from_real(r).sub(z);
        let linear = z.scale(anchor.pow(d));
        if self.y.val() < 0.75 {
            Self::power_difference(x, r, self.y)
                .add(linear)
                .scale(T::one() / d)
        } else {
            let mut value = x.mul(Self::power_difference(x, anchor, d)).add(linear);
            if r.val() < 1. {
                value = value.sub(Cx::from_real(r * self.mean_difference(r, anchor)));
            }
            value.scale(T::one() / self.y)
        }
    }

    fn exponent(&self, u: T, beta: T, centered: bool) -> (T, T) {
        let z = Cx::new(beta, u);
        let diffusion = crate::diffusion_exponent(self.sigma, z);
        if self.gaussian_diffusion_vol().is_some() {
            return (diffusion.re, diffusion.im);
        }
        // The raw jump powers exchange places under z -> M-G-z.
        let w = if !centered
            && (self.m.val() - self.g.val()).abs() <= self.g.val().min(self.m.val())
            && (self.m.val() - self.g.val() - beta.val()).abs() < beta.val().abs()
        {
            Cx::new(self.m - self.g - beta, -u)
        } else {
            z
        };
        // At high frequencies a sublinear power can be much smaller than its
        // linear correction. Combine the two raw powers first in that case.
        let use_raw = self.y.val() < 0.75 && w.abs_val() > 0.05 * self.g.val().max(self.m.val());
        let mut jumps = if use_raw {
            let leg = |r, z| Self::power_difference(Cx::from_real(r).sub(z), r, self.y);
            leg(self.m, w)
                .add(leg(self.g, w.neg()))
                .scale(T::one() / (self.y - 1.))
        } else {
            self.centered_leg(self.m, w)
                .add(self.centered_leg(self.g, w.neg()))
        };
        if centered == use_raw {
            let drift = self.mean_difference(self.g.max_val(T::one()), self.m);
            jumps = jumps.add(w.scale(if centered { -drift } else { drift }));
        }
        let scale = self.c * gamma_real(T::from_f64(2.) - self.y);
        let value = diffusion.add(jumps.scale(scale));
        (value.re, value.im)
    }

    // C * integral_0^eps z^(p-1) exp(-a*z) dz, p=2-Y in (0,2).
    fn small_jump_integral(&self, a: T, eps: T, factor: T) -> Result<T, crate::QlError> {
        let p = T::from_f64(2.0) - self.y;
        let x = a * eps;
        if !x.all_lanes_finite() {
            return Err(crate::QlError::InvalidArgument(
                "unrepresentable CGMY tempering scale",
            ));
        }
        if x.val() <= 40.0 {
            // Positive lower incomplete-gamma series; unlike exp(-a*z)
            // quadrature it resolves both Y->2 and the tempering boundary layer.
            let mut term = T::one();
            let mut sum = term;
            for n in 1..=256 {
                term *= x / (p + n as f64);
                sum += term;
                // Extra terms retain parameter jets even at tiny primal x.
                if n >= 8 && term.val() <= 1e-17 * sum.val() {
                    return Ok(factor * (-x).exp() * sum);
                }
            }
        } else {
            // Upper-gamma continued fraction, subtracted from the complete
            // integral. Retain the exponentially small cutoff derivatives.
            let fraction = |depth| {
                let mut tail = T::zero();
                for n in (1..=depth).rev() {
                    tail = (p - n as f64) * n as f64 / (x + (2 * n + 1) as f64 - p + tail);
                }
                T::one() / (x + 1.0 - p + tail)
            };
            let mut previous = fraction(16);
            for depth in [32, 64, 128, 256] {
                let next = fraction(depth);
                if (next.val() - previous.val()).abs() <= 2e-16 * next.val().abs() {
                    let full = self.c * (-p * a.ln()).exp() * gamma_real(p);
                    return Ok(full - factor * p * (-x).exp() * next);
                }
                previous = next;
            }
        }
        Err(crate::QlError::InvalidArgument(
            "CGMY small-jump integral did not converge",
        ))
    }
}

impl<T: Real> LevyModel<T> for CgmyProcess<T> {
    fn centered_increment(&self, u: T, eta: T, a: T, b: T, step: T) -> Option<(T, T)> {
        let z = Cx::new(eta, u);
        let diffusion = crate::diffusion_exponent(self.sigma, z).scale(step * (a + b));
        if self.gaussian_diffusion_vol().is_some() {
            return Some((diffusion.re, diffusion.im));
        }
        let p = self.y - 1.;
        // Average the centered derivative [(r-s*z)^p - r^p]/p over [a,b].
        // Integrate backwards from b to preserve tiny moment margins.
        let leg = |r, z: Cx<T>| {
            let shift = z.scale(-b);
            let x = Cx::from_real(r).add(shift);
            let h = z.scale(step).div(x);
            let slope = Self::power_difference_shifted(x, shift, r, p);
            let correction = if h.abs_val() <= 0.05 {
                h.mul(self.centered_series(h.neg())).scale(T::from_f64(0.5))
            } else {
                self.centered_leg(T::one(), h.neg()).div(h)
            };
            let xp = x.ln().scale(p).exp();
            slope.add(xp.mul(correction))
        };
        let jumps = leg(self.g, z.neg())
            .sub(leg(self.m, z))
            .scale(self.c * gamma_real(T::from_f64(2.) - self.y));
        let psi = z.scale(step).mul(jumps).add(diffusion);
        Some((psi.re, psi.im))
    }

    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        self.validate_martingale_domain()?;
        Ok(Some(
            beta.is_finite()
                && (self.gaussian_diffusion_vol().is_some()
                    || beta > -self.g.val() && beta < self.m.val()),
        ))
    }
    fn gaussian_diffusion_vol(&self) -> Option<T> {
        (self.c.val() == 0.0 && !self.c.has_nonzero_derivative_lanes()).then_some(self.sigma)
    }
    fn conditional_component(&self) -> Option<crate::LevyComponent<T>> {
        Some((*self).into())
    }
    fn martingale_compensator(&self) -> T {
        self.validate_martingale_domain()
            .expect("invalid CGMY martingale domain");
        -self.char_exponent_shifted(T::zero(), T::one()).0
    }
    fn char_exponent(&self, u: T) -> (T, T) {
        self.char_exponent_shifted(u, T::zero())
    }
    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        self.exponent(u, beta, false)
    }
    fn tilted_real_exponent(&self, u: T, beta: T) -> Option<T> {
        let tilted = Self {
            g: self.g + beta,
            m: self.m - beta,
            ..*self
        };
        Some(tilted.char_exponent(u).0)
    }
    fn centered_exponent(&self, u: T, beta: T) -> Option<(T, T)> {
        self.center_drift().then(|| self.exponent(u, beta, true))
    }
    fn cumulants(&self, r: T, q: T, t: T) -> (T, T, T) {
        self.validate_martingale_domain()
            .expect("invalid CGMY martingale domain");
        if let Some(sigma) = self.gaussian_diffusion_vol() {
            return crate::BlackScholesLevy { sigma }.cumulants(r, q, t);
        }
        let gy = gamma_real(T::from_f64(2.0) - self.y);
        let stock = self.exponent(T::zero(), T::one(), true).0;
        let residual_mean = if self.g.val() < 1. {
            self.c * gy * self.mean_difference(self.g, T::one())
        } else {
            T::zero()
        };
        let c1 = (r - q - stock + residual_mean) * t;
        let c2 = (self.sigma * self.sigma
            + self.c * gy * (self.m.pow(self.y - 2.0) + self.g.pow(self.y - 2.0)))
            * t;
        let c4 = (self.c
            * gy
            * (self.y - 2.0)
            * (self.y - 3.0)
            * (self.m.pow(self.y - 4.0) + self.g.pow(self.y - 4.0)))
            * t;
        (c1, c2, c4)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CgmyFractionalFftAndPideSpec<T: Real = f64> {
    pub process: CgmyProcess<T>,
    pub spot: T,
    pub strikes: Vec<T>,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub expiry: T,
    pub damping_alpha: f64,
    pub fourier_step_eta: f64,
    pub log_strike_step_lambda: f64,
    pub small_jump_cutoff_eps: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CgmyFractionalFftAndPideReport<T: Real = f64> {
    pub cumulant_c1: T,
    pub cumulant_c2: T,
    pub cumulant_c3: T,
    pub cumulant_c4: T,
    pub frft_call_prices: Vec<T>,
    pub cos_reference_call_prices: Vec<T>,
    pub max_frft_vs_cos_abs_error: T,
    pub exact_variance_swap_rate: T,
    /// Standardized moments use zero by convention at zero time/variance.
    pub return_skewness: T,
    pub return_excess_kurtosis: T,
    pub small_jump_diffusion_variance: T,
    pub pide_nonlocal_jump_generator_atm: T,
}
impl<T: Real> CgmyFractionalFftAndPideReport<T> {
    fn outputs(&self) -> impl Iterator<Item = T> + '_ {
        [
            self.cumulant_c1,
            self.cumulant_c2,
            self.cumulant_c3,
            self.cumulant_c4,
            self.max_frft_vs_cos_abs_error,
            self.exact_variance_swap_rate,
            self.return_skewness,
            self.return_excess_kurtosis,
            self.small_jump_diffusion_variance,
            self.pide_nonlocal_jump_generator_atm,
        ]
        .into_iter()
        .chain(self.frft_call_prices.iter().copied())
        .chain(self.cos_reference_call_prices.iter().copied())
    }
}
pub fn evaluate_cgmy_fractional_fft_and_pide<T: Real>(
    s: &CgmyFractionalFftAndPideSpec<T>,
) -> CgmyFractionalFftAndPideReport<T> {
    try_evaluate_cgmy_fractional_fft_and_pide(s).expect("invalid CGMY fractional FFT inputs")
}

/// Value-checked generic evaluator. For validation of stored derivative lanes
/// as well, use [`try_evaluate_cgmy_fractional_fft_and_pide_with_jets`].
pub fn try_evaluate_cgmy_fractional_fft_and_pide<T: Real>(
    s: &CgmyFractionalFftAndPideSpec<T>,
) -> Result<CgmyFractionalFftAndPideReport<T>, crate::QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        s.process.validate_martingale_domain()?;
        if !s.fourier_step_eta.is_finite()
            || s.fourier_step_eta <= 0.0
            || !s.log_strike_step_lambda.is_finite()
            || s.log_strike_step_lambda <= 0.0
            || !s.small_jump_cutoff_eps.all_lanes_finite()
            || s.small_jump_cutoff_eps.val() <= 0.0
            || s.small_jump_cutoff_eps.val() > 3.0
        {
            return Err(crate::QlError::InvalidArgument(
                "invalid CGMY spacings or jump cutoff",
            ));
        }
        let eta = s.fourier_step_eta;
        let lambda = s.log_strike_step_lambda;
        let target_n = (std::f64::consts::TAU / (eta * lambda)).max(256.0);
        if !target_n.is_finite() || target_n > 8192.0 {
            return Err(crate::QlError::InvalidArgument(
                "CGMY fractional FFT exceeds 8192 nodes",
            ));
        }
        let n = (target_n.ceil() as usize).next_power_of_two();
        let frft = crate::fft::try_carr_madan_on_grid(
            &s.process,
            s.spot,
            &s.strikes,
            s.risk_free_rate,
            s.dividend_yield,
            s.expiry,
            OptionType::Call,
            n,
            s.damping_alpha,
            eta,
            lambda,
            true,
        )?;
        let p = &s.process;
        let two_m_y = T::from_f64(2.0) - p.y;
        let gy = gamma_real(two_m_y);
        // Unit-time cumulants are the stationary rates, without dividing by T.
        let (kappa1, kappa2, kappa4) = p.cumulants(s.risk_free_rate, s.dividend_yield, T::one());
        let (c1, c2, c4) = (kappa1 * s.expiry, kappa2 * s.expiry, kappa4 * s.expiry);
        let kappa3 = p.c * two_m_y * gy * (p.m.pow(p.y - 3.0) - p.g.pow(p.y - 3.0));
        let c3 = s.expiry * kappa3;
        let cos = crate::try_cos_levy_price_strip(
            p,
            s.spot,
            &s.strikes,
            s.risk_free_rate,
            s.dividend_yield,
            s.expiry,
            OptionType::Call,
            256,
        )?;
        let max_err = frft
            .iter()
            .zip(cos.iter())
            .map(|(a, b)| (*a - *b).abs())
            .fold(T::zero(), |a, b| a.max_val(b));
        let eps = s.small_jump_cutoff_eps;
        let c_eps_factor = p.c * eps.pow(two_m_y) / two_m_y;
        // A positive jump intensity has strictly positive small-jump variance.
        // Finiteness alone does not detect loss of this quantity to underflow.
        if !c_eps_factor.all_lanes_finite() || (p.c.val() > 0.0 && c_eps_factor.val() == 0.0) {
            return Err(crate::QlError::InvalidArgument(
                "unrepresentable CGMY small-jump variance",
            ));
        }
        let sj = p.small_jump_integral(p.g, eps, c_eps_factor)?
            + p.small_jump_integral(p.m, eps, c_eps_factor)?;
        let atm = s.spot;
        // Compensated two-sided non-local PIDE jump generator on a smooth
        // Black--Scholes call profile.
        let k0 = s.strikes.first().copied().unwrap_or(atm);
        let sigma_eff = kappa2.max_val(T::from_f64(1e-10)).sqrt();
        let x0 = atm.ln();
        let profile = |x: T| {
            black_scholes_price(
                x.exp(),
                k0,
                sigma_eff,
                s.expiry,
                s.risk_free_rate,
                s.dividend_yield,
                true,
            )
        };
        let v0 = profile(x0);
        let std_dev = sigma_eff * s.expiry.sqrt();
        let mut taylor = [T::zero(); 5];
        let mut taylor_limit = 0.0;
        let vx = if s.expiry.val() > 0.0 {
            let d1 = ((atm / k0).ln()
                + (s.risk_free_rate - s.dividend_yield + sigma_eff * sigma_eff * 0.5) * s.expiry)
                / std_dev;
            taylor_limit = (0.01 * std_dev.val() / (1.0 + d1.val().abs())).min(1e-3);
            let discounted_spot = atm * (-s.dividend_yield * s.expiry).exp();
            // H = v_xx-v_x. For the log-price profile, the coefficient of z^n
            // is (v^(n)-v_x)/n!, not the nth spot derivative.
            let h0 = discounted_spot * d1.norm_pdf() / std_dev;
            let h = T::one() - d1 / std_dev;
            let inv_var = T::one() / (std_dev * std_dev);
            let derivatives = [
                h0,
                h0 * h,
                h0 * (h * h - inv_var),
                h0 * h * (h * h - inv_var * 3.0),
                h0 * (h * h * h * h - h * h * inv_var * 6.0 + inv_var * inv_var * 3.0),
            ];
            let mut sum = T::zero();
            for (i, factorial) in [2.0, 6.0, 24.0, 120.0, 720.0].into_iter().enumerate() {
                sum += derivatives[i];
                taylor[i] = sum / factorial;
            }
            discounted_spot * d1.norm_cdf()
        } else {
            atm * T::from_f64(if atm.val() > k0.val() {
                1.0
            } else if atm.val() < k0.val() {
                0.0
            } else {
                0.5
            })
        };
        let bracket_over_z2 = |z: T| {
            if z.val().abs() < taylor_limit {
                taylor.iter().rev().fold(T::zero(), |sum, &c| c + z * sum)
            } else {
                (profile(x0 + z) - v0 - (z.exp() - T::one()) * vx) / z / z
            }
        };
        // Power-transform each log-spaced panel. Factoring out z² before applying
        // the Levy density avoids both cancellation and z^(-1-Y) overflow.
        // The bounded exponent and log panels also resolve the Y -> 2 log limit.
        let power = two_m_y.max_val(T::from_f64(0.25));
        let log_eps = eps.ln();
        let log_span = T::from_f64(3.0_f64.ln()) - log_eps;
        let integrate = |panels: usize| {
            let step = log_span.val() / panels as f64;
            let mut total = T::zero();
            for panel in 0..panels {
                // Fixed interior endpoints cancel between panels. Moving only the
                // lower endpoint avoids cancelling O(1/eps) jets across the grid.
                let log_lo = if panel == 0 {
                    log_eps
                } else {
                    T::from_f64(log_eps.val() + step * panel as f64)
                };
                let log_hi = T::from_f64(if panel + 1 == panels {
                    3.0_f64.ln()
                } else {
                    log_eps.val() + step * (panel + 1) as f64
                });
                let ps = power * (log_hi - log_lo);
                let increment = (ps * 0.5).exp() * (ps * 0.5).sinh() * 2.0;
                for (&node, &weight) in GL8_NODES.iter().zip(&GL8_WEIGHTS) {
                    let log_relative = (T::one() + increment * ((node + 1.0) * 0.5)).ln() / power;
                    let z = (log_lo + log_relative).exp();
                    let jacobian = (two_m_y * log_lo + (two_m_y - power) * log_relative).exp()
                        * increment
                        / power;
                    total += p.c
                        * jacobian
                        * (0.5 * weight)
                        * ((-p.m * z).exp() * bracket_over_z2(z)
                            + (-p.g * z).exp() * bracket_over_z2(-z));
                }
            }
            total
        };
        let mut panels = (log_span.val() / std::f64::consts::LN_2).ceil().max(1.0) as usize;
        let mut non = integrate(panels);
        loop {
            panels *= 2;
            if panels > 4096 {
                return Err(crate::QlError::InvalidArgument(
                    "CGMY nonlocal quadrature did not converge",
                ));
            }
            let refined = integrate(panels);
            if (refined.val() - non.val()).abs() <= 1e-11 * (1.0 + refined.val().abs()) {
                non = refined;
                break;
            }
            non = refined;
        }
        let (skewness, excess_kurtosis) = if kappa2.val() > 0.0 && s.expiry.val() > 0.0 {
            (
                (kappa3 / kappa2) / kappa2.sqrt() / s.expiry.sqrt(),
                (kappa4 / kappa2) / kappa2 / s.expiry,
            )
        } else {
            (T::zero(), T::zero())
        };
        let report = CgmyFractionalFftAndPideReport {
            cumulant_c1: c1,
            cumulant_c2: c2,
            cumulant_c3: c3,
            cumulant_c4: c4,
            frft_call_prices: frft,
            cos_reference_call_prices: cos,
            max_frft_vs_cos_abs_error: max_err,
            exact_variance_swap_rate: kappa2,
            return_skewness: skewness,
            return_excess_kurtosis: excess_kurtosis,
            small_jump_diffusion_variance: sj,
            pide_nonlocal_jump_generator_atm: non,
        };
        if report.outputs().any(|x| !x.all_lanes_finite())
            || (p.c.val() > 0.0 && report.small_jump_diffusion_variance.val() == 0.0)
        {
            return Err(crate::QlError::InvalidArgument(
                "unrepresentable CGMY report",
            ));
        }
        Ok(report)
    })
}

/// Scalars supported by the checked CGMY coefficient API.
pub trait CgmyCheckedScalar: Real {
    fn coefficients_are_finite(self) -> bool {
        self.all_lanes_finite()
    }
    fn coefficients_are_zero(self) -> bool {
        self.val() == 0.0 && !self.has_nonzero_derivative_lanes()
    }
}
impl CgmyCheckedScalar for f64 {}
impl<const N: usize> CgmyCheckedScalar for ql_ad::Dual<N> {}
impl<const N: usize> CgmyCheckedScalar for ql_ad::Dual2<N> {}
impl CgmyCheckedScalar for ql_ad::TapeVar<f64> {}

/// Reject non-finite input/output derivative lanes, including cutoff curvature
/// overflow even when the scalar variance remains representable.
pub fn try_evaluate_cgmy_fractional_fft_and_pide_with_jets<T: CgmyCheckedScalar>(
    s: &CgmyFractionalFftAndPideSpec<T>,
) -> Result<CgmyFractionalFftAndPideReport<T>, crate::QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let p = &s.process;
        if [
            p.sigma,
            p.c,
            p.g,
            p.m,
            p.y,
            s.spot,
            s.risk_free_rate,
            s.dividend_yield,
            s.expiry,
            s.small_jump_cutoff_eps,
        ]
        .into_iter()
        .chain(s.strikes.iter().copied())
        .any(|x| !x.coefficients_are_finite())
        {
            return Err(crate::QlError::InvalidArgument(
                "non-finite CGMY input coefficients",
            ));
        }
        let report = try_evaluate_cgmy_fractional_fft_and_pide(s)?;
        if !p.c.coefficients_are_zero()
            && s.small_jump_cutoff_eps.val().powf(2.0 - p.y.val()) == 0.0
        {
            return Err(crate::QlError::InvalidArgument(
                "underflowed CGMY small-jump coefficients",
            ));
        }
        if report.outputs().any(|x| !x.coefficients_are_finite()) {
            return Err(crate::QlError::InvalidArgument(
                "non-finite CGMY output coefficients",
            ));
        }
        Ok(report)
    })
}
