//! Electricity and spike stochastic processes (QuantLib experimental processes):
//! - [`ExtendedOuParams`]: Extended Ornstein–Uhlenbeck log-factor process (`ExtendedOrnsteinUhlenbeckProcess`).
//! - [`ExtOuWithJumpsParams`]: Kluge (2006) Ornstein–Uhlenbeck + compound Poisson exponential spike model (`ExtOUWithJumpsProcess`).
//! - [`KlugeExtOuParams`]: Coupled electricity (`ExtOuWithJumps`) and natural gas (`ExtendedOu`) spark-spread process (`KlugeExtOUProcess`).
//! - [`GemanRoncoroniParams`]: Geman–Roncoroni (2006) threshold jump-sign reversion electricity spot model (`GemanRoncoroniProcess`).

use crate::CommodityError;
use ql_ad::ScaledJetCoeff;
use ql_math::ou_moments::{decay_ratio, log_ratio, mean_reverting_weights};

// Match the two-factor storage solver's 256 MiB path budget. Include row
// descriptors and the complete rectangular factor and spot buffers.
pub(super) fn check_power_workspace(bytes: usize) -> Result<(), CommodityError> {
    if bytes > 256 * 1024 * 1024 {
        Err(CommodityError::InvalidInput(
            "power model workspace exceeds 256 MiB".into(),
        ))
    } else {
        Ok(())
    }
}

pub(super) fn finite(value: f64) -> Result<f64, CommodityError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| CommodityError::InvalidInput("power model result is non-finite".into()))
}

fn positive_exp(log_price: f64) -> Result<f64, CommodityError> {
    let spot = finite(log_price.exp())?;
    if spot == 0. {
        return Err(CommodityError::InvalidInput("power price underflow".into()));
    }
    Ok(spot)
}

// Keep shot-noise cumulants in separate binary exponents until standardized.
// The variance may underflow while the deviation and both ratios still fit.
fn decay_time(speed: f64, t: f64, n: f64) -> ScaledJetCoeff {
    let x = speed * t * n;
    if x <= 1. {
        ScaledJetCoeff::from_f64(t) * decay_ratio(x)
    } else {
        ScaledJetCoeff::from_f64(-(-x).exp_m1()) / speed / n
    }
}

fn decay_time_scaled(rate: ScaledJetCoeff, t: f64) -> ScaledJetCoeff {
    let x = (rate * t).to_f64();
    if x <= 1. {
        ScaledJetCoeff::from_f64(t) * decay_ratio(x)
    } else {
        ScaledJetCoeff::from_f64(-(-x).exp_m1()) / rate
    }
}

fn deviation(v: ScaledJetCoeff) -> ScaledJetCoeff {
    let e = v.exp2.div_euclid(2);
    ScaledJetCoeff::from_f64(v.scale_exp2(-2 * e).to_f64().sqrt()).scale_exp2(e)
}

/// Deterministic SplitMix64 uniform generator in `(0, 1)` (strictly open interval).
#[inline]
pub(crate) fn next_u64_splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub(crate) fn next_open_uniform(state: &mut u64) -> f64 {
    let bits = next_u64_splitmix(state) >> 11;
    // The highest 53-bit midpoint rounds to one.
    ((bits as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)).min(1.0_f64.next_down())
}

#[inline]
pub(crate) fn next_standard_normal_pair(state: &mut u64) -> (f64, f64) {
    let u1 = next_open_uniform(state);
    let u2 = next_open_uniform(state);
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = std::f64::consts::TAU * u2;
    (r * theta.cos(), r * theta.sin())
}

/// Exact Poisson(`mean`) variate generator: Knuth sum-of-exponentials for `mean <= 30`,
/// Hormann (1993) PTRS transformed rejection for `mean > 30`.
pub(crate) fn sample_poisson(mean: f64, state: &mut u64) -> usize {
    if mean <= 0.0 {
        return 0;
    }
    if mean <= 30.0 {
        let mut sum_exp = 0.0;
        let mut count = 0usize;
        loop {
            sum_exp -= next_open_uniform(state).ln();
            if sum_exp > mean {
                return count;
            }
            count += 1;
        }
    }
    // Hormann (1993) Algorithm PTRS for large Poisson intensities.
    let smu = mean.sqrt();
    let b = 0.931 + 2.53 * smu;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = next_open_uniform(state) - 0.5;
        let v = next_open_uniform(state);
        let us = 0.5 - u.abs();
        let k_f = ((2.0 * a / us + b) * u + mean + 0.43).floor();
        if k_f < 0.0 {
            continue;
        }
        let k = k_f as usize;
        if us >= 0.07 && v <= v_r {
            return k;
        }
        if us < 0.013 && v > us {
            continue;
        }
        let ln_accept = (v * inv_alpha / (a / (us * us) + b)).ln();
        let ln_pmf = (k as f64) * mean.ln() - mean - ln_gamma_plus_one(k);
        if ln_accept <= ln_pmf {
            return k;
        }
    }
}

fn ln_gamma_plus_one(k: usize) -> f64 {
    if k <= 1 {
        return 0.0;
    }
    if k <= 20 {
        let mut prod = 1.0_f64;
        for j in 2..=k {
            prod *= j as f64;
        }
        return prod.ln();
    }
    let x = k as f64;
    let inv_x = 1.0 / x;
    let inv_x2 = inv_x * inv_x;
    (x + 0.5) * x.ln() - x
        + 0.5 * std::f64::consts::TAU.ln()
        + inv_x * (1.0 / 12.0 - inv_x2 * (1.0 / 360.0 - inv_x2 / 1260.0))
}

/// Quadrature rule for integrating the time-dependent mean-reversion level `b(t)` in
/// [`ExtendedOuParams`], matching QuantLib `ExtendedOrnsteinUhlenbeckProcess::Discretization`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExtendedOuDiscretization {
    #[default]
    MidPoint,
    Trapezoidal,
    GaussLobatto,
}

/// Extended Ornstein–Uhlenbeck factor process `dU_t = kappa * (b(t) - U_t) dt + sigma dW_t`,
/// with `b(t) = ou_level + ou_slope * t` and spot `G_t = exp(g(t) + U_t)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtendedOuParams {
    pub u0: f64,
    pub kappa: f64,
    pub sigma: f64,
    pub ou_level: f64,
    pub ou_slope: f64,
    pub discretization: ExtendedOuDiscretization,
}

impl ExtendedOuParams {
    pub fn new(u0: f64, kappa: f64, sigma: f64, ou_level: f64) -> Self {
        Self {
            u0,
            kappa,
            sigma,
            ou_level,
            ou_slope: 0.0,
            discretization: ExtendedOuDiscretization::MidPoint,
        }
    }

    pub fn validate(&self) -> Result<(), CommodityError> {
        if ![
            self.u0,
            self.kappa,
            self.sigma,
            self.ou_level,
            self.ou_slope,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CommodityError::InvalidInput(
                "ExtendedOuParams fields must be finite".into(),
            ));
        }
        if self.kappa < 0.0 {
            return Err(CommodityError::InvalidInput(
                "ExtendedOuParams kappa must be non-negative".into(),
            ));
        }
        if self.sigma < 0.0 {
            return Err(CommodityError::InvalidInput(
                "ExtendedOuParams sigma must be non-negative".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn level_at(&self, t: f64) -> f64 {
        self.ou_level + self.ou_slope * t
    }

    #[inline]
    pub fn drift(&self, t: f64, u: f64) -> f64 {
        self.kappa * (self.level_at(t) - u)
    }

    #[inline]
    pub fn diffusion(&self) -> f64 {
        self.sigma
    }

    #[inline]
    pub fn variance(&self, dt: f64) -> f64 {
        if dt <= 0.0 {
            return 0.0;
        }
        let v = self.sigma * self.sigma * dt * decay_ratio(2.0 * self.kappa * dt);
        if v.is_normal() || self.sigma == 0. {
            v
        } else {
            self.scaled_variance(dt).to_f64()
        }
    }

    fn scaled_variance(&self, dt: f64) -> ScaledJetCoeff {
        decay_time(self.kappa, dt, 2.) * self.sigma * self.sigma
    }

    #[inline]
    pub fn std_deviation(&self, dt: f64) -> f64 {
        let v = self.variance(dt);
        if v.is_normal() || self.sigma == 0. || dt <= 0. {
            v.sqrt()
        } else {
            deviation(self.scaled_variance(dt)).to_f64()
        }
    }

    /// Conditional expectation under the selected quadrature. Midpoint
    /// freezes a moving level, the other two rules integrate affine levels exactly.
    pub fn expectation(&self, t0: f64, u0: f64, dt: f64) -> f64 {
        if dt <= 0.0 || self.kappa == 0. {
            return u0;
        }
        let k = self.kappa * dt;
        let base = u0 * (-k).exp();
        let forcing = |level: f64| {
            let weighted = level * k;
            if weighted.is_finite() {
                weighted * decay_ratio(k)
            } else {
                level * -(-k).exp_m1()
            }
        };
        match self.discretization {
            ExtendedOuDiscretization::MidPoint => base + forcing(self.level_at(t0 + 0.5 * dt)),
            // For an affine level the exact convolution is available, even
            // when the exponential kernel is too narrow for fixed quadrature.
            ExtendedOuDiscretization::Trapezoidal | ExtendedOuDiscretization::GaussLobatto => {
                base + forcing(self.level_at(t0)) + self.ou_slope * dt * mean_reverting_weights(k).1
            }
        }
    }

    fn exact_mean(&self, t0: f64, u0: f64, dt: f64) -> f64 {
        Self {
            discretization: ExtendedOuDiscretization::Trapezoidal,
            ..*self
        }
        .expectation(t0, u0, dt)
    }

    #[inline]
    pub fn evolve_step(&self, t0: f64, u0: f64, dt: f64, z_normal: f64) -> f64 {
        self.expectation(t0, u0, dt) + self.std_deviation(dt) * z_normal
    }

    pub fn forward_price(&self, t: f64, shape_g_t: f64) -> Result<f64, CommodityError> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 || !shape_g_t.is_finite() {
            return Err(CommodityError::InvalidInput(
                "forward maturity t >= 0 and shape_g_t must be finite".into(),
            ));
        }
        positive_exp(shape_g_t + self.exact_mean(0.0, self.u0, t) + 0.5 * self.variance(t))
    }

    pub fn calibrate_shape(&self, t: f64, market_forward: f64) -> Result<f64, CommodityError> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 || !market_forward.is_finite() || market_forward <= 0.0 {
            return Err(CommodityError::InvalidInput(
                "market_forward must be strictly positive and t >= 0 finite".into(),
            ));
        }
        finite(market_forward.ln() - self.exact_mean(0.0, self.u0, t) - 0.5 * self.variance(t))
    }
}

const SHOT_QUAD_ORDER: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct SpikeLaw {
    b: f64,
    lambda: f64,
    rate: f64,
}

impl SpikeLaw {
    pub(super) fn new(p: &ExtOuWithJumpsParams, t: f64) -> Self {
        Self {
            b: p.beta * t,
            lambda: p.jump_intensity * t,
            rate: p.eta,
        }
    }

    pub(super) fn tilt_by_power(&mut self, log_moment: f64) {
        self.b += (-(-self.b).exp_m1() / (self.rate - 1.)).ln_1p();
        self.lambda += log_moment;
        self.rate -= 1.;
    }

    /// Evaluates `x * f(x)` for the scaled shot-noise density `f(x)` on `x > 0`.
    fn density(self, x: f64) -> Result<f64, CommodityError> {
        if x == 0. || self.lambda == 0. {
            return Ok(0.);
        }
        if self.b == 0. {
            // Poisson mixture of Erlang densities. Combine the two
            // exponentials before evaluating the scaled Bessel function.
            let (u, v) = (self.lambda.sqrt(), x.sqrt());
            return finite(
                u * v
                    * ql_math::modified_bessel_i_exp_weighted(1., 2. * u * v)
                    * (-(u - v).powi(2)).exp(),
            );
        }
        let a = self.lambda / self.b;
        let r = self.b.exp_m1();
        let z = x * r;
        // The negative-binomial Erlang mixture is proportional to
        // M(1+a,2,z). Use its algebraic expansion after extracting exp(z).
        let large = z > 64. + a;
        let m = self.lambda * (r / self.b);
        let mut log = if large {
            let p = -(-self.b).exp_m1();
            a * (p.ln() + x.ln()) - ql_math::lgamma_f64(a) - x
        } else {
            (m * x).ln() - self.lambda - x - z
        };
        let mut term = 1.;
        let mut sum = 1.;
        for j in 1..=65_536 {
            let k = j as f64;
            term *= if large {
                ((k - a) / z) * (k - 1. - a) / k
            } else {
                x * (m + k * r) / (k * (k + 1.))
            };
            sum += term;
            if term.abs() <= f64::EPSILON * sum.abs() {
                return finite(sum * log.exp());
            }
            if sum > 1e150 {
                sum *= 1e-150;
                term *= 1e-150;
                log += 150. * std::f64::consts::LN_10;
            }
        }
        Err(CommodityError::InvalidInput(
            "power spike density series did not converge".into(),
        ))
    }

    // Split around the exercise threshold in log-price units.
    pub(super) fn average<T: ql_ad::Real>(
        self,
        mut payoff: impl FnMut(f64) -> Result<T, CommodityError>,
        threshold: f64,
        width: f64,
    ) -> Result<T, CommodityError> {
        if self.lambda == 0. {
            return payoff(0.);
        }
        let threshold = threshold * self.rate;
        let width = width * self.rate;
        let center = (self.lambda * ql_math::ou_moments::decay_ratio(self.b)).sqrt();
        if !self.b.is_finite() || !center.is_finite() || center + 8. >= 2_f64.powi(53) {
            return Err(CommodityError::InvalidInput(
                "power spike integration range is not representable".into(),
            ));
        }
        let lo = (center - 8.).max(0.);
        let hi = center + 8.;
        let mid = if self.b > 3. { 1. } else { 0. };
        let mut mass = 0.;
        let mut value = T::zero();
        let rule = ql_math::quadrature::gauss_legendre(SHOT_QUAD_ORDER);
        let mut integrate =
            |left: f64, right: f64, maxlen: f64, log: bool| -> Result<(), CommodityError> {
                let edges = [-10., -3., -1., 0., 1., 3., 10.].map(|n| {
                    let v = threshold + width * n;
                    if log { v.ln() } else { v.sqrt() }
                });
                let mut a = left;
                while a < right {
                    let mut end = right.min(a + maxlen);
                    if end <= a {
                        return Err(CommodityError::InvalidInput(
                            "power spike quadrature step is not representable".into(),
                        ));
                    }
                    for cut in edges {
                        if cut > a && cut < end {
                            end = cut;
                        }
                    }
                    let h = (end - a) * 0.5;
                    for (&q, &w) in rule.nodes().iter().zip(rule.weights()) {
                        let u = a + h * (1. + q);
                        let x = if log { u.exp() } else { u * u };
                        let weight =
                            finite(h * w * self.density(x)? * if log { 1. } else { 2. / u })?;
                        if weight > 0. {
                            mass += weight;
                            value += payoff(x / self.rate)? * weight;
                        }
                    }
                    a = end;
                }
                Ok(())
            };
        if width == 0. && self.b <= 3. && threshold > 0. {
            // A deterministic leg can exercise wholly outside the central
            // window. Include its boundary even for a subnormal premium.
            let cut = threshold.sqrt();
            if cut < center {
                integrate((cut - 8.).max(0.), lo.min(cut), 0.25, false)?;
            } else if cut < center + 28. {
                integrate(hi.max(cut), cut + 8., 0.25, false)?;
            }
        }
        if mid > 0. && lo < mid {
            let lo_log = if lo > 0. {
                (lo * lo).ln()
            } else {
                f64::NEG_INFINITY
            };
            integrate((self.rate.min(1.).ln() - 36.).max(lo_log), 0., 2., true)?;
        }
        integrate(lo.max(mid), hi, 1., false)?;
        let atom = (-self.lambda).exp();
        let continuous = -(-self.lambda).exp_m1();
        if self.b <= 3. || lo > 0. {
            // This range includes the continuous mass to quadrature accuracy.
            // Numerical integration loss must never turn into a no-jump atom.
            if (mass - continuous).abs() > 1e-8 * continuous {
                return Err(CommodityError::InvalidInput(
                    "power spike integration failed to recover jump probability".into(),
                ));
            }
            if mass > 0. {
                value = value * (continuous / mass);
            }
            return Ok(value + payoff(0.)? * atom);
        }
        // With fast decay, unresolved shots below exp(-36) have the
        // same floating-point payoff as the atom.
        let rest = (1. - mass).max(atom);
        Ok((value + payoff(0.)? * rest) / (mass + rest))
    }
}

/// Exact analytical moments and cumulants of `ln S_T = f(T) + X_T + Y_T` under [`ExtOuWithJumpsParams`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtOuLogMoments {
    pub mean: f64,
    pub variance: f64,
    pub std_dev: f64,
    pub skewness: f64,
    pub excess_kurtosis: f64,
    pub cumulants: [f64; 4],
}

/// Kluge (2006) / Hambly–Howison–Kluge (2009) extended Ornstein–Uhlenbeck + exponential spike
/// electricity spot process (`QuantLib::ExtOUWithJumpsProcess`):
///
/// `ln S_t = f(t) + X_t + Y_t`,
/// `dX_t = alpha * (ou_level - X_t) dt + sigma dW_t`,
/// `dY_t = -beta * Y_{t-} dt + J_t dN_t`, `J_t ~ Exp(eta)`, `N_t ~ Poisson(jump_intensity)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtOuWithJumpsParams {
    pub x0: f64,
    pub y0: f64,
    pub alpha: f64,
    pub sigma: f64,
    pub ou_level: f64,
    pub beta: f64,
    pub jump_intensity: f64,
    pub eta: f64,
}

impl ExtOuWithJumpsParams {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x0: f64,
        y0: f64,
        alpha: f64,
        sigma: f64,
        ou_level: f64,
        beta: f64,
        jump_intensity: f64,
        eta: f64,
    ) -> Self {
        Self {
            x0,
            y0,
            alpha,
            sigma,
            ou_level,
            beta,
            jump_intensity,
            eta,
        }
    }

    pub fn validate(&self) -> Result<(), CommodityError> {
        if ![
            self.x0,
            self.y0,
            self.alpha,
            self.sigma,
            self.ou_level,
            self.beta,
            self.jump_intensity,
            self.eta,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CommodityError::InvalidInput(
                "ExtOuWithJumpsParams fields must be finite".into(),
            ));
        }
        if self.alpha < 0.0 || self.sigma < 0.0 || self.beta < 0.0 || self.jump_intensity < 0.0 {
            return Err(CommodityError::InvalidInput(
                "ExtOuWithJumpsParams alpha, sigma, beta, and jump_intensity must be >= 0".into(),
            ));
        }
        if self.eta <= 0.0 {
            return Err(CommodityError::InvalidInput(
                "ExtOuWithJumpsParams eta must be strictly positive".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn ou_params(&self) -> ExtendedOuParams {
        ExtendedOuParams::new(self.x0, self.alpha, self.sigma, self.ou_level)
    }

    /// Log of the compound-Poisson shot-noise Laplace factor `E[exp(u * (Y_T - exp(-beta*T)*Y_0))]`
    /// for `u < eta`:
    /// `(lambda / beta) * ln((eta - u * exp(-beta * T)) / (eta - u))`, with smooth `beta -> 0` limit.
    pub fn spike_laplace_log(&self, u: f64, t: f64) -> Result<f64, CommodityError> {
        self.validate()?;
        if !u.is_finite() || !t.is_finite() || t < 0.0 {
            return Err(CommodityError::InvalidInput(
                "Laplace argument u and horizon t >= 0 must be finite".into(),
            ));
        }
        if self.jump_intensity == 0.0 || t == 0.0 || u == 0.0 {
            return Ok(0.0);
        }
        if u >= self.eta {
            return Err(CommodityError::InvalidInput(format!(
                "spike exponential moment requires eta ({}) > u ({})",
                self.eta, u
            )));
        }
        let q = if u < -self.eta {
            -1. / (1. - self.eta / u)
        } else {
            u / (self.eta - u)
        };
        let bt = self.beta * t;
        let z = -(-bt).exp_m1() * q;
        if z < -0.5 {
            // Recover log(eta+|u|exp(-bt)) without subtracting nearly equal
            // unit terms when the negative Laplace argument is very large.
            let log_add = |x: f64, y: f64| x.max(y) + (-(x - y).abs()).exp().ln_1p();
            let a = self.eta.ln();
            let b = (-u).ln();
            finite(self.jump_intensity / self.beta * (log_add(a, b - bt) - log_add(a, b)))
        } else if bt > 1. {
            finite(self.jump_intensity / self.beta * z.ln_1p())
        } else {
            finite(self.jump_intensity * t * q * decay_ratio(bt) * log_ratio(z))
        }
    }

    /// Exact spike Laplace factor `((eta - exp(-beta * T)) / (eta - 1))^(lambda / beta)`.
    pub fn spike_laplace_factor(&self, t: f64) -> Result<f64, CommodityError> {
        positive_exp(self.spike_laplace_log(1.0, t)?)
    }

    /// Exact analytical forward price:
    /// `F(0, T) = exp(f(T) + exp(-alpha*T)*X_0 + (1 - exp(-alpha*T))*ou_level + exp(-beta*T)*Y_0`
    /// `          + sigma^2/(4*alpha)*(1 - exp(-2*alpha*T))) * ((eta - exp(-beta*T))/(eta - 1))^(lambda/beta)`.
    pub fn forward_price(&self, t: f64, shape_f_t: f64) -> Result<f64, CommodityError> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 || !shape_f_t.is_finite() {
            return Err(CommodityError::InvalidInput(
                "forward maturity t >= 0 and shape_f_t must be finite".into(),
            ));
        }
        let ou = self.ou_params();
        let mean_x = ou.expectation(0.0, self.x0, t);
        let half_var_x = 0.5 * ou.variance(t);
        let y_det = (-self.beta * t).exp() * self.y0;
        let spike_log = self.spike_laplace_log(1.0, t)?;
        positive_exp(shape_f_t + mean_x + y_det + half_var_x + spike_log)
    }

    /// Solves for the deterministic seasonal log-shape `f(T)` matching `market_forward = F(0, T)`.
    pub fn calibrate_shape(&self, t: f64, market_forward: f64) -> Result<f64, CommodityError> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 || !market_forward.is_finite() || market_forward <= 0.0 {
            return Err(CommodityError::InvalidInput(
                "market_forward must be > 0 and t >= 0 finite".into(),
            ));
        }
        let ou = self.ou_params();
        let mean_x = ou.expectation(0.0, self.x0, t);
        let half_var_x = 0.5 * ou.variance(t);
        let y_det = (-self.beta * t).exp() * self.y0;
        let spike_log = self.spike_laplace_log(1.0, t)?;
        finite(market_forward.ln() - mean_x - y_det - half_var_x - spike_log)
    }

    /// Exact analytical cumulants and standardized moments of `ln S_T = f(T) + X_T + Y_T`.
    pub fn log_spot_moments(
        &self,
        t: f64,
        shape_f_t: f64,
    ) -> Result<ExtOuLogMoments, CommodityError> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 || !shape_f_t.is_finite() {
            return Err(CommodityError::InvalidInput(
                "horizon t >= 0 and shape_f_t must be finite".into(),
            ));
        }
        let ou = self.ou_params();
        // For exponential jumps, cumulant n of shot noise is
        // lambda * n! * integral_0^t exp(-n beta s) ds / eta^n.
        let mass = |n: f64| decay_time(self.beta, t, n) * self.jump_intensity;
        let eta = self.eta;
        let k1 = shape_f_t
            + ou.expectation(0., self.x0, t)
            + (-self.beta * t).exp() * self.y0
            + (mass(1.) / eta).to_f64();
        let k2 = ou.scaled_variance(t) + mass(2.) * 2. / eta / eta;
        let k3 = mass(3.) * 6. / eta / eta / eta;
        let k4 = mass(4.) * 24. / eta / eta / eta / eta;
        let sd = deviation(k2);
        let (skewness, excess_kurtosis) = if k2.is_zero() {
            (0., 0.)
        } else {
            ((k3 / k2 / sd).to_f64(), (k4 / k2 / k2).to_f64())
        };
        let [k2, k3, k4, std_dev] = [k2, k3, k4, sd].map(ScaledJetCoeff::to_f64);
        if [k1, k2, k3, k4, std_dev, skewness, excess_kurtosis]
            .iter()
            .any(|x| !x.is_finite())
        {
            return Err(CommodityError::InvalidInput(
                "non-finite log-spot moment".into(),
            ));
        }
        Ok(ExtOuLogMoments {
            mean: k1,
            variance: k2,
            std_dev,
            skewness,
            excess_kurtosis,
            cumulants: [k1, k2, k3, k4],
        })
    }

    /// Exact characteristic function `(Re, Im)` of `ln S_T = f(T) + X_T + Y_T` at frequency `omega`:
    /// `phi(omega) = E[exp(i * omega * ln S_T)]`.
    pub fn characteristic_function_log_spot(
        &self,
        omega: f64,
        t: f64,
        shape_f_t: f64,
    ) -> Result<(f64, f64), CommodityError> {
        self.validate()?;
        if !omega.is_finite() || !t.is_finite() || t < 0.0 || !shape_f_t.is_finite() {
            return Err(CommodityError::InvalidInput(
                "omega, t >= 0, and shape_f_t must be finite".into(),
            ));
        }
        let ou = self.ou_params();
        let det_loc =
            shape_f_t + ou.expectation(0.0, self.x0, t) + (-self.beta * t).exp() * self.y0;
        let scaled_freq = omega * ou.std_deviation(t);
        let mut log_re = -0.5 * scaled_freq * scaled_freq;
        let mut log_im = omega * det_loc;

        if self.jump_intensity > 0.0 && t > 0.0 && omega != 0.0 {
            // (eta - i * omega * exp(-beta*t)) / (eta - i * omega) = 1 + z
            // where Re(1 + z) = (eta^2 + omega^2 * exp(-beta*t)) / (eta^2 + omega^2) > 0 strictly.
            let scale = self.eta.max(omega.abs());
            let (eta, freq) = (self.eta / scale, omega / scale);
            let denom = eta * eta + freq * freq;
            let bt = self.beta * t;
            let d = decay_ratio(bt);
            if bt <= 1e-6 {
                // Smooth small-(beta*t) expansion: (1/beta)*ln(1 + bt * w) where w = i*omega*d/(eta - i*omega)
                let w_re = -freq * freq * d / denom;
                let w_im = freq * eta * d / denom;
                // ln(1 + bt * w) / bt = w - 0.5 * bt * w^2 + (1/3) * bt^2 * w^3
                let w2_re = w_re * w_re - w_im * w_im;
                let w2_im = 2.0 * w_re * w_im;
                let w3_re = w2_re * w_re - w2_im * w_im;
                let w3_im = w2_re * w_im + w2_im * w_re;
                let ratio_re = w_re - 0.5 * bt * w2_re + (bt * bt / 3.0) * w3_re;
                let ratio_im = w_im - 0.5 * bt * w2_im + (bt * bt / 3.0) * w3_im;
                log_re += self.jump_intensity * t * ratio_re;
                log_im += self.jump_intensity * t * ratio_im;
            } else {
                let one_minus_ebt = -(-bt).exp_m1();
                let e = (-bt).exp();
                let delta = freq * freq * (-2. * bt).exp_m1() / denom;
                let ln_mod = if delta < -0.5 {
                    eta.hypot(freq * e).ln() - 0.5 * denom.ln()
                } else {
                    0.5 * delta.ln_1p()
                };
                let arg = (freq * eta * one_minus_ebt).atan2(eta * eta + freq * freq * e);
                let scale = self.jump_intensity / self.beta;
                log_re += scale * ln_mod;
                log_im += scale * arg;
            }
        }

        let mag = log_re.exp();
        if mag == 0. {
            return Ok((0., 0.));
        }
        Ok((finite(mag * log_im.cos())?, finite(mag * log_im.sin())?))
    }

    /// Exact transition step for `[X_t, Y_t]` over `[t0, t0 + dt]` with zero discretization bias:
    /// Gaussian exact OU transition for `X`, and exact compound-Poisson shot-noise transition for `Y`.
    pub fn simulate_exact_step(
        &self,
        t0: f64,
        state: [f64; 2],
        dt: f64,
        rng_state: &mut u64,
    ) -> Result<[f64; 2], CommodityError> {
        self.validate()?;
        if !t0.is_finite()
            || !dt.is_finite()
            || dt < 0.0
            || !state[0].is_finite()
            || !state[1].is_finite()
        {
            return Err(CommodityError::InvalidInput(
                "simulate_exact_step requires finite t0, state, and dt >= 0".into(),
            ));
        }
        if dt == 0.0 {
            return Ok(state);
        }
        let (z, _) = next_standard_normal_pair(rng_state);
        self.step_with_normal(t0, state, dt, z, rng_state)
    }

    fn step_with_normal(
        &self,
        t0: f64,
        state: [f64; 2],
        dt: f64,
        z: f64,
        rng_state: &mut u64,
    ) -> Result<[f64; 2], CommodityError> {
        let x_next = finite(self.ou_params().evolve_step(t0, state[0], dt, z))?;
        let mut y_next = state[1] * (-self.beta * dt).exp();
        let intensity = self.jump_intensity * dt;
        if intensity > 8_388_608. {
            return Err(CommodityError::InvalidInput(
                "more than 2^23 expected jumps in one step".into(),
            ));
        }
        let n_jumps = sample_poisson(intensity, rng_state);
        for _ in 0..n_jumps {
            let u_offset = next_open_uniform(rng_state);
            let u_size = next_open_uniform(rng_state);
            let jump_size = -u_size.ln() / self.eta;
            y_next += (-self.beta * dt * u_offset).exp() * jump_size;
        }
        Ok([x_next, finite(y_next)?])
    }

    /// Simulates `n_paths` exact draws `[X_T, Y_T, S_T]` at horizon `maturity`.
    pub fn simulate_terminal(
        &self,
        maturity: f64,
        shape_f_t: f64,
        n_paths: usize,
        seed: u64,
    ) -> Result<Vec<[f64; 3]>, CommodityError> {
        self.validate()?;
        if !maturity.is_finite() || maturity < 0.0 || !shape_f_t.is_finite() || n_paths == 0 {
            return Err(CommodityError::InvalidInput(
                "simulate_terminal requires maturity >= 0, finite shape_f_t, and n_paths > 0"
                    .into(),
            ));
        }
        let mut rng_state = seed ^ 0xA5A5_5A5A_F0F0_0F0F;
        check_power_workspace(n_paths.saturating_mul(size_of::<[f64; 3]>()))?;
        let mut out = Vec::with_capacity(n_paths);
        for _ in 0..n_paths {
            let [x, y] =
                self.simulate_exact_step(0.0, [self.x0, self.y0], maturity, &mut rng_state)?;
            let spot = positive_exp(shape_f_t + x + y)?;
            out.push([x, y, spot]);
        }
        Ok(out)
    }

    /// Simulates a single exact path `[X_t, Y_t, S_t]` across strictly increasing `times >= 0`.
    pub fn simulate_path(
        &self,
        times: &[f64],
        shapes: Option<&[f64]>,
        seed: u64,
    ) -> Result<Vec<[f64; 3]>, CommodityError> {
        self.validate()?;
        if times.is_empty()
            || times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || times.windows(2).any(|w| w[1] < w[0])
        {
            return Err(CommodityError::InvalidInput(
                "simulate_path requires non-empty sorted non-negative times".into(),
            ));
        }
        if let Some(sh) = shapes
            && (sh.len() != times.len() || sh.iter().any(|s| !s.is_finite()))
        {
            return Err(CommodityError::InvalidInput(
                "shapes length must match times and contain finite values".into(),
            ));
        }
        let mut rng_state = seed ^ 0x517C_C1B7_2722_0A95;
        let mut state = [self.x0, self.y0];
        let mut prev_t = 0.0;
        let mut path = Vec::with_capacity(times.len());
        for (idx, &t) in times.iter().enumerate() {
            let dt = t - prev_t;
            state = self.simulate_exact_step(prev_t, state, dt, &mut rng_state)?;
            let f_t = shapes.map_or(0.0, |s| s[idx]);
            path.push([state[0], state[1], positive_exp(f_t + state[0] + state[1])?]);
            prev_t = t;
        }
        Ok(path)
    }
}

/// Simulated paths of the coupled Kluge power + extended-OU gas model.
#[derive(Clone, Debug, PartialEq)]
pub struct KlugeSimulatedPaths {
    pub times: Vec<f64>,
    /// Per-path sequence of `[X_t, Y_t, U_t]`.
    pub factor_paths: Vec<Vec<[f64; 3]>>,
    /// Per-path sequence of `[power_spot_t, gas_spot_t]`.
    pub spot_paths: Vec<Vec<[f64; 2]>>,
}

/// Coupled 2-commodity electricity (`ExtOuWithJumpsParams`) and natural gas (`ExtendedOuParams`)
/// model (`QuantLib::KlugeExtOUProcess`) with instantaneous Brownian correlation `rho`:
///
/// `P_t = exp(p(t) + X_t + Y_t)`, `G_t = exp(g(t) + U_t)`, `corr(dW_t^x, dW_t^u) = rho`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KlugeExtOuParams {
    pub power: ExtOuWithJumpsParams,
    pub gas: ExtendedOuParams,
    pub rho: f64,
}

impl KlugeExtOuParams {
    pub fn new(power: ExtOuWithJumpsParams, gas: ExtendedOuParams, rho: f64) -> Self {
        Self { power, gas, rho }
    }

    pub fn validate(&self) -> Result<(), CommodityError> {
        self.power.validate()?;
        self.gas.validate()?;
        if !self.rho.is_finite() || !(-1.0..=1.0).contains(&self.rho) {
            return Err(CommodityError::InvalidInput(
                "KlugeExtOuParams correlation rho must be in [-1, 1]".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn initial_values(&self) -> [f64; 3] {
        [self.power.x0, self.power.y0, self.gas.u0]
    }

    /// Exact conditional covariance `Cov(X_{t+dt}, U_{t+dt} | X_t, U_t)`.
    #[inline]
    pub fn covariance_xu(&self, dt: f64) -> f64 {
        if dt <= 0.0 || self.rho == 0.0 || self.power.sigma == 0.0 || self.gas.sigma == 0.0 {
            return 0.0;
        }
        let arg = (self.power.alpha + self.gas.kappa) * dt;
        let power = self.rho * self.power.sigma;
        let joint = power * self.gas.sigma;
        let v = joint * dt * decay_ratio(arg);
        if power.is_normal() && joint.is_normal() && v.is_normal() && arg.is_finite() {
            v
        } else {
            let sum_rate = ScaledJetCoeff::from_f64(self.power.alpha)
                + ScaledJetCoeff::from_f64(self.gas.kappa);
            (decay_time_scaled(sum_rate, dt) * self.rho * self.power.sigma * self.gas.sigma)
                .to_f64()
        }
    }

    /// Exact discrete-step correlation between `X_{t+dt}` and `U_{t+dt}` for arbitrary `dt >= 0`.
    #[inline]
    pub fn effective_step_correlation(&self, dt: f64) -> f64 {
        if dt <= 0.0
            || self.rho == 0.0
            || self.power.sigma == 0.0
            || self.gas.sigma == 0.0
            || self.power.alpha == self.gas.kappa
        {
            return self.rho;
        }
        let sum_arg = (self.power.alpha + self.gas.kappa) * dt;
        let x_arg = 2.0 * self.power.alpha * dt;
        let u_arg = 2.0 * self.gas.kappa * dt;
        let numerator = self.rho * decay_ratio(sum_arg);
        let d_x = decay_ratio(x_arg);
        let d_u = decay_ratio(u_arg);
        let prod = d_x * d_u;
        if sum_arg.is_finite()
            && x_arg.is_finite()
            && u_arg.is_finite()
            && prod.is_normal()
            && numerator.is_normal()
        {
            (numerator / prod.sqrt()).clamp(-1.0, 1.0)
        } else {
            let sum_rate = ScaledJetCoeff::from_f64(self.power.alpha)
                + ScaledJetCoeff::from_f64(self.gas.kappa);
            let t_sum = decay_time_scaled(sum_rate, dt);
            let t_x = decay_time(self.power.alpha, dt, 2.0);
            let t_u = decay_time(self.gas.kappa, dt, 2.0);
            let denom = deviation(t_x * t_u);
            if denom.is_zero() {
                self.rho
            } else {
                ((t_sum * self.rho) / denom).to_f64().clamp(-1.0, 1.0)
            }
        }
    }

    /// Calibrates `(power_shapes, gas_shapes)` at `times` to match `(power_forwards, gas_forwards)`.
    pub fn calibrate_shapes(
        &self,
        times: &[f64],
        power_forwards: &[f64],
        gas_forwards: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), CommodityError> {
        self.validate()?;
        if times.is_empty()
            || times.len() != power_forwards.len()
            || times.len() != gas_forwards.len()
        {
            return Err(CommodityError::InvalidInput(
                "times, power_forwards, and gas_forwards must be non-empty and equal length".into(),
            ));
        }
        let mut p_shapes = Vec::with_capacity(times.len());
        let mut g_shapes = Vec::with_capacity(times.len());
        for i in 0..times.len() {
            p_shapes.push(self.power.calibrate_shape(times[i], power_forwards[i])?);
            g_shapes.push(self.gas.calibrate_shape(times[i], gas_forwards[i])?);
        }
        Ok((p_shapes, g_shapes))
    }

    /// Exact joint transition of `[X_t, Y_t, U_t]` over `[t0, t0 + dt]`.
    pub fn simulate_exact_step(
        &self,
        t0: f64,
        state: [f64; 3],
        dt: f64,
        rng_state: &mut u64,
    ) -> Result<[f64; 3], CommodityError> {
        self.validate()?;
        if !t0.is_finite() || !dt.is_finite() || dt < 0.0 || state.iter().any(|v| !v.is_finite()) {
            return Err(CommodityError::InvalidInput(
                "KlugeExtOuParams::simulate_exact_step requires finite inputs and dt >= 0".into(),
            ));
        }
        if dt == 0.0 {
            return Ok(state);
        }
        let (z1, z2) = next_standard_normal_pair(rng_state);
        let rho_dt = self.effective_step_correlation(dt);
        let z_u = rho_dt * z1 + ((1.0 - rho_dt) * (1.0 + rho_dt)).max(0.0).sqrt() * z2;

        let [x_next, y_next] =
            self.power
                .step_with_normal(t0, [state[0], state[1]], dt, z1, rng_state)?;
        let u_next = self.gas.exact_mean(t0, state[2], dt) + self.gas.std_deviation(dt) * z_u;
        Ok([x_next, y_next, finite(u_next)?])
    }

    /// Simulates `n_paths` coupled factor and spot paths along sorted `times >= 0`.
    pub fn simulate_paths(
        &self,
        times: &[f64],
        power_shapes: &[f64],
        gas_shapes: &[f64],
        n_paths: usize,
        seed: u64,
    ) -> Result<KlugeSimulatedPaths, CommodityError> {
        self.validate()?;
        if times.is_empty()
            || times.len() != power_shapes.len()
            || times.len() != gas_shapes.len()
            || n_paths == 0
            || times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || times.windows(2).any(|w| w[1] < w[0])
            || power_shapes.iter().any(|s| !s.is_finite())
            || gas_shapes.iter().any(|s| !s.is_finite())
        {
            return Err(CommodityError::InvalidInput(
                "KlugeExtOuParams::simulate_paths requires valid sorted times, matching finite shapes, and n_paths > 0".into(),
            ));
        }
        let row = times
            .len()
            .saturating_mul(size_of::<[f64; 5]>())
            .saturating_add(2 * size_of::<Vec<f64>>());
        check_power_workspace(n_paths.saturating_mul(row))?;
        let mut rng_state = seed ^ 0xD1B5_4A32_D192_ED03;
        let mut factor_paths = Vec::with_capacity(n_paths);
        let mut spot_paths = Vec::with_capacity(n_paths);
        for _ in 0..n_paths {
            let mut st = self.initial_values();
            let mut prev_t = 0.0;
            let mut f_path = Vec::with_capacity(times.len());
            let mut s_path = Vec::with_capacity(times.len());
            for (idx, &t) in times.iter().enumerate() {
                st = self.simulate_exact_step(prev_t, st, t - prev_t, &mut rng_state)?;
                f_path.push(st);
                let p_spot = positive_exp(power_shapes[idx] + st[0] + st[1])?;
                let g_spot = positive_exp(gas_shapes[idx] + st[2])?;
                s_path.push([p_spot, g_spot]);
                prev_t = t;
            }
            factor_paths.push(f_path);
            spot_paths.push(s_path);
        }
        Ok(KlugeSimulatedPaths {
            times: times.to_vec(),
            factor_paths,
            spot_paths,
        })
    }
}

/// Geman–Roncoroni (2006) threshold-dependent jump-sign reversion electricity log-spot process
/// (`QuantLib::GemanRoncoroniProcess`):
///
/// - Seasonal log-price shape:
///   `E(t) = alpha + beta * t + gamma * cos(eps + 2*pi*t) + delta * cos(zeta + 4*pi*t)`.
/// - Below or at threshold `E(t) + delta_threshold`: upward truncated-exponential spikes `+J`
///   with seasonal intensity `lambda(t) = theta2 * (2 / (1 + |sin(pi*(t - tau)/k)|) - 1)`.
/// - Strictly above threshold `E(t) + delta_threshold`: downward mean-reverting jump `-J`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemanRoncoroniParams {
    pub x0: f64,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    pub delta: f64,
    pub eps: f64,
    pub zeta: f64,
    pub delta_threshold: f64,
    pub k: f64,
    pub tau: f64,
    pub sig2: f64,
    pub a: f64,
    pub b: f64,
    pub theta1: f64,
    pub theta2: f64,
    pub theta3: f64,
    pub psi: f64,
}

impl GemanRoncoroniParams {
    pub fn validate(&self) -> Result<(), CommodityError> {
        let fields = [
            self.x0,
            self.alpha,
            self.beta,
            self.gamma,
            self.delta,
            self.eps,
            self.zeta,
            self.delta_threshold,
            self.k,
            self.tau,
            self.sig2,
            self.a,
            self.b,
            self.theta1,
            self.theta2,
            self.theta3,
            self.psi,
        ];
        if fields.iter().any(|v| !v.is_finite()) {
            return Err(CommodityError::InvalidInput(
                "GemanRoncoroniParams fields must be finite".into(),
            ));
        }
        if self.delta_threshold < 0.0 {
            return Err(CommodityError::InvalidInput(
                "GemanRoncoroniParams delta_threshold must be >= 0".into(),
            ));
        }
        if self.k <= 0.0 {
            return Err(CommodityError::InvalidInput(
                "GemanRoncoroniParams seasonality period k must be > 0".into(),
            ));
        }
        if self.sig2 < 0.0 || self.sig2 + self.a < 0.0 {
            return Err(CommodityError::InvalidInput(
                "GemanRoncoroniParams requires sig2 >= 0 and sig2 + a >= 0".into(),
            ));
        }
        if self.theta1 < 0.0 || self.theta2 < 0.0 || self.theta3 <= 0.0 || self.psi <= 0.0 {
            return Err(CommodityError::InvalidInput(
                "GemanRoncoroniParams requires theta1 >= 0, theta2 >= 0, theta3 > 0, psi > 0"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Seasonal log-price level `E(t)` (denoted `mu(t)` in QuantLib).
    #[inline]
    pub fn seasonal_shape(&self, t: f64) -> f64 {
        let two_pi_t = std::f64::consts::TAU * t;
        self.alpha
            + self.beta * t
            + self.gamma * (self.eps + two_pi_t).cos()
            + self.delta * (self.zeta + 2.0 * two_pi_t).cos()
    }

    /// Time derivative `E'(t)` of the seasonal log-price level.
    #[inline]
    pub fn seasonal_derivative(&self, t: f64) -> f64 {
        let two_pi = std::f64::consts::TAU;
        let four_pi = 2.0 * two_pi;
        self.beta
            - self.gamma * two_pi * (self.eps + two_pi * t).sin()
            - self.delta * four_pi * (self.zeta + four_pi * t).sin()
    }

    /// Spike regime threshold `E(t) + delta_threshold`.
    #[inline]
    pub fn threshold(&self, t: f64) -> f64 {
        self.seasonal_shape(t) + self.delta_threshold
    }

    /// Threshold-dependent jump sign `h(E_t)`: `+1.0` when `log_spot <= E(t) + delta_threshold`,
    /// `-1.0` strictly above threshold.
    #[inline]
    pub fn jump_sign(&self, t: f64, log_spot: f64) -> f64 {
        if log_spot <= self.threshold(t) {
            1.0
        } else {
            -1.0
        }
    }

    #[inline]
    pub fn drift(&self, t: f64, log_spot: f64) -> f64 {
        self.seasonal_derivative(t) + self.theta1 * (self.seasonal_shape(t) - log_spot)
    }

    #[inline]
    pub fn diffusion(&self, t: f64) -> f64 {
        let c = (std::f64::consts::PI * t + self.b).cos();
        (self.sig2 + self.a * c * c).max(0.0).sqrt()
    }

    /// Exact conditional standard deviation over `[t0, t0 + dt]` for the below-threshold OU
    /// diffusion `dX = -theta1 * X dt + sqrt(sig2 + a * cos^2(pi * t + b)) dW`.
    #[inline]
    pub fn std_deviation(&self, t0: f64, dt: f64) -> f64 {
        if dt <= 0.0 {
            return 0.0;
        }
        use std::f64::consts::{FRAC_1_SQRT_2, PI};
        let root_time = deviation(decay_time(self.theta1, dt, 2.)).to_f64();
        let base = (self.sig2 + self.a.min(0.)).sqrt();
        if self.a == 0. {
            return base * root_time;
        }
        // Express both signs of a as a base plus a nonnegative sine
        // square. Center the phase in years before adding short offsets.
        let shift = if self.a > 0. { 0.5 } else { 0. };
        let start = (t0 - t0.round()) + shift;
        let start = start - start.round();
        let phase = |offset: f64| {
            let step = offset - offset.round();
            let half = (start + step).round() * 0.5;
            (PI * ((start - half) + (step - half)) + self.b).sin_cos()
        };
        let norm = self.theta1.hypot(PI);
        let (u, v) = (self.theta1 / norm, PI / norm);
        let x = self.theta1 * dt;
        let h = PI * dt;
        let rms = if x >= 0.5 {
            // Difference of two infinite-horizon integrals. Their closed
            // forms are sums of squares, even at a zero of the seasonality.
            let tail = |offset| {
                let (q, r) = phase(offset);
                q.hypot(u * q - v * r) * FRAC_1_SQRT_2
            };
            let end = tail(dt);
            let ratio = (-x).exp() * tail(0.) / end;
            end * (((1. - ratio) * (1. + ratio)) / -(-2. * x).exp_m1())
                .max(0.)
                .sqrt()
        } else if !h.is_finite() {
            FRAC_1_SQRT_2
        } else {
            // Center the integral to avoid cancelling nearby endpoints.
            // Retain 1-sinc(h) and x*coth(x)-1 through their quadratic terms.
            let sinc_loss = if h < 0.05 {
                let h2 = h * h;
                h2 * (1. / 6. - h2 * (1. / 120. - h2 * (1. / 5040. - h2 / 362_880.)))
            } else {
                1. - h.sin() / h
            };
            let coth_excess = if x < 0.05 {
                let x2 = x * x;
                x2 * (1. / 3. - x2 * (1. / 45. - x2 * (2. / 945. - x2 / 4725.)))
            } else {
                x / x.tanh() - 1.
            };
            let a = 2. * (0.5 * h).sin().powi(2);
            let b = sinc_loss - coth_excess * (1. - sinc_loss);
            let one_minus_cos = u * u * a + v * v * b;
            let sin = u * v * (a - b);
            let (q, r) = phase(0.5 * dt);
            (q * q + one_minus_cos * (0.5 - q * q) + sin * q * r)
                .max(0.)
                .sqrt()
        };
        root_time * base.hypot(self.a.abs().sqrt() * rms)
    }

    /// Seasonal spike arrival intensity `lambda(t) in [0, theta2]`.
    #[inline]
    pub fn jump_intensity(&self, t: f64) -> f64 {
        let s = (std::f64::consts::PI * (t - self.tau) / self.k).sin().abs();
        self.theta2 * (2.0 / (1.0 + s) - 1.0)
    }

    /// Inverse CDF of the truncated exponential jump magnitude `J in [0, psi]` for `u in (0, 1)`.
    #[inline]
    pub fn sample_jump_magnitude(&self, u: f64) -> f64 {
        let u = u.clamp(0., 1.);
        if u == 1. {
            return self.psi;
        }
        let exponent = self.theta3 * self.psi;
        if exponent <= f64::EPSILON {
            u * self.psi
        } else {
            -(u * (-exponent).exp_m1()).ln_1p() / self.theta3
        }
    }

    /// Evolves log-spot `E` over `[t0, t0 + dt]` using exact seasonal-OU transition below threshold
    /// plus upward Poisson spike `+J`, and downward mean-reverting jump `x0 - J` above threshold
    /// (matching `QuantLib::GemanRoncoroniProcess::evolve` while avoiding Euler instability for larger `dt`).
    pub fn evolve_step(
        &self,
        t0: f64,
        x0: f64,
        dt: f64,
        z_normal: f64,
        u_arrival: f64,
        u_size: f64,
    ) -> Result<f64, CommodityError> {
        self.validate()?;
        if !t0.is_finite()
            || !x0.is_finite()
            || !dt.is_finite()
            || dt < 0.0
            || !z_normal.is_finite()
            || !u_arrival.is_finite()
            || !u_size.is_finite()
        {
            return Err(CommodityError::InvalidInput(
                "GemanRoncoroniParams::evolve_step requires finite inputs and dt >= 0".into(),
            ));
        }
        if dt == 0.0 {
            return Ok(x0);
        }
        let t_mid = t0 + 0.5 * dt;
        let j_mag = self.sample_jump_magnitude(u_size);
        if x0 <= self.threshold(t_mid) {
            let mu_start = self.seasonal_shape(t0);
            let mu_end = self.seasonal_shape(t0 + dt);
            let mut x_next = mu_end
                + (-self.theta1 * dt).exp() * (x0 - mu_start)
                + self.std_deviation(t0, dt) * z_normal;
            let intensity = self.jump_intensity(t_mid);
            // Equivalent to -ln(u_arrival) / intensity < dt, safe when intensity == 0.
            if intensity > 0.0 && u_arrival.clamp(1e-16, 1.0) > (-intensity * dt).exp() {
                x_next += j_mag;
            }
            finite(x_next)
        } else {
            finite(x0 - j_mag)
        }
    }

    /// Simulates a log-spot path `E(t_k) = ln S(t_k)` on sorted grid `times >= 0` (hourly, daily, or custom).
    pub fn simulate_log_path(&self, times: &[f64], seed: u64) -> Result<Vec<f64>, CommodityError> {
        self.validate()?;
        if times.is_empty()
            || times.iter().any(|t| !t.is_finite() || *t < 0.0)
            || times.windows(2).any(|w| w[1] < w[0])
        {
            return Err(CommodityError::InvalidInput(
                "simulate_log_path requires non-empty sorted non-negative times".into(),
            ));
        }
        let mut rng_state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut x = self.x0;
        let mut prev_t = 0.0;
        let mut out = Vec::with_capacity(times.len());
        for &t in times {
            let dt = t - prev_t;
            if dt > 0.0 {
                let (z, _) = next_standard_normal_pair(&mut rng_state);
                let u_arr = next_open_uniform(&mut rng_state);
                let u_sz = next_open_uniform(&mut rng_state);
                x = self.evolve_step(prev_t, x, dt, z, u_arr, u_sz)?;
            }
            out.push(x);
            prev_t = t;
        }
        Ok(out)
    }

    /// Simulates an electricity spot price path `S(t_k) = exp(E(t_k))` on sorted grid `times >= 0`.
    pub fn simulate_spot_path(&self, times: &[f64], seed: u64) -> Result<Vec<f64>, CommodityError> {
        let log_path = self.simulate_log_path(times, seed)?;
        log_path.into_iter().map(positive_exp).collect()
    }
}
