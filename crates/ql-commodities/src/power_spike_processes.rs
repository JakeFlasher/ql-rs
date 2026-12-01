//! Electricity and spike stochastic processes (QuantLib experimental processes):
//! - [`ExtendedOuParams`]: Extended Ornstein–Uhlenbeck log-factor process (`ExtendedOrnsteinUhlenbeckProcess`).
//! - [`ExtOuWithJumpsParams`]: Kluge (2006) Ornstein–Uhlenbeck + compound Poisson exponential spike model (`ExtOUWithJumpsProcess`).
//! - [`KlugeExtOuParams`]: Coupled electricity (`ExtOuWithJumps`) and natural gas (`ExtendedOu`) spark-spread process (`KlugeExtOUProcess`).
//! - [`GemanRoncoroniParams`]: Geman–Roncoroni (2006) threshold jump-sign reversion electricity spot model (`GemanRoncoroniProcess`).

use crate::CommodityError;
use ql_math::quadrature::gauss_legendre;

/// Smooth evaluation of `(1 - exp(-x)) / x` for all finite `x`, avoiding `0/0` near zero.
#[inline]
pub(crate) fn decay_ratio_f64(x: f64) -> f64 {
    if x.abs() <= 1e-4 {
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x2 * x2;
        1.0 - 0.5 * x + x2 / 6.0 - x3 / 24.0 + x4 / 120.0
    } else {
        -(-x).exp_m1() / x
    }
}

/// Smooth evaluation of `(1 - decay_ratio_f64(x)) / x = (x - 1 + exp(-x)) / x^2`.
#[inline]
fn decay_second_f64(x: f64) -> f64 {
    if x.abs() <= 1e-3 {
        let x2 = x * x;
        let x3 = x2 * x;
        0.5 - x / 6.0 + x2 / 24.0 - x3 / 120.0 + (x2 * x2) / 720.0
    } else {
        (1.0 - decay_ratio_f64(x)) / x
    }
}

/// Smooth evaluation of `ln(1 + z) / z` for `z > -1`.
#[inline]
fn log1p_over_z(z: f64) -> f64 {
    if z.abs() <= 1e-4 {
        let z2 = z * z;
        let z3 = z2 * z;
        1.0 - 0.5 * z + z2 / 3.0 - 0.25 * z3 + 0.2 * z2 * z2
    } else {
        z.ln_1p() / z
    }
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
    (bits as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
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
        self.sigma * self.sigma * dt * decay_ratio_f64(2.0 * self.kappa * dt)
    }

    #[inline]
    pub fn std_deviation(&self, dt: f64) -> f64 {
        self.variance(dt).sqrt()
    }

    pub fn expectation(&self, t0: f64, u0: f64, dt: f64) -> f64 {
        if dt <= 0.0 {
            return u0;
        }
        let k = self.kappa * dt;
        let ex = (-k).exp();
        let base = u0 * ex;
        let forcing = match self.discretization {
            ExtendedOuDiscretization::MidPoint => {
                self.level_at(t0 + 0.5 * dt) * k * decay_ratio_f64(k)
            }
            ExtendedOuDiscretization::Trapezoidal => {
                let bu = self.level_at(t0);
                let bt = self.level_at(t0 + dt);
                bu * k * decay_ratio_f64(k) + (bt - bu) * k * decay_second_f64(k)
            }
            ExtendedOuDiscretization::GaussLobatto => {
                let rule = gauss_legendre(16);
                let mid = t0 + 0.5 * dt;
                let half = 0.5 * dt;
                let mut acc = 0.0;
                for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                    let s = mid + half * node;
                    acc += weight * self.level_at(s) * (-self.kappa * (t0 + dt - s)).exp();
                }
                self.kappa * half * acc
            }
        };
        base + forcing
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
        let mean_u = self.expectation(0.0, self.u0, t);
        let var_u = self.variance(t);
        Ok((shape_g_t + mean_u + 0.5 * var_u).exp())
    }

    pub fn calibrate_shape(&self, t: f64, market_forward: f64) -> Result<f64, CommodityError> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 || !market_forward.is_finite() || market_forward <= 0.0 {
            return Err(CommodityError::InvalidInput(
                "market_forward must be strictly positive and t >= 0 finite".into(),
            ));
        }
        Ok(market_forward.ln() - self.expectation(0.0, self.u0, t) - 0.5 * self.variance(t))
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
        let ex_bt = (-self.beta * t).exp();
        if u >= self.eta || u * ex_bt >= self.eta {
            return Err(CommodityError::InvalidInput(format!(
                "spike exponential moment requires eta ({}) > u ({})",
                self.eta, u
            )));
        }
        let q = u / (self.eta - u);
        let bt = self.beta * t;
        let d = decay_ratio_f64(bt);
        let z = bt * q * d;
        Ok(self.jump_intensity * t * q * d * log1p_over_z(z))
    }

    /// Exact spike Laplace factor `((eta - exp(-beta * T)) / (eta - 1))^(lambda / beta)`.
    pub fn spike_laplace_factor(&self, t: f64) -> Result<f64, CommodityError> {
        Ok(self.spike_laplace_log(1.0, t)?.exp())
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
        Ok((shape_f_t + mean_x + y_det + half_var_x + spike_log).exp())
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
        Ok(market_forward.ln() - mean_x - y_det - half_var_x - spike_log)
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
        let inv_eta = 1.0 / self.eta;
        let inv_eta2 = inv_eta * inv_eta;
        let inv_eta3 = inv_eta2 * inv_eta;
        let inv_eta4 = inv_eta2 * inv_eta2;

        // Cumulants of shot-noise jump component:
        // k_n(Y_t) = (lambda / beta) * (n - 1)! / eta^n * (1 - exp(-n * beta * t))
        //          = lambda * t * n! / eta^n * decay_ratio(n * beta * t).
        let k1 = shape_f_t
            + ou.expectation(0.0, self.x0, t)
            + (-self.beta * t).exp() * self.y0
            + self.jump_intensity * t * inv_eta * decay_ratio_f64(self.beta * t);
        let k2 = ou.variance(t)
            + 2.0 * self.jump_intensity * t * inv_eta2 * decay_ratio_f64(2.0 * self.beta * t);
        let k3 = 6.0 * self.jump_intensity * t * inv_eta3 * decay_ratio_f64(3.0 * self.beta * t);
        let k4 = 24.0 * self.jump_intensity * t * inv_eta4 * decay_ratio_f64(4.0 * self.beta * t);

        let std_dev = k2.max(0.0).sqrt();
        let (skewness, excess_kurtosis) = if std_dev > 0.0 {
            (k3 / (k2 * std_dev), k4 / (k2 * k2))
        } else {
            (0.0, 0.0)
        };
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
        let var_x = ou.variance(t);

        let mut log_re = -0.5 * omega * omega * var_x;
        let mut log_im = omega * det_loc;

        if self.jump_intensity > 0.0 && t > 0.0 && omega != 0.0 {
            // (eta - i * omega * exp(-beta*t)) / (eta - i * omega) = 1 + z
            // where Re(1 + z) = (eta^2 + omega^2 * exp(-beta*t)) / (eta^2 + omega^2) > 0 strictly.
            let denom = self.eta * self.eta + omega * omega;
            let bt = self.beta * t;
            let d = decay_ratio_f64(bt);
            if bt <= 1e-6 {
                // Smooth small-(beta*t) expansion: (1/beta)*ln(1 + bt * w) where w = i*omega*d/(eta - i*omega)
                let w_re = -omega * omega * d / denom;
                let w_im = omega * self.eta * d / denom;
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
                let z_re = -omega * omega * one_minus_ebt / denom;
                let z_im = omega * self.eta * one_minus_ebt / denom;
                let one_plus_re = 1.0 + z_re;
                let ln_mod = 0.5 * (one_plus_re * one_plus_re + z_im * z_im).ln();
                let arg = z_im.atan2(one_plus_re);
                let scale = self.jump_intensity / self.beta;
                log_re += scale * ln_mod;
                log_im += scale * arg;
            }
        }

        let mag = log_re.exp();
        Ok((mag * log_im.cos(), mag * log_im.sin()))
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
        let ou = self.ou_params();
        let (z, _) = next_standard_normal_pair(rng_state);
        let x_next = ou.evolve_step(t0, state[0], dt, z);

        let mut y_next = state[1] * (-self.beta * dt).exp();
        let n_jumps = sample_poisson(self.jump_intensity * dt, rng_state);
        for _ in 0..n_jumps {
            let u_offset = next_open_uniform(rng_state);
            let u_size = next_open_uniform(rng_state);
            let jump_size = -u_size.ln() / self.eta;
            y_next += (-self.beta * dt * u_offset).exp() * jump_size;
        }
        Ok([x_next, y_next])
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
        let mut out = Vec::with_capacity(n_paths);
        for _ in 0..n_paths {
            let [x, y] =
                self.simulate_exact_step(0.0, [self.x0, self.y0], maturity, &mut rng_state)?;
            let spot = (shape_f_t + x + y).exp();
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
            path.push([state[0], state[1], (f_t + state[0] + state[1]).exp()]);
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
        if dt <= 0.0 {
            return 0.0;
        }
        self.rho
            * self.power.sigma
            * self.gas.sigma
            * dt
            * decay_ratio_f64((self.power.alpha + self.gas.kappa) * dt)
    }

    /// Exact discrete-step correlation between `X_{t+dt}` and `U_{t+dt}` for arbitrary `dt >= 0`.
    #[inline]
    pub fn effective_step_correlation(&self, dt: f64) -> f64 {
        if dt <= 0.0 || self.power.sigma == 0.0 || self.gas.sigma == 0.0 {
            return self.rho;
        }
        let d_sum = decay_ratio_f64((self.power.alpha + self.gas.kappa) * dt);
        let d_x = decay_ratio_f64(2.0 * self.power.alpha * dt);
        let d_u = decay_ratio_f64(2.0 * self.gas.kappa * dt);
        let denom = (d_x * d_u).sqrt();
        if denom <= 0.0 {
            self.rho
        } else {
            (self.rho * d_sum / denom).clamp(-1.0, 1.0)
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

        let ou_x = self.power.ou_params();
        let x_next = ou_x.evolve_step(t0, state[0], dt, z1);
        let u_next = self.gas.evolve_step(t0, state[2], dt, z_u);

        let mut y_next = state[1] * (-self.power.beta * dt).exp();
        let n_jumps = sample_poisson(self.power.jump_intensity * dt, rng_state);
        for _ in 0..n_jumps {
            let u_offset = next_open_uniform(rng_state);
            let u_size = next_open_uniform(rng_state);
            let jump_size = -u_size.ln() / self.power.eta;
            y_next += (-self.power.beta * dt * u_offset).exp() * jump_size;
        }
        Ok([x_next, y_next, u_next])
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
                let p_spot = (power_shapes[idx] + st[0] + st[1]).exp();
                let g_spot = (gas_shapes[idx] + st[2]).exp();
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

    #[inline]
    pub fn std_deviation(&self, t0: f64, dt: f64) -> f64 {
        if dt <= 0.0 {
            return 0.0;
        }
        let sig = self.diffusion(t0);
        sig * (dt * decay_ratio_f64(2.0 * self.theta1 * dt)).sqrt()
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
        let u_clamped = u.clamp(1e-16, 1.0 - 1e-16);
        let cap_exp = (-self.theta3 * self.psi).exp_m1();
        -(1.0 + u_clamped * cap_exp).ln() / self.theta3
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
                + self.std_deviation(t_mid, dt) * z_normal;
            let intensity = self.jump_intensity(t_mid);
            // Equivalent to -ln(u_arrival) / intensity < dt, safe when intensity == 0.
            if intensity > 0.0 && u_arrival.clamp(1e-16, 1.0) > (-intensity * dt).exp() {
                x_next += j_mag;
            }
            Ok(x_next)
        } else {
            Ok(x0 - j_mag)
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
        Ok(log_path.into_iter().map(f64::exp).collect())
    }
}
