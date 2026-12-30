use ql_ad::Real;
use ql_models::HestonParams;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum HestonQeError {
    #[error("invalid Heston step, path state or normal innovation")]
    InvalidInput,
    #[error("the conditional exponential moment required by QE-M does not exist")]
    MomentDoesNotExist,
    #[error("unrepresentable QE-M transition")]
    Numerical,
}

/// Andersen's quadratic-exponential martingale transition with equal start
/// and end variance weights. The caller supplies independent standard normals.
#[derive(Clone, Copy, Debug)]
pub struct HestonQeStep {
    dt: f64,
    carry: f64,
    sigma: f64,
    decay: f64,
    immigration: f64,
    decay_integral: f64,
    theta_integral: f64,
    theta_sd: f64,
    zero_absorbs: bool,
    a_sigma: f64,
    rho: f64,
    uncorrelated: f64,
}

#[derive(Copy, Clone)]
enum EquityDriver {
    Standalone,
    LocalVol { loading: f64, leverage: f64 },
    HullWhite(f64),
}

impl HestonQeStep {
    /// `log_carry` is log forward growth *over this interval*, not an annual rate.
    pub fn new(p: &HestonParams<f64>, dt: f64, log_carry: f64) -> Result<Self, HestonQeError> {
        if !dt.is_finite()
            || dt <= 0.0
            || !log_carry.is_finite()
            || [p.v0, p.theta, p.kappa, p.sigma_v]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
            || !(-1.0..=1.0).contains(&p.rho)
        {
            return Err(HestonQeError::InvalidInput);
        }
        let x = p.kappa * dt;
        let decay = (-x).exp();
        let loss = -(-x).exp_m1();
        let decay_integral = if x == 0. { dt } else { loss / p.kappa };
        let complement = if x < 1e-4 {
            x * (0.5 - x * (1. / 6. - x / 24.))
        } else {
            1. - loss / x
        };
        let uncorrelated = (1. - p.rho) * (1. + p.rho);
        // A=K2+K4/2. Store A*sigma instead of forming rho/sigma.
        let a_sigma = if p.sigma_v == 0. || p.rho == 0. {
            0.
        } else {
            p.rho * (1. + 0.5 * x - 0.25 * p.rho * p.sigma_v * dt)
        };
        let out = Self {
            dt,
            carry: log_carry,
            sigma: p.sigma_v,
            decay,
            immigration: p.theta * loss,
            decay_integral,
            theta_integral: (p.theta * complement) * dt,
            theta_sd: p.theta.sqrt() * complement.sqrt() * dt.sqrt(),
            zero_absorbs: p.theta == 0. || p.kappa == 0.,
            a_sigma,
            rho: p.rho,
            uncorrelated,
        };
        if ![out.decay_integral, out.theta_integral, out.a_sigma]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(HestonQeError::Numerical);
        }
        Ok(out)
    }

    /// Return (interval log stock return, next variance). `z_asset` drives
    /// the component independent of the variance draw (all of it when sigma=0).
    pub fn advance(
        &self,
        v: f64,
        z_asset: f64,
        z_variance: f64,
    ) -> Result<(f64, f64), HestonQeError> {
        self.advance_inner(v, z_asset, z_variance, EquityDriver::Standalone)
    }

    // L is fixed at the start of the step. The correlated stock loading is
    // rho*L and the orthogonal variance is multiplied by L².
    pub(crate) fn advance_slv(
        &self,
        v: f64,
        leverage: f64,
        rho: f64,
        z_asset: f64,
        z_variance: f64,
    ) -> Result<(f64, f64), HestonQeError> {
        let mut step = *self;
        step.a_sigma =
            leverage * (self.a_sigma + 0.25 * (1. - leverage) * rho * rho * self.sigma * self.dt);
        step.advance_inner(
            v,
            z_asset,
            z_variance,
            EquityDriver::LocalVol {
                loading: rho * leverage,
                leverage,
            },
        )
    }

    fn advance_inner(
        &self,
        v: f64,
        z_asset: f64,
        z_variance: f64,
        driver: EquityDriver,
    ) -> Result<(f64, f64), HestonQeError> {
        if !z_asset.is_finite() {
            return Err(HestonQeError::InvalidInput);
        }
        let (next, drift, sd) = self.conditional_return(v, z_variance, driver)?;
        finish(sd.mul_add(z_asset, drift), next)
    }

    // The short-rate path and its control share the same variance draw.
    pub(crate) fn advance_hhw(
        &self,
        v: f64,
        z: f64,
        rho: f64,
    ) -> Result<(f64, f64, f64), HestonQeError> {
        let (next, drift, sd) = self.conditional_return(v, z, EquityDriver::HullWhite(rho))?;
        finish(drift, next)?;
        if !sd.is_finite() {
            return Err(HestonQeError::Numerical);
        }
        Ok((next, drift, sd))
    }

    // Return the next variance, log drift and residual stock volatility.
    fn conditional_return(
        &self,
        v: f64,
        z: f64,
        driver: EquityDriver,
    ) -> Result<(f64, f64, f64), HestonQeError> {
        if !v.is_finite() || v < 0. || !z.is_finite() {
            return Err(HestonQeError::InvalidInput);
        }
        let start = v * self.decay;
        let m = start + self.immigration;
        if !m.is_finite() {
            return Err(HestonQeError::Numerical);
        }
        let integrated = || {
            let integral = v.mul_add(self.decay_integral, self.theta_integral);
            // A positive standard deviation can survive variance underflow.
            let sd = if integral.is_normal() {
                integral.sqrt()
            } else {
                (v.sqrt() * self.decay_integral.sqrt()).hypot(self.theta_sd)
            };
            (integral, sd)
        };
        let deterministic = |next| {
            let (integral, sd) = integrated();
            let drift = self.carry - 0.5 * integral;
            if let EquityDriver::HullWhite(rho) = driver {
                let orth = integral * self.uncorrelated;
                let residual = if orth.is_normal() {
                    orth.sqrt()
                } else {
                    sd * self.uncorrelated.sqrt()
                };
                (next, drift + rho * sd * z, residual)
            } else {
                (next, drift, sd)
            }
        };
        if self.sigma == 0. && !matches!(driver, EquityDriver::LocalVol { .. }) {
            return Ok(deterministic(m));
        }
        if m == 0. {
            return if v == 0. && self.zero_absorbs {
                Ok((0., self.carry, 0.))
            } else {
                Err(HestonQeError::Numerical)
            };
        }
        // s²=σ² L [e v+½θ(1-e)], L=(1-e)/κ. Since the ratio in the
        // square root lies in [1/2,1], normalize before multiplying by σ.
        let t = self.decay_integral.sqrt() * (0.5 + 0.5 * (start / m)).sqrt();
        let scaled_sd = self.sigma * t;
        let cv = scaled_sd / m.sqrt();
        // HHW historically includes the psi = 1.5 contact and integrates
        // the deterministic limit exactly for both stock shocks.
        let hybrid = matches!(driver, EquityDriver::HullWhite(_));
        let near_deterministic = hybrid && cv <= f64::EPSILON.sqrt();
        if near_deterministic && self.sigma < 1e-12 {
            return Ok(deterministic(m));
        }
        let quadratic = if hybrid && (scaled_sd * scaled_sd).is_normal() {
            scaled_sd * scaled_sd / m <= 1.5
        } else {
            cv < 1.5_f64.sqrt()
        };
        // When psi² is below roundoff, transition smoothly to the known
        // integrated variance. Projecting the CIR endpoint alone misses
        // within-step variation even as vol of vol tends to zero.
        let clock = (matches!(driver, EquityDriver::Standalone) && cv * cv < f64::EPSILON.sqrt())
            .then(|| {
                let mid = 0.5 * f64::EPSILON.sqrt();
                let (iv, sd) = integrated();
                (iv, sd, (cv * cv).smooth_heaviside_c2(mid, mid))
            });
        let (next, excess) = if quadratic {
            // V'=(μ+√a Z)². Centering in these variables retains the stock
            // leverage shock even if the variance draw rounds back to its mean.
            let r = (1. - 0.5 * cv * cv).sqrt();
            let unit = t / (2. * (1. + r)).sqrt();
            let sa = self.sigma * unit;
            let mu = m.sqrt() * r.sqrt();
            let amp = self.a_sigma * unit;
            let h = amp * sa;
            let driven = |loading: f64, sd: f64| {
                let adjust = 0.25 * loading * self.dt * scaled_sd * m.sqrt();
                loading * (sd - adjust) * (r / (2. * (1. + r))).sqrt()
            };
            let beta = if let EquityDriver::LocalVol { loading, .. } = driver {
                driven(loading, (v.midpoint(m) * self.dt).sqrt())
            } else if let Some((_, sd, w)) = clock {
                let target = driven(self.rho, sd);
                (amp * mu - target).mul_add(w, target)
            } else {
                amp * mu
            };
            let den = (-2. * amp).mul_add(sa, 1.);
            if den <= 0. {
                return Err(HestonQeError::MomentDoesNotExist);
            }
            let logden = if h.abs() < 0.25 {
                (-2. * h).ln_1p()
            } else {
                den.ln()
            };
            let draw = sa.mul_add(z, mu);
            (
                if self.sigma == 0. { m } else { draw * draw },
                (beta * (z - beta / den)) * 2. + (h * z).mul_add(z, 0.5 * logden),
            )
        } else {
            // V'=0 with probability 1-q, otherwise exponential of mean scale.
            let scale = 0.5 * m + (0.5 * scaled_sd) * scaled_sd;
            if !scale.is_finite() || scale <= 0. {
                return Err(HestonQeError::Numerical);
            }
            let q = m / scale;
            let relative = if self.a_sigma == 0. {
                0.
            } else {
                self.a_sigma * (scale / self.sigma)
            };
            let den = 1. - relative;
            if den <= 0. {
                return Err(HestonQeError::MomentDoesNotExist);
            }
            let log_q = if q.is_normal() {
                q.ln()
            } else {
                m.ln() - scale.ln()
            };
            let draw = (log_q - log_survival(z)).max(0.);
            let log_mgf = (q * (relative / den)).ln_1p();
            (scale * draw, relative.mul_add(draw, -log_mgf))
        };
        if near_deterministic {
            return Ok(deterministic(next));
        }
        let avg = v.midpoint(next);
        let iv = if let EquityDriver::LocalVol { leverage, .. } = driver {
            let orth = self.uncorrelated * (leverage * leverage);
            if orth.is_normal() || leverage == 0. {
                (self.dt * orth) * avg
            } else {
                // L² alone can overflow while L√V stays near the local vol.
                self.dt * self.uncorrelated * ((avg * leverage) * leverage)
            }
        } else if let Some((expected, sd, w)) = clock {
            let target = (expected + (next - m) * (0.5 * self.dt)).max(0.);
            let integral = (self.dt * avg - target).mul_add(w, target);
            if integral == 0. && w == 0. && expected == 0. {
                return Ok((next, self.carry + excess, self.uncorrelated.sqrt() * sd));
            }
            self.uncorrelated * integral
        } else {
            (self.dt * self.uncorrelated) * avg
        };
        Ok((next, self.carry + excess - 0.5 * iv, iv.sqrt()))
    }
}

fn finish(log_return: f64, v: f64) -> Result<(f64, f64), HestonQeError> {
    if log_return.is_finite() && v.is_finite() && v >= 0. {
        Ok((log_return, v))
    } else {
        Err(HestonQeError::Numerical)
    }
}

// log Φ(−z), including tails below the smallest positive f64 probability.
fn log_survival(z: f64) -> f64 {
    if z < 32. {
        return (-z).norm_cdf().ln();
    }
    let inv = z.recip().powi(2);
    let mut term = 1.;
    let mut sum = 1.;
    for i in 1..=8 {
        term *= -((2 * i - 1) as f64) * inv;
        sum += term;
    }
    (-0.5 * z) * z - 0.5 * std::f64::consts::TAU.ln() - z.ln() + sum.ln()
}
