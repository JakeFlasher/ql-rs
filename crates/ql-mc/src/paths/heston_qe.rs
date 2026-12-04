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
    zero_absorbs: bool,
    a_sigma: f64,
    uncorrelated: f64,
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
            zero_absorbs: p.theta == 0. || p.kappa == 0.,
            a_sigma,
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
        if !v.is_finite() || v < 0. || !z_asset.is_finite() || !z_variance.is_finite() {
            return Err(HestonQeError::InvalidInput);
        }
        let start = v * self.decay;
        let m = start + self.immigration;
        if !m.is_finite() {
            return Err(HestonQeError::Numerical);
        }
        if self.sigma == 0. {
            let integral = v.mul_add(self.decay_integral, self.theta_integral);
            return finish(
                integral
                    .sqrt()
                    .mul_add(z_asset, self.carry - 0.5 * integral),
                m,
            );
        }
        if m == 0. {
            return if v == 0. && self.zero_absorbs {
                Ok((self.carry, 0.))
            } else {
                Err(HestonQeError::Numerical)
            };
        }
        // s²=σ² L [e v+½θ(1-e)], L=(1-e)/κ. Since the ratio in the
        // square root lies in [1/2,1], normalize before multiplying by σ.
        let t = self.decay_integral.sqrt() * (0.5 + 0.5 * (start / m)).sqrt();
        let scaled_sd = self.sigma * t;
        let z = z_variance;
        let cv = scaled_sd / m.sqrt();
        let (next, excess) = if cv < 1.5_f64.sqrt() {
            // V'=(μ+√a Z)². Centering in these variables retains the stock
            // leverage shock even if the variance draw rounds back to its mean.
            let r = (1. - 0.5 * cv * cv).sqrt();
            let unit = t / (2. * (1. + r)).sqrt();
            let sa = self.sigma * unit;
            let mu = m.sqrt() * r.sqrt();
            let amp = self.a_sigma * unit;
            let h = amp * sa;
            let beta = amp * mu;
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
                draw * draw,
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
        let iv = (self.dt * self.uncorrelated) * v.midpoint(next);
        finish(
            iv.sqrt().mul_add(z_asset, self.carry + excess - 0.5 * iv),
            next,
        )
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
