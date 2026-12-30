use crate::{MathError, MvnExpmAaaError, inv_norm_cdf_f64};
use ql_ad::{Real, ScaledJetCoeff as W, TapeScope};

pub(crate) fn student_t_log_norm_f64(nu: f64) -> f64 {
    if nu >= 64. {
        let inv = 1.0 / nu;
        let inv2 = inv * inv;
        -0.5 * std::f64::consts::TAU.ln()
            + inv * (-0.25 + inv2 * (1.0 / 24.0 + inv2 * (-1.0 / 20.0 + inv2 * (17.0 / 112.0))))
    } else if nu < 1.0 {
        0.5 * nu.ln() - std::f64::consts::LN_2 + libm::lgamma(0.5 * (nu + 1.0))
            - libm::lgamma(1.0 + 0.5 * nu)
            - 0.5 * std::f64::consts::PI.ln()
    } else {
        libm::lgamma((nu + 1.0) * 0.5)
            - libm::lgamma(nu * 0.5)
            - 0.5 * (nu * std::f64::consts::PI).ln()
    }
}

pub(super) fn log_pdf(x: f64, nu: f64) -> f64 {
    let log_norm = student_t_log_norm_f64(nu);
    let ax = x.abs();
    let ratio = ax / nu.sqrt();
    let log_kernel = if ratio > 1e150 {
        -(nu + 1.0) * (ax.ln() - 0.5 * nu.ln())
    } else if nu > 1e200 && ax < 1e50 {
        -0.5 * x * x
    } else {
        -0.5 * (nu + 1.0) * (ratio * ratio).ln_1p()
    };
    log_norm + log_kernel
}
pub(crate) fn student_t_pdf_f64(x: f64, nu: f64) -> f64 {
    log_pdf(x, nu).exp()
}

pub(crate) fn student_t_cdf_f64(x: f64, nu: f64) -> Result<f64, MvnExpmAaaError> {
    if x.is_nan() || !nu.is_finite() || nu <= 0.0 {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    if x == 0.0 {
        return Ok(0.5);
    }
    if x == f64::NEG_INFINITY {
        return Ok(0.0);
    }
    if x == f64::INFINITY {
        return Ok(1.0);
    }
    if nu >= 1e4 {
        // Hill (1970) ACM Algorithm 395 asymptotic normal transformation:
        // < 1e-14 error across all nu >= 1e4 with zero lgamma cancellation.
        let ax = x.abs();
        let z_corr = if nu > 1e100 {
            ax
        } else {
            let a = nu - 0.5;
            let b = 48.0 * a * a;
            let u = if ax > 1e150 {
                2.0 * ax.ln() - nu.ln()
            } else {
                (x * x / nu).ln_1p()
            };
            let z2 = a * u;
            if z2 > 1600.0 {
                return Ok(if x >= 0.0 { 1.0 } else { 0.0 });
            }
            let z = z2.sqrt();
            z + z
                * (((((-0.4 * z2 - 3.3) * z2 - 24.0) * z2 - 85.5) / (0.8 * z2 * z2 + 100.0 + b)
                    + z2
                    + 3.0)
                    / b)
        };
        let tail = 0.5 * libm::erfc(z_corr * std::f64::consts::FRAC_1_SQRT_2);
        return Ok(if x >= 0.0 {
            (1.0 - tail).clamp(0.0, 1.0)
        } else {
            tail.clamp(0.0, 1.0)
        });
    }
    let sqrt_nu = nu.sqrt();
    let ax = x.abs();
    if nu < 1e-30 {
        if ax < sqrt_nu {
            return Ok(0.5);
        }
        let ln_r = 0.5 * nu.ln() - ax.ln();
        let r = if ax > 1e150 * sqrt_nu {
            0.0
        } else {
            sqrt_nu / ax
        };
        let log_tail = nu * ln_r - 0.5 * nu * (r * r).ln_1p() + libm::lgamma(0.5 * (nu + 1.0))
            - libm::lgamma(1.0 + 0.5 * nu)
            - 0.5 * std::f64::consts::PI.ln()
            - std::f64::consts::LN_2;
        let tail = log_tail.exp();
        return Ok(if x >= 0.0 {
            (1.0 - tail).clamp(0.0, 1.0)
        } else {
            tail.clamp(0.0, 1.0)
        });
    }
    if ax < sqrt_nu {
        let ratio = ax / sqrt_nu;
        let r2 = ratio * ratio;
        let s = r2 / (1.0 + r2);
        let (_, upper) = crate::try_incomplete_beta_tails_f64(0.5, 0.5 * nu, s)
            .map_err(|_| MvnExpmAaaError::ConvergenceFailed)?;
        Ok(if x >= 0.0 {
            1. - 0.5 * upper
        } else {
            0.5 * upper
        })
    } else {
        let r = sqrt_nu / ax;
        let r2 = r * r;
        let tail = if r2 > f64::MIN_POSITIVE {
            let t = r2 / (1.0 + r2);
            let ib = crate::copulas_stats_ext::try_incomplete_beta_f64(0.5 * nu, 0.5, t)
                .map_err(|_| MvnExpmAaaError::ConvergenceFailed)?;
            0.5 * ib
        } else {
            let ln_r = 0.5 * nu.ln() - ax.ln();
            let log_tail = nu * ln_r + libm::lgamma(0.5 * (nu + 1.0))
                - libm::lgamma(1.0 + 0.5 * nu)
                - 0.5 * std::f64::consts::PI.ln()
                - std::f64::consts::LN_2;
            log_tail.exp()
        };
        Ok(if x >= 0.0 {
            (1.0 - tail).clamp(0.0, 1.0)
        } else {
            tail.clamp(0.0, 1.0)
        })
    }
}

fn score(x: f64, nu: f64) -> (W, W) {
    let w = W::from_f64;
    let (a, t) = (w(nu), w(x));
    let square = t * t;
    let rho = (a + w(1.)) / (a + square);
    (-rho * t, rho * ((a + w(2.)) * square - a) / (a + square))
}

fn evaluate<T: Real>(x: T, nu: f64, cumulative: bool) -> Result<T, MvnExpmAaaError> {
    if !nu.is_finite() || nu <= 0. || !x.all_lanes_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    let z = x.val();
    let value = if cumulative {
        student_t_cdf_f64(z, nu)?
    } else {
        student_t_pdf_f64(z, nu)
    };
    if !value.is_finite() {
        return Err(MvnExpmAaaError::ConvergenceFailed);
    }
    if !x.has_nonzero_derivative_lanes() {
        return Ok(T::from_f64(value));
    }
    TapeScope::rollback_on_err(|| {
        let y = if T::derivative_order() > 2 {
            super::Expansion::fixed(z, nu).evaluate(x, value, cumulative)
        } else {
            let density = W::from_log_product(1., log_pdf(z, nu));
            let (g, h) = score(z, nu);
            let (d, dd) = if cumulative {
                (density, density * g)
            } else {
                (density * g, density * h)
            };
            T::lift_jet2_fn(&[x], value, |_| d, |_, _| dd)
        };
        y.all_lanes_finite()
            .then_some(y)
            .ok_or(MvnExpmAaaError::NonFiniteInput)
    })
}

/// Standard Student cumulative probability with fixed positive degrees of freedom.
pub fn student_t_cdf<T: Real>(x: T, nu: f64) -> Result<T, MvnExpmAaaError> {
    evaluate(x, nu, true)
}

/// Standard Student density with fixed positive degrees of freedom.
pub fn student_t_pdf<T: Real>(x: T, nu: f64) -> Result<T, MvnExpmAaaError> {
    evaluate(x, nu, false)
}

// Solve the smaller tail by Halley's method. The beta complement removes
// the common half near the median. Fall back to the radial solve on a
// stalled iteration or a density outside the ordinary floating-point range.
fn fixed_root(p: f64, n: f64) -> Option<f64> {
    let d = p - 0.5;
    let tail = p.min(1. - p);
    if d == 0. {
        return Some(0.);
    }
    if n == 1. {
        let v = if tail < 0.25 {
            (std::f64::consts::PI * tail).tan().recip()
        } else {
            (std::f64::consts::PI * d.abs()).tan()
        };
        return Some(v.copysign(d));
    }
    if n == 2. {
        return Some((2. * d) / (2. * p * (1. - p)).sqrt());
    }
    if n < 0.5 || tail < 1e-120 {
        return None;
    }
    let z = inv_norm_cdf_f64(tail).abs();
    let a = z * z;
    let h = 1. / n;
    let correction = h
        * ((a + 1.) / 4.
            + h * ((5. * a * a + 16. * a + 3.) / 96.
                + h * ((3. * a + 19.) * a * a + 17. * a - 15.) / 384.));
    let mut x = z.mul_add(correction, z);
    if n >= 1e6 && a * h < 1e-4 {
        return Some(x.copysign(d));
    }
    // Power-law inversion of the leading incomplete beta term.
    if a > n {
        let log_u = (0.5 * n.ln() + tail.ln() - student_t_log_norm_f64(n)) * (-2. / n);
        if log_u > 0. {
            x = (n * log_u.exp_m1()).sqrt();
        }
    }
    for _ in 0..10 {
        let r = if x < 0.5 {
            let ratio = x * x / n;
            d.abs()
                - 0.5 * crate::try_incomplete_beta_f64(0.5, 0.5 * n, ratio / (1. + ratio)).ok()?
        } else {
            student_t_cdf_f64(-x, n).ok()? - tail
        };
        let pdf = student_t_pdf_f64(x, n);
        if !pdf.is_normal() {
            return None;
        }
        let delta = r / pdf;
        if delta.abs() <= 8. * f64::EPSILON * x {
            return Some((x + delta).copysign(d));
        }
        let slope = -(n + 1.) * x / (n + x * x);
        x += delta / (1. + 0.5 * slope * delta);
        if !x.is_finite() || x <= 0. {
            return None;
        }
    }
    None
}

/// Quantile of a standard Student distribution for 0 < p < 1 and fixed
/// positive degrees of freedom. Use [super::student_t_quantile_active] to
/// differentiate the shape parameter too.
pub fn student_t_quantile<T: Real>(p: T, nu: f64) -> Result<T, MathError> {
    super::validate(p, T::from_f64(nu), p.val() > 0. && p.val() < 1.)?;
    let Some(value) = fixed_root(p.val(), nu) else {
        return super::student_t_quantile_active(p, T::from_f64(nu));
    };
    if !value.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if !p.has_nonzero_derivative_lanes() {
        return Ok(T::from_f64(value));
    }
    if T::derivative_order() > 2 {
        return TapeScope::rollback_on_err(|| super::Expansion::fixed(value, nu).inverse(p, value));
    }
    let d = W::from_log_product(1., -log_pdf(value, nu));
    let h = -score(value, nu).0 * d * d;
    TapeScope::rollback_on_err(|| {
        let y = T::lift_jet2_fn(&[p], value, |_| d, |_, _| h);
        y.all_lanes_finite()
            .then_some(y)
            .ok_or(MathError::NonFiniteEvaluation)
    })
}
