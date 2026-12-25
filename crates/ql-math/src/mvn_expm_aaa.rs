//! Multivariate probability, matrix exponential and rational approximation kernels.
//!
//! `mvn_rectangle_cdf`, `mvt_rectangle_cdf`, `expm_real`, and `AaaRationalApproximant::evaluate`
//! run generically over `<T: Real>` (using Genz (1992) separation-of-variables QMC for $d \ge 3$
//! and exact univariate/bivariate kernels for $d \le 2$), preserving smooth first- and
//! second-order derivatives across `Dual`, `Dual2`, and reverse-mode `TapeVar`.
use nalgebra::DMatrix;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum MvnExpmAaaError {
    InvalidDimension,
    InvalidBounds,
    NonSpdCorrelation,
    NonFiniteInput,
    ConvergenceFailed,
}
impl fmt::Display for MvnExpmAaaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension => f.write_str("invalid matrix or probability dimension"),
            Self::InvalidBounds => f.write_str("lower bound must be below upper bound"),
            Self::NonSpdCorrelation => f.write_str("correlation matrix is not positive definite"),
            Self::NonFiniteInput => f.write_str("non-finite input"),
            Self::ConvergenceFailed => f.write_str("numerical iteration did not converge"),
        }
    }
}
impl std::error::Error for MvnExpmAaaError {}

#[derive(Clone, Debug, PartialEq)]
pub struct MvnQmcConfig {
    pub samples: usize,
    pub seed: u64,
    pub tolerance: f64,
    pub max_samples: usize,
}
impl Default for MvnQmcConfig {
    fn default() -> Self {
        Self {
            samples: 16_384,
            seed: 0x5eed_5eed,
            tolerance: 2.5e-4,
            max_samples: 262_144,
        }
    }
}
impl MvnQmcConfig {
    pub fn with_samples(samples: usize) -> Self {
        Self {
            samples: samples.max(64),
            ..Self::default()
        }
    }
}

fn halton(mut n: usize, base: usize) -> f64 {
    let mut f = 1.0 / base as f64;
    let mut x = 0.0;
    while n > 0 {
        x += f * (n % base) as f64;
        n /= base;
        f /= base as f64;
    }
    x
}
fn prime_at(i: usize) -> usize {
    const P: [usize; 32] = [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
        97, 101, 103, 107, 109, 113, 127, 131,
    ];
    if i < P.len() {
        return P[i];
    }
    let mut n = 137usize + 2 * (i - P.len());
    loop {
        if (2..=((n as f64).sqrt() as usize)).all(|d| !n.is_multiple_of(d)) {
            return n;
        }
        n += 2;
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn uniform_shift(seed: u64, shift_idx: usize, dim: usize) -> f64 {
    let h = splitmix64(
        seed ^ ((shift_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((dim as u64)
                .wrapping_add(1)
                .wrapping_mul(0x517c_c1b7_2722_0a95)),
    );
    ((h >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

fn cholesky_real<T: Real>(corr: &DMatrix<T>) -> Result<Vec<Vec<T>>, MvnExpmAaaError> {
    let n = corr.nrows();
    let mut l = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = if i == j {
                corr[(i, i)]
            } else {
                (corr[(i, j)] + corr[(j, i)]) * 0.5
            };
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if !s.all_lanes_finite() || s.val() <= 1e-13 {
                    return Err(MvnExpmAaaError::NonSpdCorrelation);
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    Ok(l)
}

#[inline]
fn inv_norm_cdf_sov<T: Real>(p: T) -> T {
    let pv = p.val();
    // Keep inverse-normal jets inside finite binary64 curvature range
    // (at p = 1e-140, |z| ~ 25.25, |z|/phi(z)^2 ~ 2.5e281 << f64::MAX).
    if pv > 1e-140 && pv < 1.0 - 1e-15 {
        crate::distributions::inv_norm_cdf(p)
    } else {
        T::from_f64(crate::distributions::inv_norm_cdf_f64(
            pv.clamp(1e-140, 1.0 - 1e-15),
        ))
    }
}

/// Evaluate one Genz (1992) Separation-of-Variables conditional probability factor
/// over `<T: Real>` for a $d \ge 3$ Gaussian rectangle with lower-triangular Cholesky
/// factor `l`, uniform draws `u` of length `d - 1`, and positive radial scale `scale`.
fn genz_sov_point<T: Real>(
    lower: &[T],
    upper: &[T],
    l: &[Vec<T>],
    u: &[f64],
    scale: f64,
    y_scratch: &mut [T],
) -> T {
    let d = lower.len();
    let mut prod = T::one();
    for k in 0..d {
        let mut s = T::zero();
        for j in 0..k {
            s += l[k][j] * y_scratch[j];
        }
        let l_kk = l[k][k];
        let lo_inf = lower[k].val() == f64::NEG_INFINITY;
        let hi_inf = upper[k].val() == f64::INFINITY;

        let a_k = if lo_inf {
            None
        } else {
            let lo_scaled = if scale == 1.0 {
                lower[k]
            } else {
                lower[k] * scale
            };
            Some((lo_scaled - s) / l_kk)
        };
        let b_k = if hi_inf {
            None
        } else {
            let hi_scaled = if scale == 1.0 {
                upper[k]
            } else {
                upper[k] * scale
            };
            Some((hi_scaled - s) / l_kk)
        };

        // Use upper-tail complement Phi(-a) - Phi(-b) when a_k > 0 to avoid
        // 1 - 1 cancellation and preserve tail derivatives.
        let f_k = if let Some(a) = a_k.filter(|a| a.val() > 0.0) {
            let q_d = (-a).norm_cdf();
            let q_e = match b_k {
                Some(b) => (-b).norm_cdf(),
                None => T::zero(),
            };
            let f = q_d - q_e;
            if f.val() <= 0.0 {
                return T::zero();
            }
            if k + 1 < d {
                let uk = u[k].clamp(1e-12, 1.0 - 1e-12);
                let one_minus_w = q_d - f * uk;
                y_scratch[k] = -inv_norm_cdf_sov(one_minus_w);
            }
            f
        } else {
            let d_k = match a_k {
                Some(a) => a.norm_cdf(),
                None => T::zero(),
            };
            let e_k = match b_k {
                Some(b) => b.norm_cdf(),
                None => T::one(),
            };
            let f = e_k - d_k;
            if f.val() <= 0.0 {
                return T::zero();
            }
            if k + 1 < d {
                let uk = u[k].clamp(1e-12, 1.0 - 1e-12);
                let w = d_k + f * uk;
                y_scratch[k] = inv_norm_cdf_sov(w);
            }
            f
        };
        prod *= f_k;
    }
    prod
}

fn mvt_radial_scale_f64(u0: f64, nu: f64) -> f64 {
    let p = u0.clamp(1e-12, 1.0 - 1e-12);
    if nu == 1.0 {
        return crate::distributions::inv_norm_cdf_f64(0.5 + 0.5 * p).abs();
    }
    if nu == 2.0 {
        return (-(-p).ln_1p()).sqrt();
    }
    if nu < 1e5 {
        let chi2 = crate::copulas_stats_ext::inv_chi_square_cdf(p, nu);
        if chi2.is_finite() && chi2 >= 0.0 {
            return (chi2 / nu).sqrt();
        }
    }
    let z = crate::distributions::inv_norm_cdf_f64(p);
    let t = (1.0 - 2.0 / (9.0 * nu) + z * (2.0 / (9.0 * nu)).sqrt()).max(1e-6);
    t * t.sqrt()
}

fn genz_sov_qmc<T: Real>(
    lower: &[T],
    upper: &[T],
    l: &[Vec<T>],
    nu: Option<f64>,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    let d = lower.len();
    let n = cfg.samples.max(64).min(cfg.max_samples.max(64));
    let shifts = 8_usize;
    let pairs_per_shift = (n / (2 * shifts)).max(1);
    let qmc_dim = if nu.is_some() { d } else { d - 1 };
    let primes: Vec<usize> = (0..qmc_dim).map(prime_at).collect();
    let mut u = vec![0.0_f64; qmc_dim];
    let mut u_anti = vec![0.0_f64; qmc_dim];
    let mut y_scratch = vec![T::zero(); d - 1];
    let mut total = T::zero();

    for sh in 0..shifts {
        let shift_vec: Vec<f64> = (0..qmc_dim)
            .map(|k| uniform_shift(cfg.seed, sh, k))
            .collect();
        let mut shift_sum = T::zero();
        for q in 0..pairs_per_shift {
            for k in 0..qmc_dim {
                let v = (halton(q + 1, primes[k]) + shift_vec[k]).fract();
                u[k] = v;
                u_anti[k] = 1.0 - v;
            }
            if let Some(df) = nu {
                let s1 = mvt_radial_scale_f64(u[0], df);
                let s2 = mvt_radial_scale_f64(u_anti[0], df);
                shift_sum += genz_sov_point(lower, upper, l, &u[1..], s1, &mut y_scratch);
                shift_sum += genz_sov_point(lower, upper, l, &u_anti[1..], s2, &mut y_scratch);
            } else {
                shift_sum += genz_sov_point(lower, upper, l, &u, 1.0, &mut y_scratch);
                shift_sum += genz_sov_point(lower, upper, l, &u_anti, 1.0, &mut y_scratch);
            }
        }
        total += shift_sum / ((2 * pairs_per_shift) as f64);
    }

    let avg = total / (shifts as f64);
    if !avg.all_lanes_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    let out = avg.max_val(T::zero()).min_val(T::one());
    Ok(out)
}
fn bivariate_student_t_jet<T: Real + 'static>(
    h: T,
    k: T,
    rho: T,
    nu: f64,
    val: f64,
) -> Result<T, MvnExpmAaaError> {
    if !val.is_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    let need_d2 = T::needs_second_order();
    let h_act = h.has_nonzero_derivative_lanes();
    let k_act = k.has_nonzero_derivative_lanes();
    let r_act = rho.has_nonzero_derivative_lanes();
    if !need_d2 && !h_act && !k_act && !r_act {
        return Ok(T::from_f64(val));
    }

    let hv = h.val();
    let kv = k.val();
    let r = rho.val();
    let s2 = (1.0 - r) * (1.0 + r);
    let s = s2.sqrt();
    let dh = kv - r * hv;
    let dk = hv - r * kv;
    let sqrt_nu = nu.sqrt();
    let m_h = sqrt_nu.hypot(hv);
    let m_k = sqrt_nu.hypot(kv);

    let g_h = if need_d2 || h_act {
        let th = student_t_pdf_f64(hv, nu);
        if th == 0.0 {
            0.0
        } else {
            let scale_h = if nu >= 1e150 {
                (1.0 + 1.0 / nu).sqrt() / 1.0_f64.hypot(hv / sqrt_nu)
            } else {
                (nu + 1.0).sqrt() / m_h
            };
            th * student_t_cdf_f64((dh * scale_h) / s, nu + 1.0)?
        }
    } else {
        0.0
    };

    let g_k = if need_d2 || k_act {
        let tk = student_t_pdf_f64(kv, nu);
        if tk == 0.0 {
            0.0
        } else {
            let scale_k = if nu >= 1e150 {
                (1.0 + 1.0 / nu).sqrt() / 1.0_f64.hypot(kv / sqrt_nu)
            } else {
                (nu + 1.0).sqrt() / m_k
            };
            tk * student_t_cdf_f64((dk * scale_k) / s, nu + 1.0)?
        }
    } else {
        0.0
    };

    // Exact bivariate Student-t Plackett derivative and joint density:
    //   dT_{2,nu}/drho = (1 / (2*pi*s)) * (1 + Q/nu)^{-nu/2}
    //   f_{2,nu}(h,k;rho) = d^2 T_{2,nu}/(dh dk) = (1 / (2*pi*s)) * (1 + Q/nu)^{-(nu+2)/2}
    // where Q = (h^2 - 2*rho*h*k + k^2) / (1 - rho^2) = h^2 + (k - rho*h)^2 / s^2.
    let (g_rho, f2) = if need_d2 || r_act {
        let (a_q, b_q) = if hv.abs() >= kv.abs() {
            (hv, kv)
        } else {
            (kv, hv)
        };
        let log_inv_2pi_s = -(std::f64::consts::TAU * s).ln();
        let (log_g_rho, log_f2) = if a_q.abs() > 1e300 {
            let a_s = 0.25 * a_q;
            let d_s = 0.25 * b_q - r * a_s;
            let ln_q_root = (a_s * s).hypot(d_s).ln() + 2.0 * std::f64::consts::LN_2 - s.ln();
            let log1p_q = (2.0 * ln_q_root - nu.ln()).max(0.0);
            let half_nu_log = nu * (0.5 * log1p_q);
            (
                log_inv_2pi_s - half_nu_log,
                log_inv_2pi_s - half_nu_log - log1p_q,
            )
        } else {
            let d_q = if hv.abs() >= kv.abs() { dh } else { dk };
            let q_root = a_q.hypot(d_q / s);
            if nu > 1e50 && q_root.is_finite() && q_root < 1e10 {
                let half_q = 0.5 * q_root * q_root;
                (log_inv_2pi_s - half_q, log_inv_2pi_s - half_q)
            } else {
                let log1p_q = log1p_q_over_nu_from_ad(a_q, d_q, s, nu, sqrt_nu);
                let half_nu_log = nu * (0.5 * log1p_q);
                (
                    log_inv_2pi_s - half_nu_log,
                    log_inv_2pi_s - half_nu_log - log1p_q,
                )
            }
        };
        (log_g_rho.exp(), if need_d2 { log_f2.exp() } else { 0.0 })
    } else {
        (0.0, 0.0)
    };

    let grad = [g_h, g_k, g_rho];
    let hess = if need_d2 {
        let sn_mh = sqrt_nu / m_h;
        let uh = hv / m_h;

        let sn_mk = sqrt_nu / m_k;
        let uk = kv / m_k;

        let h_hh = -(if g_h == 0.0 {
            0.0
        } else {
            (sn_mh * sn_mh * g_h) * hv + uh * (g_h / m_h)
        }) - (if f2 == 0.0 {
            0.0
        } else {
            (r * sn_mh * sn_mh + uh * (kv / m_h)) * f2
        });
        let h_kk = -(if g_k == 0.0 {
            0.0
        } else {
            (sn_mk * sn_mk * g_k) * kv + uk * (g_k / m_k)
        }) - (if f2 == 0.0 {
            0.0
        } else {
            (r * sn_mk * sn_mk + (hv / m_k) * uk) * f2
        });
        let h_hk = f2;
        let h_hr = if f2 == 0.0 { 0.0 } else { -(f2 * dk) / s2 };
        let h_kr = if f2 == 0.0 { 0.0 } else { -(f2 * dh) / s2 };
        let h_rr = (if g_rho == 0.0 { 0.0 } else { (r * g_rho) / s2 })
            + (if f2 == 0.0 {
                0.0
            } else {
                ((f2 * (dk / s2)) * dh) / s2
            });
        [[h_hh, h_hk, h_hr], [h_hk, h_kk, h_kr], [h_hr, h_kr, h_rr]]
    } else {
        [[0.0; 3]; 3]
    };

    if !grad.iter().all(|g| g.is_finite())
        || (need_d2 && !hess.iter().flatten().all(|h| h.is_finite()))
    {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    let out = T::lift_jet2_fn(
        &[h, k, rho],
        val,
        |i| ScaledJetCoeff::from_f64(grad[i]),
        |i, j| ScaledJetCoeff::from_f64(hess[i][j]),
    );
    if !out.all_lanes_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    Ok(out)
}

fn student_t_log_norm_f64(nu: f64) -> f64 {
    if nu >= 1e4 {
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

fn student_t_pdf_f64(x: f64, nu: f64) -> f64 {
    let log_norm = student_t_log_norm_f64(nu);
    let ax = x.abs();
    let ratio = ax / nu.sqrt();
    let log_kernel = if ratio > 1e150 {
        -(nu + 1.0) * ratio.ln()
    } else if nu > 1e200 && ax < 1e50 {
        -0.5 * x * x
    } else {
        -0.5 * (nu + 1.0) * (ratio * ratio).ln_1p()
    };
    (log_norm + log_kernel).exp()
}

fn student_t_cdf_f64(x: f64, nu: f64) -> Result<f64, MvnExpmAaaError> {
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
    if ax < 1.5 && ax < sqrt_nu {
        let ratio = ax / sqrt_nu;
        let r2 = ratio * ratio;
        let s = r2 / (1.0 + r2);
        let ib = crate::copulas_stats_ext::try_incomplete_beta_f64(0.5, 0.5 * nu, s)
            .map_err(|_| MvnExpmAaaError::ConvergenceFailed)?;
        let half_ib = 0.5 * ib;
        Ok(if x >= 0.0 {
            (0.5 + half_ib).clamp(0.0, 1.0)
        } else {
            (0.5 - half_ib).clamp(0.0, 1.0)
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

pub fn student_t_cdf<T: Real + 'static>(x: T, nu: f64) -> Result<T, MvnExpmAaaError> {
    TapeScope::rollback_on_err(|| {
        if !nu.is_finite() || nu <= 0.0 || !x.all_lanes_finite() {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        let z = x.val();
        let val = student_t_cdf_f64(z, nu)?;
        if !T::needs_second_order() && !x.has_nonzero_derivative_lanes() {
            return Ok(T::from_f64(val));
        }
        let pdf = student_t_pdf_f64(z, nu);
        let need_d2 = T::needs_second_order();
        let dpdf = if !need_d2 || pdf == 0.0 {
            0.0
        } else {
            let inv_sn = 1.0 / nu.sqrt();
            let ratio = z * inv_sn;
            if ratio.abs() > 1e150 {
                -pdf * (nu + 1.0) / z
            } else if nu >= 1e4 {
                -pdf * (1.0 + 1.0 / nu) * (z / (1.0 + ratio * ratio))
            } else {
                -pdf * ((nu + 1.0) * inv_sn) * (ratio / (1.0 + ratio * ratio))
            }
        };
        if !pdf.is_finite() || (need_d2 && !dpdf.is_finite()) {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        let out = T::lift_jet2_fn(
            &[x],
            val,
            |_| ScaledJetCoeff::from_f64(pdf),
            |_, _| ScaledJetCoeff::from_f64(dpdf),
        );
        if !out.all_lanes_finite() {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        Ok(out)
    })
}

pub fn bivariate_student_t_cdf<T: Real + 'static>(
    h: T,
    k: T,
    rho: T,
    nu: f64,
) -> Result<T, MvnExpmAaaError> {
    TapeScope::rollback_on_err(|| {
        if !nu.is_finite()
            || nu <= 0.0
            || !h.all_lanes_finite()
            || !k.all_lanes_finite()
            || !rho.all_lanes_finite()
            || rho.val().abs() >= 1.0
        {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        if h.val() == 0.0 && k.val() == 0.0 {
            let r = rho.val();
            let one_m_r2 = (1.0 - r) * (1.0 + r);
            let s = one_m_r2.sqrt();
            let val = 0.25 + r.asin() / std::f64::consts::TAU;
            if !T::needs_second_order()
                && !h.has_nonzero_derivative_lanes()
                && !k.has_nonzero_derivative_lanes()
                && !rho.has_nonzero_derivative_lanes()
            {
                return Ok(T::from_f64(val));
            }
            let need_d2 = T::needs_second_order();
            let d_hk = 0.5 * student_t_pdf_f64(0.0, nu);
            let inv_2pi_s = 1.0 / (std::f64::consts::TAU * s);
            let grad = [d_hk, d_hk, inv_2pi_s];
            let d2_diag = -r * inv_2pi_s;
            let d2_rhorho = r * inv_2pi_s / one_m_r2;
            let hess = [
                [d2_diag, inv_2pi_s, 0.0],
                [inv_2pi_s, d2_diag, 0.0],
                [0.0, 0.0, d2_rhorho],
            ];
            if !grad.iter().all(|g| g.is_finite())
                || (need_d2 && !hess.iter().flatten().all(|h| h.is_finite()))
            {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
            let out = T::lift_jet2_fn(
                &[h, k, rho],
                val,
                |i| ScaledJetCoeff::from_f64(grad[i]),
                |i, j| ScaledJetCoeff::from_f64(hess[i][j]),
            );
            if !out.all_lanes_finite() {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
            return Ok(out);
        }
        let val = bivariate_student_t_cdf_f64(h.val(), k.val(), rho.val(), nu)?.clamp(0.0, 1.0);
        bivariate_student_t_jet(h, k, rho, nu, val)
    })
}

fn bound_derivative_lanes_finite<T: Real>(b: T) -> bool {
    if !b.has_nonzero_derivative_lanes() {
        return true;
    }
    TapeScope::probe(|| {
        T::lift_jet2_fn(
            &[b],
            0.0,
            |_| ScaledJetCoeff::from_f64(1.0),
            |_, _| ScaledJetCoeff::ZERO,
        )
        .all_lanes_finite()
    })
}

fn validate_rectangle_inputs<T: Real>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
) -> Result<(), MvnExpmAaaError> {
    let d = lower.len();
    if d == 0 || upper.len() != d || corr.nrows() != d || corr.ncols() != d {
        return Err(MvnExpmAaaError::InvalidDimension);
    }
    for &b in lower {
        let bv = b.val();
        if bv.is_nan()
            || bv == f64::INFINITY
            || (bv.is_finite() && !b.all_lanes_finite())
            || (bv == f64::NEG_INFINITY && !bound_derivative_lanes_finite(b))
        {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
    }
    for &b in upper {
        let bv = b.val();
        if bv.is_nan()
            || bv == f64::NEG_INFINITY
            || (bv.is_finite() && !b.all_lanes_finite())
            || (bv == f64::INFINITY && !bound_derivative_lanes_finite(b))
        {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
    }
    if corr.iter().any(|c| !c.all_lanes_finite()) {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    if lower.iter().zip(upper).any(|(a, b)| a.val() >= b.val()) {
        return Err(MvnExpmAaaError::InvalidBounds);
    }
    for i in 0..d {
        if (corr[(i, i)].val() - 1.0).abs() > 1e-10 {
            return Err(MvnExpmAaaError::NonSpdCorrelation);
        }
        for j in (i + 1)..d {
            let rij = corr[(i, j)].val();
            let rji = corr[(j, i)].val();
            if (rij - rji).abs() > 1e-10 || rij.abs() >= 1.0 {
                return Err(MvnExpmAaaError::NonSpdCorrelation);
            }
        }
    }
    Ok(())
}

pub fn mvn_rectangle_cdf<T: Real + 'static>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    TapeScope::rollback_on_err(|| {
        validate_rectangle_inputs(lower, upper, corr)?;
        let d = lower.len();
        if d == 1 {
            let out = if lower[0].val() > 0.0 {
                let q_lo = (-lower[0]).norm_cdf();
                let q_hi = if upper[0].val() == f64::INFINITY {
                    T::zero()
                } else {
                    (-upper[0]).norm_cdf()
                };
                q_lo - q_hi
            } else {
                let hi = if upper[0].val() == f64::INFINITY {
                    T::one()
                } else {
                    upper[0].norm_cdf()
                };
                let lo = if lower[0].val() == f64::NEG_INFINITY {
                    T::zero()
                } else {
                    lower[0].norm_cdf()
                };
                hi - lo
            };
            if !out.all_lanes_finite() {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
            return Ok(out);
        }
        if d == 2 {
            let r = (corr[(0, 1)] + corr[(1, 0)]) * 0.5;
            let bvn = |a: T, b: T| -> T {
                if a.val() == f64::NEG_INFINITY || b.val() == f64::NEG_INFINITY {
                    T::zero()
                } else if a.val() == f64::INFINITY && b.val() == f64::INFINITY {
                    T::one()
                } else if a.val() == f64::INFINITY {
                    b.norm_cdf()
                } else if b.val() == f64::INFINITY {
                    a.norm_cdf()
                } else {
                    crate::distributions::bivariate_normal_cdf(a, b, r)
                }
            };
            let value = bvn(upper[0], upper[1]) - bvn(lower[0], upper[1]) - bvn(upper[0], lower[1])
                + bvn(lower[0], lower[1]);
            if !value.all_lanes_finite() {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
            let out = value.max_val(T::zero()).min_val(T::one());
            return Ok(out);
        }
        let l = cholesky_real(corr)?;
        genz_sov_qmc(lower, upper, &l, None, cfg)
    })
}

pub fn mvt_rectangle_cdf<T: Real + 'static>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
    nu: f64,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    TapeScope::rollback_on_err(|| {
        if !nu.is_finite() || nu <= 0.0 {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        validate_rectangle_inputs(lower, upper, corr)?;
        let d = lower.len();
        if d == 1 {
            let raw = if lower[0].val() > 0.0 {
                let q_lo = student_t_cdf(-lower[0], nu)?;
                let q_hi = if upper[0].val() == f64::INFINITY {
                    T::zero()
                } else {
                    student_t_cdf(-upper[0], nu)?
                };
                q_lo - q_hi
            } else {
                let hi = if upper[0].val() == f64::INFINITY {
                    T::one()
                } else {
                    student_t_cdf(upper[0], nu)?
                };
                let lo = if lower[0].val() == f64::NEG_INFINITY {
                    T::zero()
                } else {
                    student_t_cdf(lower[0], nu)?
                };
                hi - lo
            };
            if !raw.all_lanes_finite() {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
            let out = raw.max_val(T::zero()).min_val(T::one());
            return Ok(out);
        }
        if d == 2 {
            let r = (corr[(0, 1)] + corr[(1, 0)]) * 0.5;
            let bvt = |a: T, b: T| -> Result<T, MvnExpmAaaError> {
                if a.val() == f64::NEG_INFINITY || b.val() == f64::NEG_INFINITY {
                    Ok(T::zero())
                } else if a.val() == f64::INFINITY && b.val() == f64::INFINITY {
                    Ok(T::one())
                } else if a.val() == f64::INFINITY {
                    student_t_cdf(b, nu)
                } else if b.val() == f64::INFINITY {
                    student_t_cdf(a, nu)
                } else {
                    bivariate_student_t_cdf(a, b, r, nu)
                }
            };
            let value =
                bvt(upper[0], upper[1])? - bvt(lower[0], upper[1])? - bvt(upper[0], lower[1])?
                    + bvt(lower[0], lower[1])?;
            if !value.all_lanes_finite() {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
            let out = value.max_val(T::zero()).min_val(T::one());
            return Ok(out);
        }
        let l = cholesky_real(corr)?;
        genz_sov_qmc(lower, upper, &l, Some(nu), cfg)
    })
}

fn bivariate_student_t_cdf_tanh_sinh_f64(
    h_in: f64,
    k_in: f64,
    r: f64,
    nu: f64,
) -> Result<f64, MvnExpmAaaError> {
    let (h, k) = if h_in <= k_in {
        (h_in, k_in)
    } else {
        (k_in, h_in)
    };
    let sqrt_nu = nu.sqrt();
    let one_m_r2 = ((1.0 - r) * (1.0 + r)).max(0.0);
    let denom = (sqrt_nu / (nu + 1.0).sqrt()) * one_m_r2.sqrt();
    let log_c_sqrt_nu = student_t_log_norm_f64(nu) + 0.5 * nu.ln();

    // Compact substitution x = sqrt(nu) * tan(theta), theta in (-pi/2, atan(h / sqrt(nu))).
    // For large nu > 15, cos^{nu-1}(theta) < exp(-750) outside [-theta_cut, theta_cut].
    let theta_cut = if nu > 15.0 {
        let u = 750.0 / (nu - 1.0);
        let sin_cut = (-(-2.0 * u).exp_m1()).clamp(0.0, 1.0).sqrt();
        sin_cut.asin()
    } else {
        std::f64::consts::FRAC_PI_2
    };
    let lo = -theta_cut;
    let hi_raw = (h / sqrt_nu).atan();
    let hi = hi_raw.min(theta_cut);
    if hi <= lo {
        return Ok(0.0);
    }
    let lo_dist_neg_pi2 = if nu > 15.0 {
        std::f64::consts::FRAC_PI_2 - theta_cut
    } else {
        0.0
    };
    let hi_dist_pos_pi2 = if hi_raw < theta_cut {
        if h > sqrt_nu {
            (sqrt_nu / h).atan()
        } else {
            std::f64::consts::FRAC_PI_2 - hi_raw
        }
    } else {
        std::f64::consts::FRAC_PI_2 - theta_cut
    };

    let integrate_subinterval = |sub_lo: f64,
                                 sub_lo_dist_neg_pi2: f64,
                                 sub_hi: f64,
                                 sub_hi_dist_pos_pi2: f64|
     -> Result<f64, MvnExpmAaaError> {
        if sub_hi <= sub_lo {
            return Ok(0.0);
        }
        let half = 0.5 * (sub_hi - sub_lo);
        let mid = 0.5 * (sub_lo + sub_hi);

        let eval_at =
            |theta: f64, alpha: f64, beta: f64, weight: f64| -> Result<f64, MvnExpmAaaError> {
                if alpha <= 0.0 || beta <= 0.0 || weight <= 0.0 {
                    return Ok(0.0);
                }
                let (cos_t, sin_t, log_cos) = if alpha < 0.5 {
                    let c = alpha.sin();
                    if c <= 0.0 {
                        return Ok(0.0);
                    }
                    (c, -alpha.cos(), c.ln())
                } else if beta < 0.5 {
                    let c = beta.sin();
                    if c <= 0.0 {
                        return Ok(0.0);
                    }
                    (c, beta.cos(), c.ln())
                } else {
                    let s_half = (0.5 * theta).sin();
                    (theta.cos(), theta.sin(), (-2.0 * s_half * s_half).ln_1p())
                };
                let log_wd = (half * weight).ln() + log_c_sqrt_nu + (nu - 1.0) * log_cos;
                if log_wd < -745.0 {
                    return Ok(0.0);
                }
                let wd = log_wd.exp();
                let arg = (k * cos_t - r * sqrt_nu * sin_t) / denom;
                let cdf = student_t_cdf_f64(arg, nu + 1.0)?;
                Ok(wd * cdf)
            };

        let eval_pair = |t: f64| -> Result<Option<f64>, MvnExpmAaaError> {
            let s = std::f64::consts::FRAC_PI_2 * t.sinh();
            if s > 350.0 {
                return Ok(None);
            }
            let exp_neg_2s = (-2.0 * s).exp();
            let one_plus = 1.0 + exp_neg_2s;
            let sech2_s = 4.0 * exp_neg_2s / (one_plus * one_plus);
            let weight = std::f64::consts::FRAC_PI_2 * t.cosh() * sech2_s;
            if weight <= 4.0 * f64::MIN_POSITIVE {
                return Ok(None);
            }
            let delta = 2.0 * exp_neg_2s / one_plus;
            let offset = half * delta;
            if offset <= 0.0 {
                return Ok(None);
            }
            let al = sub_lo_dist_neg_pi2 + offset;
            let br = sub_hi_dist_pos_pi2 + offset;
            let fl = eval_at(sub_lo + offset, al, std::f64::consts::PI - al, weight)?;
            let fr = eval_at(sub_hi - offset, std::f64::consts::PI - br, br, weight)?;
            Ok(Some(fl + fr))
        };

        let mut sum = eval_at(
            mid,
            sub_lo_dist_neg_pi2 + half,
            sub_hi_dist_pos_pi2 + half,
            std::f64::consts::FRAC_PI_2,
        )?;
        let mut j = 1_usize;
        while let Some(pair) = eval_pair(j as f64)? {
            sum += pair;
            if pair <= 0.1 * f64::EPSILON * sum.max(1e-300) && j >= 4 {
                break;
            }
            j += 1;
            if j > 64 {
                break;
            }
        }

        let mut prev_est = sum;
        let mut prev_diff = f64::INFINITY;
        let mut step = 1.0_f64;
        for level in 1..=10_usize {
            step *= 0.5;
            let mut odd_sum = 0.0_f64;
            let mut k_node = 1_usize;
            while let Some(pair) = eval_pair(k_node as f64 * step)? {
                let t = k_node as f64 * step;
                odd_sum += pair;
                let scale_ref = ((sum + odd_sum) * step).max(1e-300);
                if step * pair <= 0.1 * f64::EPSILON * scale_ref && t > 2.0 {
                    break;
                }
                k_node += 2;
                if k_node > (1_usize << (level + 6)) {
                    break;
                }
            }
            sum += odd_sum;
            let est = sum * step;
            let diff = (est - prev_est).abs();
            let err_est = if level >= 2 && prev_diff > 0.0 && diff < prev_diff {
                (diff * diff / prev_diff).max(diff * f64::EPSILON.sqrt())
            } else {
                diff
            };
            if level >= 2 && (err_est <= 1e-12 * est.abs().max(1e-15) || diff == 0.0) {
                return Ok(est);
            }
            prev_diff = diff;
            prev_est = est;
        }
        Ok(prev_est)
    };

    if r != 0.0 {
        let abs_rs = r.abs() * sqrt_nu;
        let k_signed = if r >= 0.0 { k } else { -k };
        let theta_star = k_signed.atan2(abs_rs);
        if theta_star > lo + 1e-12 && theta_star < hi - 1e-12 {
            let (star_dist_neg_pi2, star_dist_pos_pi2) = if k_signed > abs_rs {
                let d_pos = abs_rs.atan2(k_signed);
                (std::f64::consts::PI - d_pos, d_pos)
            } else if k_signed < -abs_rs {
                let d_neg = abs_rs.atan2(-k_signed);
                (d_neg, std::f64::consts::PI - d_neg)
            } else {
                (
                    std::f64::consts::FRAC_PI_2 + theta_star,
                    std::f64::consts::FRAC_PI_2 - theta_star,
                )
            };
            let left = integrate_subinterval(lo, lo_dist_neg_pi2, theta_star, star_dist_pos_pi2)?;
            let right = integrate_subinterval(theta_star, star_dist_neg_pi2, hi, hi_dist_pos_pi2)?;
            return Ok((left + right).clamp(0.0, 1.0));
        }
    }
    Ok(integrate_subinterval(lo, lo_dist_neg_pi2, hi, hi_dist_pos_pi2)?.clamp(0.0, 1.0))
}

#[inline]
fn log1p_q_over_nu_from_ad(a: f64, d: f64, s: f64, nu: f64, sqrt_nu: f64) -> f64 {
    if a == 0.0 && d == 0.0 {
        return 0.0;
    }
    let q_root = a.hypot(d / s);
    if q_root.is_finite() && q_root <= 1e150 * sqrt_nu {
        let rq = q_root / sqrt_nu;
        (rq * rq).ln_1p()
    } else {
        let ln_q_root = if q_root.is_finite() {
            q_root.ln()
        } else {
            (0.25 * a * s).hypot(0.25 * d).ln() + 2.0 * std::f64::consts::LN_2 - s.ln()
        };
        (2.0 * ln_q_root - nu.ln()).max(0.0)
    }
}

fn bivariate_student_t_cdf_plackett_small_nu(
    h_in: f64,
    k_in: f64,
    r: f64,
    nu: f64,
) -> Result<f64, MvnExpmAaaError> {
    let (h, k) = if h_in <= k_in {
        (h_in, k_in)
    } else {
        (k_in, h_in)
    };
    let sqrt_nu = nu.sqrt();
    let plackett_integral = |hh: f64, kk: f64, rr: f64| -> Result<f64, MvnExpmAaaError> {
        let u_hi = (-rr).acos();
        if u_hi <= 0.0 {
            return Ok(0.0);
        }
        let (a, b) = if hh.abs() >= kk.abs() {
            (hh, kk)
        } else {
            (kk, hh)
        };
        let huge = a.abs() > 1e300;
        let (a_sc, b_sc) = if huge { (0.25 * a, 0.25 * b) } else { (a, b) };
        let val = crate::tanh_sinh_integrate(
            |u| {
                let s = u.sin();
                if s <= 0.0 {
                    return 0.0;
                }
                let sin_th = -u.cos();
                let d = if sin_th < 0.0 {
                    let t = (0.5 * u).sin();
                    (b_sc + a_sc) - (2.0 * t * t) * a_sc
                } else {
                    let t = (0.5 * u).cos();
                    (b_sc - a_sc) + (2.0 * t * t) * a_sc
                };
                let log1p_q = if huge {
                    let ln_q_root =
                        (a_sc * s).hypot(d).ln() + 2.0 * std::f64::consts::LN_2 - s.ln();
                    (2.0 * ln_q_root - nu.ln()).max(0.0)
                } else {
                    log1p_q_over_nu_from_ad(a_sc, d, s, nu, sqrt_nu)
                };
                (-nu * (0.5 * log1p_q)).exp() / std::f64::consts::TAU
            },
            0.0,
            u_hi,
            1e-13,
            9,
        )
        .map_err(|_| MvnExpmAaaError::ConvergenceFailed)?;
        Ok(val)
    };

    let raw = if 0.5 * h + 0.5 * k <= 0.0 {
        plackett_integral(h, k, r)?
    } else if r < 0.0 {
        (student_t_cdf_f64(h, nu)? - student_t_cdf_f64(-k, nu)?) + plackett_integral(h, k, r)?
    } else {
        student_t_cdf_f64(h, nu)? - plackett_integral(h, -k, -r)?
    };
    Ok(raw.clamp(0.0, 1.0))
}

fn bivariate_student_t_cdf_f64(h: f64, k: f64, r: f64, nu: f64) -> Result<f64, MvnExpmAaaError> {
    if h.is_nan() || k.is_nan() || !r.is_finite() || !nu.is_finite() || nu <= 0.0 || r.abs() >= 1.0
    {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    if h == f64::NEG_INFINITY || k == f64::NEG_INFINITY {
        return Ok(0.0);
    }
    if h == f64::INFINITY {
        return student_t_cdf_f64(k, nu);
    }
    if k == f64::INFINITY {
        return student_t_cdf_f64(h, nu);
    }
    if h == 0.0 && k == 0.0 {
        return Ok(0.25 + r.asin() / std::f64::consts::TAU);
    }
    if nu < 0.5 {
        return bivariate_student_t_cdf_plackett_small_nu(h, k, r, nu);
    }
    bivariate_student_t_cdf_tanh_sinh_f64(h, k, r, nu)
}

fn mat_mul<T: Real + 'static>(a: &DMatrix<T>, b: &DMatrix<T>) -> DMatrix<T> {
    let n = a.nrows();
    let m = b.ncols();
    let k = a.ncols();
    DMatrix::from_fn(n, m, |i, j| {
        (0..k).fold(T::zero(), |s, q| s + a[(i, q)] * b[(q, j)])
    })
}
fn mat_add<T: Real + 'static>(a: &DMatrix<T>, b: &DMatrix<T>, scale: f64) -> DMatrix<T> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] + b[(i, j)] * scale)
}
fn mat_scale<T: Real + 'static>(a: &DMatrix<T>, scale: f64) -> DMatrix<T> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * scale)
}
fn mat_anchor<T: Real + 'static>(a: DMatrix<T>, primal: &DMatrix<f64>) -> DMatrix<T> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| {
        T::from_f64(primal[(i, j)]) + (a[(i, j)] - T::from_f64(a[(i, j)].val()))
    })
}
fn pade<T: Real + 'static>(a: &DMatrix<T>) -> (DMatrix<T>, DMatrix<T>) {
    let n = a.nrows();
    let eye = DMatrix::from_fn(n, n, |r, c| if r == c { T::one() } else { T::zero() });
    let a2 = mat_mul(a, a);
    let a4 = mat_mul(&a2, &a2);
    let a6 = mat_mul(&a4, &a2);
    let c0 = 64_764_752_532_480_000.0;
    let c1 = 32_382_376_266_240_000.0;
    let c2 = 7_771_770_303_897_600.0;
    let c3 = 1_187_353_796_428_800.0;
    let c4 = 129_060_195_264_000.0;
    let c5 = 10_559_470_521_600.0;
    let c6 = 670_442_572_800.0;
    let c7 = 33_522_128_640.0;
    let c8 = 1_323_241_920.0;
    let c9 = 40_840_800.0;
    let c10 = 960_960.0;
    let c11 = 16_380.0;
    let c12 = 182.0;
    let c13 = 1.0;
    // U = A [A6(A6*c13 + A4*c11 + A2*c9) + A6*c7 + A4*c5 + A2*c3 + I*c1]
    let inner = mat_add(
        &mat_add(&mat_add(&mat_scale(&a6, c13), &a4, c11), &a2, c9),
        &eye,
        c7,
    );
    let u_inner = mat_add(
        &mat_add(&mat_add(&mat_mul(&a6, &inner), &a4, c5), &a2, c3),
        &eye,
        c1,
    );
    let u = mat_mul(a, &u_inner);
    // V = A6(A6*c12 + A4*c10 + A2*c8) + A6*c6 + A4*c4 + A2*c2 + I*c0
    let v_inner = mat_add(
        &mat_add(&mat_add(&mat_scale(&a6, c12), &a4, c10), &a2, c8),
        &eye,
        c6,
    );
    let v = mat_add(
        &mat_add(&mat_add(&mat_mul(&a6, &v_inner), &a4, c4), &a2, c2),
        &eye,
        c0,
    );
    (u, v)
}
fn expm_generic<T: Real + 'static>(a: &DMatrix<T>) -> Result<DMatrix<T>, MvnExpmAaaError> {
    TapeScope::rollback_on_err(|| {
        if a.nrows() != a.ncols() || a.nrows() == 0 {
            return Err(MvnExpmAaaError::InvalidDimension);
        }
        if a.iter().any(|x| !x.all_lanes_finite()) {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        let norm = a.iter().map(|x| x.val().abs()).fold(0.0, f64::max);
        let s = if norm > 4.25 {
            ((norm / 4.25).log2().ceil() as i32).max(0)
        } else {
            0
        };
        let b = DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * 2f64.powi(-s));
        let (u, v) = pade(&b);
        let p = mat_add(&v, &u, 1.0);
        let q = mat_add(&v, &u, -1.0);
        let q0 = DMatrix::<f64>::from_fn(q.nrows(), q.ncols(), |i, j| q[(i, j)].val());
        let inv = q0.try_inverse().ok_or(MvnExpmAaaError::ConvergenceFailed)?;
        if !inv.iter().all(|v| v.is_finite()) {
            return Err(MvnExpmAaaError::ConvergenceFailed);
        }
        let mut x = DMatrix::from_fn(p.nrows(), p.ncols(), |i, j| {
            (0..p.nrows()).fold(T::zero(), |z, k| z + T::from_f64(inv[(i, k)]) * p[(k, j)])
        });
        let x_primal = DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)].val());
        for _ in 0..2 {
            let residual = mat_add(&p, &mat_mul(&q, &x), -1.0);
            let correction = DMatrix::from_fn(residual.nrows(), residual.ncols(), |i, j| {
                (0..residual.nrows()).fold(T::zero(), |z, k| {
                    z + T::from_f64(inv[(i, k)]) * residual[(k, j)]
                })
            });
            x = mat_anchor(mat_add(&x, &correction, 1.0), &x_primal);
        }
        if !x.iter().all(Real::all_lanes_finite) {
            return Err(MvnExpmAaaError::ConvergenceFailed);
        }
        for _ in 0..s {
            let next = mat_mul(&x, &x);
            let primal = DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| {
                (0..x.nrows()).fold(0.0, |z, k| z + x[(i, k)].val() * x[(k, j)].val())
            });
            x = mat_anchor(next, &primal);
            if !x.iter().all(Real::all_lanes_finite) {
                return Err(MvnExpmAaaError::ConvergenceFailed);
            }
        }
        if !x.iter().all(Real::all_lanes_finite) {
            return Err(MvnExpmAaaError::ConvergenceFailed);
        }
        Ok(x)
    })
}
pub fn expm_pade13(a: &DMatrix<f64>) -> Result<DMatrix<f64>, MvnExpmAaaError> {
    expm_generic(a)
}
pub fn expm_real<T: Real + 'static>(a: &DMatrix<T>) -> Result<DMatrix<T>, MvnExpmAaaError> {
    expm_generic(a)
}
pub fn expm_frechet1(
    a: &DMatrix<f64>,
    e: &DMatrix<f64>,
) -> Result<(DMatrix<f64>, DMatrix<f64>), MvnExpmAaaError> {
    if a.shape() != e.shape() {
        return Err(MvnExpmAaaError::InvalidDimension);
    }
    if a.nrows() == 0 || a.nrows() != a.ncols() {
        return Err(MvnExpmAaaError::InvalidDimension);
    }
    // Block triangular identity: exp([[A,E],[0,A]]) has exp(A) on both
    // diagonal blocks and the exact non-commutative first Frechet derivative
    // in its upper-right block.
    let n = a.nrows();
    let mut block = DMatrix::<f64>::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            block[(i, j)] = a[(i, j)];
            block[(i, n + j)] = e[(i, j)];
            block[(n + i, n + j)] = a[(i, j)];
        }
    }
    let eb = expm_pade13(&block)?;
    let ea = DMatrix::from_fn(n, n, |i, j| eb[(i, j)]);
    let l = DMatrix::from_fn(n, n, |i, j| eb[(i, n + j)]);
    Ok((ea, l))
}
pub fn expm_frechet2(
    a: &DMatrix<f64>,
    e: &DMatrix<f64>,
    f: &DMatrix<f64>,
) -> Result<(DMatrix<f64>, DMatrix<f64>), MvnExpmAaaError> {
    if a.shape() != e.shape() || a.shape() != f.shape() {
        return Err(MvnExpmAaaError::InvalidDimension);
    }
    if a.nrows() == 0 || a.nrows() != a.ncols() {
        return Err(MvnExpmAaaError::InvalidDimension);
    }
    let n = a.nrows();
    let ordered = |first: &DMatrix<f64>, second: &DMatrix<f64>| {
        let mut block = DMatrix::<f64>::zeros(3 * n, 3 * n);
        for i in 0..n {
            for j in 0..n {
                block[(i, j)] = a[(i, j)];
                block[(n + i, n + j)] = a[(i, j)];
                block[(2 * n + i, 2 * n + j)] = a[(i, j)];
                block[(i, n + j)] = first[(i, j)];
                block[(n + i, 2 * n + j)] = second[(i, j)];
            }
        }
        let eb = expm_pade13(&block)?;
        let ea = DMatrix::from_fn(n, n, |i, j| eb[(i, j)]);
        let l = DMatrix::from_fn(n, n, |i, j| eb[(i, 2 * n + j)]);
        Ok::<_, MvnExpmAaaError>((ea, l))
    };
    let (ea, l_ef) = ordered(e, f)?;
    let (_, l_fe) = ordered(f, e)?;
    let total = l_ef + l_fe;
    if !total.iter().all(|v| v.is_finite()) {
        return Err(MvnExpmAaaError::ConvergenceFailed);
    }
    Ok((ea, total))
}

#[inline]
fn scale_pow2(mut x: f64, mut exp: i32) -> f64 {
    while exp > 1020 {
        x *= 2.0_f64.powi(1020);
        exp -= 1020;
    }
    while exp < -1020 {
        x *= 2.0_f64.powi(-1020);
        exp += 1020;
    }
    x * 2.0_f64.powi(exp)
}

#[inline]
fn weight_norm_shift(weights: &[f64]) -> i32 {
    let max_abs = weights
        .iter()
        .map(|w| w.abs())
        .filter(|w| w.is_finite() && *w > 0.0)
        .fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        0
    } else {
        -libm::frexp(max_abs).1
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AaaRationalApproximant {
    pub support_z: Vec<f64>,
    pub support_f: Vec<f64>,
    pub weights: Vec<f64>,
}
impl AaaRationalApproximant {
    pub fn try_new(
        support_z: Vec<f64>,
        support_f: Vec<f64>,
        mut weights: Vec<f64>,
    ) -> Result<Self, MvnExpmAaaError> {
        if support_z.is_empty()
            || support_z.len() != support_f.len()
            || support_z.len() != weights.len()
        {
            return Err(MvnExpmAaaError::InvalidDimension);
        }
        if support_z
            .iter()
            .chain(&support_f)
            .chain(&weights)
            .any(|x| !x.is_finite())
        {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        let mut sorted = support_z.clone();
        sorted.sort_by(f64::total_cmp);
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(MvnExpmAaaError::InvalidBounds);
        }
        let shift = weight_norm_shift(&weights);
        if shift != 0 {
            for w in &mut weights {
                if *w != 0.0 {
                    *w = scale_pow2(*w, shift);
                }
            }
        }
        Ok(Self {
            support_z,
            support_f,
            weights,
        })
    }

    pub fn fit(z: &[f64], f: &[f64], tol: f64, max_degree: usize) -> Result<Self, MvnExpmAaaError> {
        if z.len() != f.len() || z.len() < 2 {
            return Err(MvnExpmAaaError::InvalidDimension);
        }
        if z.iter().chain(f).any(|x| !x.is_finite()) || !tol.is_finite() || tol < 0.0 {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        let mut sorted_z = z.to_vec();
        sorted_z.sort_by(f64::total_cmp);
        if sorted_z.windows(2).any(|w| w[0] == w[1]) {
            return Err(MvnExpmAaaError::InvalidBounds);
        }

        let n = z.len();
        let f_max_abs = f.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let f_mean = if f.iter().all(|&v| v == f[0]) {
            f[0]
        } else if f_max_abs > 0.0 {
            (f.iter().map(|v| v / f_max_abs).sum::<f64>() / n as f64) * f_max_abs
        } else {
            0.0
        };
        let half_scale = if f_max_abs > 0.5 * f64::MAX { 0.5 } else { 1.0 };
        let threshold = tol * f_max_abs;
        let init_threshold = if half_scale == 1.0 {
            threshold
        } else {
            tol * (half_scale * f_max_abs)
        };
        let init_err = f
            .iter()
            .map(|&v| (half_scale * v - half_scale * f_mean).abs())
            .fold(0.0_f64, f64::max);
        if init_err <= init_threshold || max_degree == 0 {
            return Ok(Self {
                support_z: vec![z[0]],
                support_f: vec![f_mean],
                weights: vec![1.0],
            });
        }

        // Initial support maximizes |f[i] - mean(f)| (Nakatsukasa-Sete-Trefethen 2018).
        let first = (0..n)
            .max_by(|&a, &b| {
                (half_scale * f[a] - half_scale * f_mean)
                    .abs()
                    .total_cmp(&(half_scale * f[b] - half_scale * f_mean).abs())
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(0);
        let m_limit = n.min(max_degree.saturating_add(1));
        let mut support_idx = vec![first];
        let mut is_support = vec![false; n];
        is_support[first] = true;
        let mut best: Option<(f64, Self)> = None;

        while support_idx.len() <= m_limit {
            let m = support_idx.len();
            let rem: Vec<usize> = (0..n).filter(|&i| !is_support[i]).collect();
            // Thin SVD requires rows >= cols so the trailing right singular vector exists.
            if rem.len() < m {
                break;
            }
            let support_z: Vec<f64> = support_idx.iter().map(|&i| z[i]).collect();
            let support_f: Vec<f64> = support_idx.iter().map(|&i| f[i]).collect();
            let weights = if m == 1 {
                vec![1.0]
            } else {
                let mut loewner = DMatrix::<f64>::zeros(rem.len(), m);
                let mut max_entry = 0.0_f64;
                let mut all_finite = true;
                'loewner: for (row, &i) in rem.iter().enumerate() {
                    for (col, &j) in support_idx.iter().enumerate() {
                        let df = f[i] - f[j];
                        let dz = z[i] - z[j];
                        let entry = if df.is_finite() && dz.is_finite() {
                            df / dz
                        } else {
                            (0.5 * f[i] - 0.5 * f[j]) / (0.5 * z[i] - 0.5 * z[j])
                        };
                        if !entry.is_finite() {
                            all_finite = false;
                            break 'loewner;
                        }
                        max_entry = max_entry.max(entry.abs());
                        loewner[(row, col)] = entry;
                    }
                }
                if !all_finite || !max_entry.is_finite() {
                    break;
                }
                if max_entry > 0.0 {
                    loewner /= max_entry;
                }
                let svd = loewner
                    .try_svd(false, true, f64::EPSILON * 5.0, 200 * m)
                    .ok_or(MvnExpmAaaError::ConvergenceFailed)?;
                let Some(v_t) = svd.v_t else {
                    return Err(MvnExpmAaaError::ConvergenceFailed);
                };
                let min_sv_row = svd
                    .singular_values
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(idx, _)| idx)
                    .unwrap_or(m - 1);
                let w: Vec<f64> = (0..m).map(|c| v_t[(min_sv_row, c)]).collect();
                if w.iter().any(|v| !v.is_finite()) || w.iter().all(|&v| v == 0.0) {
                    return Err(MvnExpmAaaError::ConvergenceFailed);
                }
                w
            };

            let candidate = Self {
                support_z,
                support_f,
                weights,
            };
            // Measure residual over all sample nodes so zero-weight support drops are detected.
            let mut max_err = 0.0_f64;
            let mut best_next: Option<(usize, f64)> = None;
            for i in 0..n {
                let val = candidate.eval_f64(z[i]);
                let err = if val.is_finite() {
                    (f[i] - val).abs()
                } else {
                    f64::INFINITY
                };
                if err > max_err {
                    max_err = err;
                }
                if !is_support[i]
                    && best_next.is_none_or(|(prev_i, prev_e)| {
                        err.total_cmp(&prev_e).then_with(|| prev_i.cmp(&i)).is_gt()
                    })
                {
                    best_next = Some((i, err));
                }
            }
            if max_err.is_finite() && best.as_ref().is_none_or(|(be, _)| max_err < *be) {
                best = Some((max_err, candidate.clone()));
            }
            if max_err <= threshold {
                return Ok(candidate);
            }
            if support_idx.len() >= m_limit {
                break;
            }
            let Some((next_i, _)) = best_next else {
                break;
            };
            support_idx.push(next_i);
            is_support[next_i] = true;
        }

        if let Some((best_err, approx)) = &best
            && *best_err <= threshold
        {
            return Ok(approx.clone());
        }
        // Only fall back to full-node barycentric Lagrange on genuinely small grids
        // where `rem.len() < m` starves rational degrees of freedom, avoiding Runge
        // blow-up on larger grids when a valid AAA rational fit already exists.
        if m_limit == n && (n <= 12 || best.is_none()) {
            let mut signs = vec![1.0_f64; n];
            let mut log_w = vec![0.0_f64; n];
            let mut max_log_w = f64::NEG_INFINITY;
            for i in 0..n {
                let mut sign = 1.0_f64;
                let mut sum_log = 0.0_f64;
                for j in 0..n {
                    if i != j {
                        let diff = z[i] - z[j];
                        let (signed_diff, log_abs_diff) = if diff.is_finite() {
                            (diff, diff.abs().ln())
                        } else {
                            let half_diff = 0.5 * z[i] - 0.5 * z[j];
                            (half_diff, half_diff.abs().ln() + std::f64::consts::LN_2)
                        };
                        if signed_diff < 0.0 {
                            sign = -sign;
                        }
                        sum_log += log_abs_diff;
                    }
                }
                signs[i] = sign;
                log_w[i] = -sum_log;
                max_log_w = max_log_w.max(log_w[i]);
            }
            let weights: Vec<f64> = (0..n)
                .map(|i| signs[i] * (log_w[i] - max_log_w).exp())
                .collect();
            if weights.iter().all(|w| w.is_finite()) && weights.iter().any(|&w| w != 0.0) {
                let lag_candidate = Self {
                    support_z: z.to_vec(),
                    support_f: f.to_vec(),
                    weights,
                };
                let lag_err = (0..n)
                    .map(|i| {
                        let val = lag_candidate.eval_f64(z[i]);
                        if val.is_finite() {
                            (f[i] - val).abs()
                        } else {
                            f64::INFINITY
                        }
                    })
                    .fold(0.0_f64, f64::max);
                if lag_err.is_finite() && best.as_ref().is_none_or(|(be, _)| lag_err < *be) {
                    return Ok(lag_candidate);
                }
            }
        }

        best.map(|(_, approx)| approx)
            .ok_or(MvnExpmAaaError::ConvergenceFailed)
    }
    pub fn new(z: &[f64], f: &[f64]) -> Result<Self, MvnExpmAaaError> {
        Self::fit(z, f, 1e-12, z.len().saturating_sub(1))
    }
    pub fn evaluate<T: Real + 'static>(&self, x: T) -> T {
        let n = self
            .support_z
            .len()
            .min(self.support_f.len())
            .min(self.weights.len());
        if n == 0 {
            return T::zero();
        }
        let w_shift = weight_norm_shift(&self.weights[..n]);
        let weight_at = |i: usize| -> f64 {
            let w = self.weights[i];
            if w_shift == 0 || w == 0.0 {
                w
            } else {
                scale_pow2(w, w_shift)
            }
        };
        let xv = x.val();
        let dist_key = |z_i: f64| -> (bool, f64) {
            let d = (xv - z_i).abs();
            if d.is_finite() {
                (false, d)
            } else {
                (true, (0.5 * xv - 0.5 * z_i).abs())
            }
        };
        let mut nearest_active: Option<(usize, (bool, f64))> = None;
        let mut active_count = 0usize;
        let mut nearest_any = (0usize, dist_key(self.support_z[0]));
        for (i, &z_i) in self.support_z.iter().enumerate().take(n) {
            let d = dist_key(z_i);
            if d < nearest_any.1 {
                nearest_any = (i, d);
            }
            if weight_at(i) != 0.0 {
                active_count += 1;
                if nearest_active.is_none_or(|(_, best)| d < best) {
                    nearest_active = Some((i, d));
                }
            }
        }
        let Some((nearest_k, (dist_inf, min_dist))) = nearest_active else {
            let base = T::from_f64(self.support_f[nearest_any.0]);
            return if x.all_lanes_finite() {
                base
            } else {
                base + x * 0.0
            };
        };
        if active_count == 1 {
            let base = T::from_f64(self.support_f[nearest_k]);
            return if x.all_lanes_finite() {
                base
            } else {
                base + x * 0.0
            };
        }
        let zk = self.support_z[nearest_k];
        if !dist_inf && (min_dist == 0.0 || min_dist < 1e-7 * (1.0 + zk.abs())) {
            let fk = self.support_f[nearest_k];
            let wk = weight_at(nearest_k);
            let dx_k = x - zk;
            let mut num = T::zero();
            let mut den_extra = T::zero();
            for j in 0..n {
                let wj = weight_at(j);
                if j == nearest_k || wj == 0.0 {
                    continue;
                }
                let dz_j = x - self.support_z[j];
                let ratio = if dz_j.val().is_finite() || !xv.is_finite() {
                    dx_k / dz_j
                } else {
                    (dx_k * 0.5) / (x * 0.5 - self.support_z[j] * 0.5)
                };
                let rj = ratio * wj;
                let df_j = self.support_f[j] - fk;
                if df_j.is_finite() {
                    num += rj * df_j;
                } else {
                    num += rj * self.support_f[j] - rj * fk;
                }
                den_extra += rj;
            }
            return T::from_f64(fk) + num / (T::from_f64(wk) + den_extra);
        }
        let mut num = T::zero();
        let mut den = T::zero();
        for i in 0..n {
            let wi = weight_at(i);
            if wi == 0.0 {
                continue;
            }
            let dz = x - self.support_z[i];
            let q = if dz.val().is_finite() || !xv.is_finite() {
                T::from_f64(wi) / dz
            } else {
                T::from_f64(0.5 * wi) / (x * 0.5 - self.support_z[i] * 0.5)
            };
            num += q * self.support_f[i];
            den += q;
        }
        num / den
    }
    pub fn eval_f64(&self, x: f64) -> f64 {
        self.evaluate(x).val()
    }
}
pub fn aaa_rational_approximation(
    z: &[f64],
    f: &[f64],
    tol: f64,
    max_degree: usize,
) -> Result<AaaRationalApproximant, MvnExpmAaaError> {
    AaaRationalApproximant::fit(z, f, tol, max_degree)
}
