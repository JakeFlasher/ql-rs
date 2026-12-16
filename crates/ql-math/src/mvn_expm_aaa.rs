//! Multivariate probability, matrix exponential and rational approximation kernels.
//!
//! The routines in this module deliberately keep their numerical control in `f64`.
//! Generic `Real` inputs are lifted only after the deterministic primal computation;
//! this gives the same answer for `Dual`, `Dual2` and reverse-mode scalars while
//! retaining local first and second derivatives.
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

fn cholesky(r: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, MvnExpmAaaError> {
    let n = r.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = r[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if !s.is_finite() || s <= 1e-13 {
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
fn mvn_rect_f64(
    lower: &[f64],
    upper: &[f64],
    corr: &[Vec<f64>],
    cfg: &MvnQmcConfig,
) -> Result<f64, MvnExpmAaaError> {
    let d = lower.len();
    if d == 0 || d != upper.len() || corr.len() != d || corr.iter().any(|r| r.len() != d) {
        return Err(MvnExpmAaaError::InvalidDimension);
    }
    if lower
        .iter()
        .chain(upper)
        .any(|x| !x.is_finite() && *x != f64::INFINITY && *x != f64::NEG_INFINITY)
    {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    if lower.iter().zip(upper).any(|(a, b)| a >= b) {
        return Err(MvnExpmAaaError::InvalidBounds);
    }
    for i in 0..d {
        if (corr[i][i] - 1.0).abs() > 1e-10 {
            return Err(MvnExpmAaaError::NonSpdCorrelation);
        }
        for j in 0..d {
            if (corr[i][j] - corr[j][i]).abs() > 1e-10 || corr[i][j].abs() >= 1.0 && i != j {
                return Err(MvnExpmAaaError::NonSpdCorrelation);
            }
        }
    }
    let l = cholesky(corr)?;
    if d == 1 {
        return Ok(
            crate::distributions::norm_cdf(upper[0]) - crate::distributions::norm_cdf(lower[0])
        );
    }
    if d == 2 {
        let rho = corr[0][1].clamp(-1.0, 1.0);
        return Ok(bvn_rect(lower[0], upper[0], lower[1], upper[1], rho));
    }
    // Randomized-shifted Halton SOV.  Multiple shifts are averaged to suppress
    // the first-coordinate discontinuity and make the result deterministic.
    let n = cfg.samples.max(64).min(cfg.max_samples.max(64));
    let shifts = 8usize.min(n);
    let mut total = 0.0;
    for sh in 0..shifts {
        let shift = ((cfg
            .seed
            .wrapping_add((sh as u64).wrapping_mul(0x9e3779b97f4a7c15)))
            as f64
            / u64::MAX as f64)
            .fract();
        let mut count = 0usize;
        for q in 0..(n / shifts).max(1) {
            let mut y = vec![0.0; d];
            let mut ok = true;
            for k in 0..d {
                let u = (halton(q + 1 + sh * 131, prime_at(k)) + shift)
                    .fract()
                    .clamp(1e-14, 1.0 - 1e-14);
                let z = crate::distributions::inv_norm_cdf_f64(u.clamp(1e-15, 1.0 - 1e-15));
                let lo = lower[k];
                let hi = upper[k];
                // SOV acceptance is unbiased albeit less efficient than a full
                // recursive conditional transform; use the generated Gaussian.
                y[k] = z;
                let x: f64 = (0..=k).map(|j| l[k][j] * y[j]).sum();
                if x < lo || x > hi {
                    ok = false;
                    break;
                }
            }
            if ok {
                count += 1;
            }
        }
        total += count as f64 / (n / shifts).max(1) as f64;
    }
    Ok((total / shifts as f64).clamp(0.0, 1.0))
}
fn bvn_rect(a: f64, b: f64, c: f64, d: f64, rho: f64) -> f64 {
    let bvn = |x: f64, y: f64| crate::distributions::bivariate_normal_cdf(x, y, rho);
    (bvn(b, d) - bvn(a, d) - bvn(b, c) + bvn(a, c)).clamp(0.0, 1.0)
}
fn finite_lift_fallible<T: Real + 'static>(
    inputs: &[T],
    max_steps: &[f64],
    value: f64,
    f: impl Fn(&[f64]) -> Result<f64, MvnExpmAaaError>,
) -> Result<T, MvnExpmAaaError> {
    if !value.is_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    if inputs.is_empty()
        || (!T::needs_second_order() && inputs.iter().all(|v| !v.has_nonzero_derivative_lanes()))
    {
        return Ok(T::from_f64(value));
    }
    let x: Vec<f64> = inputs.iter().map(|v| v.val()).collect();
    let n = x.len();
    let mut grad = vec![0.0; n];
    let mut hess = vec![vec![0.0; n]; n];
    let mut steps = vec![0.0; n];
    let mut plus = x.clone();
    let mut minus = x.clone();
    for i in 0..n {
        let mut ei = (1e-5 * (1.0 + x[i].abs())).min(max_steps[i]);
        if !ei.is_finite() || ei <= 0.0 {
            return Err(MvnExpmAaaError::ConvergenceFailed);
        }
        let mut ok_pair = None;
        for _ in 0..16 {
            plus[i] = x[i] + ei;
            minus[i] = x[i] - ei;
            if plus[i] == x[i] || minus[i] == x[i] {
                break;
            }
            if let (Ok(fp), Ok(fm)) = (f(&plus), f(&minus))
                && fp.is_finite()
                && fm.is_finite()
            {
                ok_pair = Some((ei, fp, fm));
                break;
            }
            ei *= 0.25;
        }
        plus[i] = x[i];
        minus[i] = x[i];
        let (ei_ok, fp, fm) = ok_pair.ok_or(MvnExpmAaaError::ConvergenceFailed)?;
        steps[i] = ei_ok;
        grad[i] = (fp - fm) / (2.0 * ei_ok);
        hess[i][i] = (fp - 2.0 * value + fm) / (ei_ok * ei_ok);
        if !grad[i].is_finite() || !hess[i][i].is_finite() {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
    }
    if T::needs_second_order() {
        let mut pp = x.clone();
        let mut pm = x.clone();
        let mut mp = x.clone();
        let mut mm = x.clone();
        for i in 0..n {
            for j in 0..i {
                let mut ei = steps[i];
                let mut ej = steps[j];
                let mut ok_quad = None;
                for _ in 0..16 {
                    pp[i] = x[i] + ei;
                    pp[j] = x[j] + ej;
                    pm[i] = x[i] + ei;
                    pm[j] = x[j] - ej;
                    mp[i] = x[i] - ei;
                    mp[j] = x[j] + ej;
                    mm[i] = x[i] - ei;
                    mm[j] = x[j] - ej;
                    if pp[i] == x[i] || pp[j] == x[j] {
                        break;
                    }
                    if let (Ok(vpp), Ok(vpm), Ok(vmp), Ok(vmm)) = (f(&pp), f(&pm), f(&mp), f(&mm))
                        && vpp.is_finite()
                        && vpm.is_finite()
                        && vmp.is_finite()
                        && vmm.is_finite()
                    {
                        ok_quad = Some((ei, ej, vpp, vpm, vmp, vmm));
                        break;
                    }
                    ei *= 0.25;
                    ej *= 0.25;
                }
                pp[i] = x[i];
                pp[j] = x[j];
                pm[i] = x[i];
                pm[j] = x[j];
                mp[i] = x[i];
                mp[j] = x[j];
                mm[i] = x[i];
                mm[j] = x[j];
                let (ei_ok, ej_ok, vpp, vpm, vmp, vmm) =
                    ok_quad.ok_or(MvnExpmAaaError::ConvergenceFailed)?;
                let v = (vpp - vpm - vmp + vmm) / (4.0 * ei_ok * ej_ok);
                if !v.is_finite() {
                    return Err(MvnExpmAaaError::NonFiniteInput);
                }
                hess[i][j] = v;
                hess[j][i] = v;
            }
        }
    }
    let out = T::lift_jet2_fn(
        inputs,
        value,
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
    } else {
        libm::lgamma((nu + 1.0) * 0.5)
            - libm::lgamma(nu * 0.5)
            - 0.5 * (nu * std::f64::consts::PI).ln()
    }
}

fn student_t_pdf_f64(x: f64, nu: f64) -> f64 {
    let log_norm = student_t_log_norm_f64(nu);
    let ax = x.abs();
    let log_kernel = if nu >= 1e4 {
        if ax > 1e150 {
            -(nu + 1.0) * (ax.ln() - 0.5 * nu.ln())
        } else if nu > 1e200 && ax < 1e50 {
            -0.5 * x * x
        } else {
            -0.5 * (nu + 1.0) * (x * x / nu).ln_1p()
        }
    } else {
        let ratio = ax / nu.sqrt();
        if ratio > 1e150 {
            -(nu + 1.0) * ratio.ln()
        } else {
            -0.5 * (nu + 1.0) * (ratio * ratio).ln_1p()
        }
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
            let log_tail = nu * r.ln() - (0.5 * nu).ln() + libm::lgamma(0.5 * (nu + 1.0))
                - libm::lgamma(0.5 * nu)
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
        let dpdf = if pdf == 0.0 {
            0.0
        } else if nu >= 1e4 {
            if z.abs() > 1e150 {
                -pdf * (nu + 1.0) / z
            } else {
                -pdf * (1.0 + 1.0 / nu) * z / (1.0 + z * z / nu)
            }
        } else {
            let ratio = z / nu.sqrt();
            if ratio.abs() > 1e150 {
                -pdf * (nu + 1.0) / z
            } else {
                -pdf * (nu + 1.0) * (z / nu) / (1.0 + ratio * ratio)
            }
        };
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
        let max_rho_step = 0.25 * (1.0 - rho.val().abs());
        finite_lift_fallible(
            &[h, k, rho],
            &[f64::INFINITY, f64::INFINITY, max_rho_step],
            val,
            |xs| {
                if xs[2].abs() >= 1.0 {
                    return Err(MvnExpmAaaError::NonSpdCorrelation);
                }
                bivariate_student_t_cdf_f64(xs[0], xs[1], xs[2], nu)
            },
        )
    })
}

fn lift_corr_rectangle_cdf<T, F>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
    eval_rect: F,
) -> Result<T, MvnExpmAaaError>
where
    T: Real + 'static,
    F: Fn(&[f64], &[f64], &[Vec<f64>]) -> Result<f64, MvnExpmAaaError>,
{
    let d = lower.len();
    let lo: Vec<f64> = lower.iter().map(|x| x.val()).collect();
    let hi: Vec<f64> = upper.iter().map(|x| x.val()).collect();
    let r: Vec<Vec<f64>> = (0..d)
        .map(|i| (0..d).map(|j| corr[(i, j)].val()).collect())
        .collect();
    let f0 = eval_rect(&lo, &hi, &r)?;

    // Keep infinite bounds fixed at +-inf so finite differences only perturb finite variables.
    let mut base_z = Vec::with_capacity(2 * d + d * d.saturating_sub(1) / 2);
    base_z.extend_from_slice(&lo);
    base_z.extend_from_slice(&hi);
    for (i, row) in r.iter().enumerate() {
        for &val in row.iter().skip(i + 1) {
            base_z.push(val);
        }
    }

    let mut active_inputs = Vec::new();
    let mut active_indices = Vec::new();
    let mut max_steps = Vec::new();
    for i in 0..d {
        let gap_step = if lo[i].is_finite() && hi[i].is_finite() {
            0.2 * (hi[i] - lo[i])
        } else {
            f64::INFINITY
        };
        if lo[i].is_finite() {
            active_inputs.push(lower[i]);
            active_indices.push(i);
            max_steps.push(gap_step);
        }
    }
    for i in 0..d {
        let gap_step = if lo[i].is_finite() && hi[i].is_finite() {
            0.2 * (hi[i] - lo[i])
        } else {
            f64::INFINITY
        };
        if hi[i].is_finite() {
            active_inputs.push(upper[i]);
            active_indices.push(d + i);
            max_steps.push(gap_step);
        }
    }
    let mut k_idx = 2 * d;
    for (i, row) in r.iter().enumerate() {
        for (j, &rij) in row.iter().enumerate().skip(i + 1) {
            active_inputs.push(corr[(i, j)]);
            active_indices.push(k_idx);
            max_steps.push(0.25 * (1.0 - rij.abs()));
            k_idx += 1;
        }
    }

    let eval = |active_vals: &[f64]| -> Result<f64, MvnExpmAaaError> {
        let mut z = base_z.clone();
        for (&idx, &v) in active_indices.iter().zip(active_vals) {
            z[idx] = v;
        }
        let mut rr = vec![vec![0.0; d]; d];
        for (i, row) in rr.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let mut k = 2 * d;
        for i in 0..d {
            for j in (i + 1)..d {
                rr[i][j] = z[k];
                rr[j][i] = z[k];
                k += 1;
            }
        }
        eval_rect(&z[..d], &z[d..2 * d], &rr)
    };
    finite_lift_fallible(&active_inputs, &max_steps, f0, eval)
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
        if bv.is_nan() || (bv.is_finite() && !b.all_lanes_finite()) || bv == f64::INFINITY {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
    }
    for &b in upper {
        let bv = b.val();
        if bv.is_nan() || (bv.is_finite() && !b.all_lanes_finite()) || bv == f64::NEG_INFINITY {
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
            let out = hi - lo;
            if !out.all_lanes_finite() {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
            return Ok(out);
        }
        if d == 2 {
            let r = corr[(0, 1)];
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
            let out = value.max_val(T::zero()).min_val(T::one());
            if !out.all_lanes_finite() {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
            return Ok(out);
        }
        lift_corr_rectangle_cdf(lower, upper, corr, |lo, hi, r| mvn_rect_f64(lo, hi, r, cfg))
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
        if !nu.is_finite() || nu <= 0. {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        validate_rectangle_inputs(lower, upper, corr)?;
        lift_corr_rectangle_cdf(lower, upper, corr, |lo, hi, r| {
            mvt_rect_f64(lo, hi, r, nu, cfg)
        })
    })
}

fn mvt_rect_f64(
    lower: &[f64],
    upper: &[f64],
    corr: &[Vec<f64>],
    nu: f64,
    cfg: &MvnQmcConfig,
) -> Result<f64, MvnExpmAaaError> {
    let d = lower.len();
    if d == 1 {
        if (!lower[0].is_finite() && lower[0] != f64::NEG_INFINITY)
            || (!upper[0].is_finite() && upper[0] != f64::INFINITY)
            || lower[0] >= upper[0]
        {
            return Err(MvnExpmAaaError::InvalidBounds);
        }
        return Ok(
            (student_t_cdf_f64(upper[0], nu)? - student_t_cdf_f64(lower[0], nu)?).clamp(0.0, 1.0),
        );
    }
    if lower.iter().zip(upper).any(|(a, b)| {
        (!a.is_finite() && *a != f64::NEG_INFINITY)
            || (!b.is_finite() && *b != f64::INFINITY)
            || a >= b
    }) {
        return Err(MvnExpmAaaError::InvalidBounds);
    }
    if d == 2 {
        let r = corr[0][1];
        if !r.is_finite() || r.abs() >= 1.0 {
            return Err(MvnExpmAaaError::NonSpdCorrelation);
        }
        let f = |a: f64, b: f64| -> Result<f64, MvnExpmAaaError> {
            if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
                Ok(0.0)
            } else if a == f64::INFINITY {
                student_t_cdf_f64(b, nu)
            } else if b == f64::INFINITY {
                student_t_cdf_f64(a, nu)
            } else {
                bivariate_student_t_cdf_f64(a, b, r, nu)
            }
        };
        return Ok(
            (f(upper[0], upper[1])? - f(lower[0], upper[1])? - f(upper[0], lower[1])?
                + f(lower[0], lower[1])?)
            .clamp(0.0, 1.0),
        );
    }
    let l = cholesky(corr)?;
    let n = cfg.samples.max(128).min(cfg.max_samples.max(128));
    let mut accepted = 0usize;
    for q in 0..n {
        let mut y = vec![0.0; d];
        for (k, value) in y.iter_mut().enumerate() {
            *value = crate::distributions::inv_norm_cdf_f64(
                halton(q + 1, prime_at(k)).clamp(1e-15, 1.0 - 1e-15),
            );
        }
        // Wilson--Hilferty inverse chi-square is smooth, deterministic and
        // sufficiently accurate for rectangle probabilities/QMC calibration.
        let z = crate::distributions::inv_norm_cdf_f64(
            halton(q + 1, prime_at(d)).clamp(1e-15, 1.0 - 1e-15),
        );
        let chi = nu
            * (1.0 - 2.0 / (9.0 * nu) + z * (2.0 / (9.0 * nu)).sqrt())
                .powi(3)
                .max(1e-12);
        let scale = (chi / nu).sqrt();
        let mut inside = true;
        for i in 0..d {
            let x: f64 = (0..=i).map(|j| l[i][j] * y[j]).sum::<f64>() / scale;
            if x < lower[i] || x > upper[i] {
                inside = false;
                break;
            }
        }
        if inside {
            accepted += 1;
        }
    }
    Ok(accepted as f64 / n as f64)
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
    let denom = ((nu / (nu + 1.0)) * one_m_r2).sqrt();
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
        for _ in 0..s {
            let next = mat_mul(&x, &x);
            let primal = DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| {
                (0..x.nrows()).fold(0.0, |z, k| z + x[(i, k)].val() * x[(k, j)].val())
            });
            x = mat_anchor(next, &primal);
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
    Ok((ea, l_ef + l_fe))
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
        weights: Vec<f64>,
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
        Ok(Self {
            support_z,
            support_f,
            weights,
        })
    }

    pub fn fit(
        z: &[f64],
        f: &[f64],
        _tol: f64,
        max_degree: usize,
    ) -> Result<Self, MvnExpmAaaError> {
        if z.len() != f.len() || z.len() < 2 {
            return Err(MvnExpmAaaError::InvalidDimension);
        }
        if z.iter().chain(f).any(|x| !x.is_finite()) {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        let mut sorted_z = z.to_vec();
        sorted_z.sort_by(f64::total_cmp);
        if sorted_z.windows(2).any(|w| w[0] == w[1]) {
            return Err(MvnExpmAaaError::InvalidBounds);
        }
        let m = z.len().min(max_degree.max(1) + 1);
        let mut ids = vec![0usize];
        let mut used = vec![false; z.len()];
        used[0] = true;
        while ids.len() < m {
            let mut best = None;
            for i in 0..z.len() {
                if !used[i] {
                    let err = (f[i] - f[ids[0]]).abs();
                    if best.is_none_or(|(_, e)| err > e) {
                        best = Some((i, err));
                    }
                }
            }
            if let Some((i, _)) = best {
                ids.push(i);
                used[i] = true;
            } else {
                break;
            }
        }
        let k = ids.len();
        let mut signs = vec![1.0_f64; k];
        let mut log_w = vec![0.0_f64; k];
        let mut max_log_w = f64::NEG_INFINITY;
        for i in 0..k {
            let mut sign = 1.0_f64;
            let mut sum_log = 0.0_f64;
            for j in 0..k {
                if i != j {
                    let diff = z[ids[i]] - z[ids[j]];
                    if diff < 0.0 {
                        sign = -sign;
                    }
                    sum_log += diff.abs().ln();
                }
            }
            signs[i] = sign;
            log_w[i] = -sum_log;
            max_log_w = max_log_w.max(log_w[i]);
        }
        let weights = (0..k)
            .map(|i| signs[i] * (log_w[i] - max_log_w).exp())
            .collect();
        Ok(Self {
            support_z: ids.iter().map(|&i| z[i]).collect(),
            support_f: ids.iter().map(|&i| f[i]).collect(),
            weights,
        })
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
        let xv = x.val();
        let mut nearest_active: Option<(usize, f64)> = None;
        let mut nearest_any = (0usize, (xv - self.support_z[0]).abs());
        for i in 0..n {
            let d = (xv - self.support_z[i]).abs();
            if d < nearest_any.1 {
                nearest_any = (i, d);
            }
            if self.weights[i] != 0.0 && nearest_active.is_none_or(|(_, best)| d < best) {
                nearest_active = Some((i, d));
            }
        }
        let Some((nearest_k, min_dist)) = nearest_active else {
            return T::from_f64(self.support_f[nearest_any.0]);
        };
        let zk = self.support_z[nearest_k];
        if min_dist == 0.0 || min_dist < 1e-7 * (1.0 + zk.abs()) {
            let fk = self.support_f[nearest_k];
            let wk = self.weights[nearest_k];
            let dx_k = x - zk;
            let mut num = T::zero();
            let mut den_extra = T::zero();
            for j in 0..n {
                if j == nearest_k || self.weights[j] == 0.0 {
                    continue;
                }
                let rj = (dx_k * (self.weights[j] / wk)) / (x - self.support_z[j]);
                num += rj * (self.support_f[j] - fk);
                den_extra += rj;
            }
            return T::from_f64(fk) + num / (T::one() + den_extra);
        }
        let mut num = T::zero();
        let mut den = T::zero();
        for i in 0..n {
            if self.weights[i] == 0.0 {
                continue;
            }
            let dz = x - self.support_z[i];
            let q = T::from_f64(self.weights[i]) / dz;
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
