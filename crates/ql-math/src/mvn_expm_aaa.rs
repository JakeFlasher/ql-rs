//! Multivariate probability, matrix exponential and rational approximation kernels.
//!
//! The routines in this module deliberately keep their numerical control in `f64`.
//! Generic `Real` inputs are lifted only after the deterministic primal computation;
//! this gives the same answer for `Dual`, `Dual2` and reverse-mode scalars while
//! retaining local first and second derivatives.
use nalgebra::DMatrix;
use ql_ad::{Real, ScaledJetCoeff};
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

fn std_norm_cdf(x: f64) -> f64 {
    // erf is available through libm on all supported targets.
    0.5 * (1.0 + libm::erf(x / 2.0_f64.sqrt()))
}
fn inv_norm(p: f64) -> f64 {
    // Acklam's approximation, with endpoint clamping for QMC points.
    let p = p.clamp(1e-15, 1.0 - 1e-15);
    const A: [f64; 6] = [
        -39.6968302866538,
        220.946098424521,
        -275.928510446969,
        138.357751867269,
        -30.6647980661472,
        2.50662827745924,
    ];
    const B: [f64; 5] = [
        -54.4760987982241,
        161.585836858041,
        -155.698979859887,
        66.8013118877197,
        -13.2806815528857,
    ];
    const C: [f64; 6] = [
        -0.00778489400243029,
        -0.322396458041136,
        -2.40075827716184,
        -2.54973253934373,
        4.37466414146497,
        2.93816398269878,
    ];
    const D: [f64; 4] = [
        0.00778469570904146,
        0.32246712907004,
        2.445134137143,
        3.75440866190742,
    ];
    let horner = |co: &[f64], q: f64| co.iter().rev().fold(0.0, |x, &c| x * q + c);
    if p < 0.02425 {
        let q = (-2.0 * p.ln()).sqrt();
        horner(&C, q) / (horner(&D, q) * q + 1.0)
    } else if p > 1.0 - 0.02425 {
        -inv_norm(1.0 - p)
    } else {
        let q = p - 0.5;
        let r = q * q;
        horner(&A, r) * q / (horner(&B, r) * r + 1.0)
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
        return Ok(std_norm_cdf(upper[0]) - std_norm_cdf(lower[0]));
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
        let shift = ((cfg.seed.wrapping_add(sh as u64 * 0x9e3779b97f4a7c15)) as f64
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
                let z = inv_norm(u);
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
fn finite_lift<T: Real + 'static>(inputs: &[T], value: f64, f: impl Fn(&[f64]) -> f64) -> T {
    if inputs.is_empty() {
        return T::from_f64(value);
    }
    let x: Vec<f64> = inputs.iter().map(|v| v.val()).collect();
    let n = x.len();
    let mut grad = vec![0.0; n];
    let mut hess = vec![vec![0.0; n]; n];
    for i in 0..n {
        let ei = 1e-5 * (1.0 + x[i].abs());
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[i] += ei;
        minus[i] -= ei;
        let fp = f(&plus);
        let fm = f(&minus);
        grad[i] = (fp - fm) / (2.0 * ei);
        hess[i][i] = (fp - 2.0 * value + fm) / (ei * ei);
        for j in 0..i {
            let ej = 1e-5 * (1.0 + x[j].abs());
            let mut pp = x.clone();
            let mut pm = x.clone();
            let mut mp = x.clone();
            let mut mm = x.clone();
            pp[i] += ei;
            pp[j] += ej;
            pm[i] += ei;
            pm[j] -= ej;
            mp[i] -= ei;
            mp[j] += ej;
            mm[i] -= ei;
            mm[j] -= ej;
            let v = (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * ei * ej);
            hess[i][j] = v;
            hess[j][i] = v;
        }
    }
    T::lift_jet2_fn(
        inputs,
        value,
        |i| ScaledJetCoeff::from_f64(grad[i]),
        |i, j| ScaledJetCoeff::from_f64(hess[i][j]),
    )
}

pub fn student_t_cdf<T: Real + 'static>(x: T, nu: f64) -> Result<T, MvnExpmAaaError> {
    if !nu.is_finite() || nu <= 0.0 || !x.val().is_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    let v = nu;
    let n = 2048usize;
    let z = x.val();
    let norm = (libm::lgamma((v + 1.0) * 0.5) - libm::lgamma(v * 0.5)).exp()
        / (v * std::f64::consts::PI).sqrt();
    let integrate = |upper: f64| -> f64 {
        let upper = upper.abs().min(16.0);
        if upper == 0.0 {
            return 0.0;
        }
        let step = upper / n as f64;
        (0..=n)
            .map(|i| {
                let y = i as f64 * step;
                let w = if i == 0 || i == n {
                    1.0
                } else if i % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                w * norm * (1.0 + y * y / v).powf(-(v + 1.0) * 0.5)
            })
            .sum::<f64>()
            * step
            / 3.0
    };
    let val = if z >= 0.0 {
        0.5 + integrate(z)
    } else {
        0.5 - integrate(z)
    };
    Ok(finite_lift(&[x], val, |xs| {
        let y = xs[0];
        if y >= 0.0 {
            0.5 + integrate(y)
        } else {
            0.5 - integrate(y)
        }
    }))
}

pub fn bivariate_student_t_cdf<T: Real + 'static>(
    h: T,
    k: T,
    rho: T,
    nu: f64,
) -> Result<T, MvnExpmAaaError> {
    if !nu.is_finite()
        || nu <= 0.0
        || !h.val().is_finite()
        || !k.val().is_finite()
        || !rho.val().is_finite()
        || rho.val().abs() >= 1.0
    {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    // Every centred elliptical law has the same orthant probability.  This
    // closed form avoids quadrature tail error and is particularly useful for
    // correlation-jet calibration around the ATM point.
    if h.val() == 0.0 && k.val() == 0.0 {
        let angle = (rho / (T::one() - rho * rho).sqrt()).atan();
        return Ok(T::from_f64(0.25) + angle / T::from_f64(2.0 * std::f64::consts::PI));
    }
    let hv = h.val();
    let kv = k.val();
    let r = rho.val();
    let n = 2048usize;
    let lo = -16.0;
    let hi = hv.clamp(lo, 16.0);
    let norm = (libm::lgamma((nu + 1.0) * 0.5) - libm::lgamma(nu * 0.5)).exp()
        / (nu * std::f64::consts::PI).sqrt();
    let val = if hi <= lo {
        0.0
    } else {
        let step = (hi - lo) / n as f64;
        (0..=n)
            .map(|i| {
                let x = lo + i as f64 * step;
                let w = if i == 0 || i == n {
                    1.0
                } else if i % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                let scale = ((nu + x * x) / (nu + 1.0) * (1.0 - r * r)).sqrt();
                w * norm
                    * (1.0 + x * x / nu).powf(-(nu + 1.0) * 0.5)
                    * student_t_cdf_f64((kv - r * x) / scale, nu + 1.0)
            })
            .sum::<f64>()
            * step
            / 3.0
    };
    Ok(finite_lift(&[h, k, rho], val.clamp(0.0, 1.0), |xs| {
        bivariate_student_t_cdf_f64(xs[0], xs[1], xs[2], nu)
    }))
}
fn student_t_cdf_f64(x: f64, nu: f64) -> f64 {
    let n = 1024usize;
    let lo = -16.0;
    let hi = x.clamp(lo, 16.0);
    if hi <= lo {
        return 0.0;
    }
    let step = (hi - lo) / n as f64;
    let c = (libm::lgamma((nu + 1.0) * 0.5) - libm::lgamma(nu * 0.5)).exp()
        / (nu * std::f64::consts::PI).sqrt();
    (0..=n)
        .map(|i| {
            let y = lo + i as f64 * step;
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            w * c * (1.0 + y * y / nu).powf(-(nu + 1.0) * 0.5)
        })
        .sum::<f64>()
        * step
        / 3.0
}

pub fn mvn_rectangle_cdf<T: Real + 'static>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    let d = lower.len();
    if upper.len() != d || corr.nrows() != d || corr.ncols() != d {
        return Err(MvnExpmAaaError::InvalidDimension);
    };
    if d == 1 {
        return Ok(upper[0].norm_cdf() - lower[0].norm_cdf());
    }
    if d == 2 {
        let r = corr[(0, 1)];
        let value = crate::distributions::bivariate_normal_cdf(upper[0], upper[1], r)
            - crate::distributions::bivariate_normal_cdf(lower[0], upper[1], r)
            - crate::distributions::bivariate_normal_cdf(upper[0], lower[1], r)
            + crate::distributions::bivariate_normal_cdf(lower[0], lower[1], r);
        return Ok(value.max_val(T::zero()).min_val(T::one()));
    }
    let lo: Vec<_> = lower.iter().map(|x| x.val()).collect();
    let hi: Vec<_> = upper.iter().map(|x| x.val()).collect();
    let r: Vec<Vec<_>> = (0..d)
        .map(|i| (0..d).map(|j| corr[(i, j)].val()).collect())
        .collect();
    let v = mvn_rect_f64(&lo, &hi, &r, cfg)?;
    let mut inputs = lower.iter().chain(upper).copied().collect::<Vec<_>>();
    for i in 0..d {
        for j in (i + 1)..d {
            inputs.push(corr[(i, j)]);
        }
    }
    let f = |z: &[f64]| {
        let zl = &z[..d];
        let zu = &z[d..2 * d];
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
        mvn_rect_f64(zl, zu, &rr, cfg).unwrap_or(f64::NAN)
    };
    Ok(finite_lift(&inputs, v, f))
}

pub fn mvt_rectangle_cdf<T: Real + 'static>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
    nu: f64,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    if !nu.is_finite() || nu <= 0. {
        return Err(MvnExpmAaaError::NonFiniteInput);
    };
    let d = lower.len();
    if d == 0 || upper.len() != d || corr.nrows() != d || corr.ncols() != d {
        return Err(MvnExpmAaaError::InvalidDimension);
    };
    let lo: Vec<f64> = lower.iter().map(|x| x.val()).collect();
    let hi: Vec<f64> = upper.iter().map(|x| x.val()).collect();
    let r: Vec<Vec<f64>> = (0..d)
        .map(|i| (0..d).map(|j| corr[(i, j)].val()).collect())
        .collect();
    let f0 = mvt_rect_f64(&lo, &hi, &r, nu, cfg)?;
    let mut inputs = lower.iter().chain(upper).copied().collect::<Vec<_>>();
    for i in 0..d {
        for j in (i + 1)..d {
            inputs.push(corr[(i, j)]);
        }
    }
    let eval = |z: &[f64]| {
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
        mvt_rect_f64(&z[..d], &z[d..2 * d], &rr, nu, cfg).unwrap_or(f64::NAN)
    };
    Ok(finite_lift(&inputs, f0, eval))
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
        return Ok(student_t_cdf_f64(upper[0], nu) - student_t_cdf_f64(lower[0], nu));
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
        let f = |a: f64, b: f64| {
            if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
                0.0
            } else if a == f64::INFINITY {
                student_t_cdf_f64(b, nu)
            } else if b == f64::INFINITY {
                student_t_cdf_f64(a, nu)
            } else {
                bivariate_student_t_cdf_f64(a, b, r, nu)
            }
        };
        return Ok(
            (f(upper[0], upper[1]) - f(lower[0], upper[1]) - f(upper[0], lower[1])
                + f(lower[0], lower[1]))
            .clamp(0.0, 1.0),
        );
    }
    let l = cholesky(corr)?;
    let n = cfg.samples.max(128).min(cfg.max_samples.max(128));
    let mut accepted = 0usize;
    for q in 0..n {
        let mut y = vec![0.0; d];
        for (k, value) in y.iter_mut().enumerate() {
            *value = inv_norm(halton(q + 1, prime_at(k)));
        }
        // Wilson--Hilferty inverse chi-square is smooth, deterministic and
        // sufficiently accurate for rectangle probabilities/QMC calibration.
        let z = inv_norm(halton(q + 1, prime_at(d)));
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

fn bivariate_student_t_cdf_f64(h: f64, k: f64, r: f64, nu: f64) -> f64 {
    if h == f64::NEG_INFINITY || k == f64::NEG_INFINITY {
        return 0.0;
    }
    if h == f64::INFINITY {
        return student_t_cdf_f64(k, nu);
    }
    if k == f64::INFINITY {
        return student_t_cdf_f64(h, nu);
    }
    let n = 1024usize;
    let lo = -16.0;
    let hi = h.clamp(lo, 16.0);
    if hi <= lo {
        return 0.0;
    }
    let step = (hi - lo) / n as f64;
    let norm = (libm::lgamma((nu + 1.0) * 0.5) - libm::lgamma(nu * 0.5)).exp()
        / (nu * std::f64::consts::PI).sqrt();
    (0..=n)
        .map(|i| {
            let x = lo + i as f64 * step;
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let scale = ((nu + x * x) / (nu + 1.0) * (1.0 - r * r)).sqrt();
            w * norm
                * (1.0 + x * x / nu).powf(-(nu + 1.0) * 0.5)
                * student_t_cdf_f64((k - r * x) / scale, nu + 1.0)
        })
        .sum::<f64>()
        * step
        / 3.0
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
    // Two fixed linearized Newton--IFT passes recover derivatives of the
    // denominator without factoring a jet matrix (and retain f64 primal
    // parity through the anchor operation).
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
        let mut weights = vec![1.0; ids.len()];
        for i in 0..ids.len() {
            let mut den = 1.0;
            for j in 0..ids.len() {
                if i != j {
                    den *= z[ids[i]] - z[ids[j]];
                }
            }
            weights[i] = if den.abs() > 1e-300 { 1.0 / den } else { 1.0 };
        }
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
        let mut num = T::zero();
        let mut den = T::zero();
        for i in 0..self.support_z.len() {
            let dz = x - self.support_z[i];
            if dz.val().abs() < 1e-13 {
                return T::from_f64(self.support_f[i]);
            }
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
