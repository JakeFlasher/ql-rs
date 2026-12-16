//! Anchored cut-HDMR (ANOVA) additive Chebyshev-Lobatto interpolant with DCT-I
//! spectral coefficients and generic `<T: Real>` Clenshaw evaluation.
//!
//! Exact for constant, affine, and separable additive functions
//! $f(x) = f(c) + \sum_{i=1}^M [f_i(x_i) - f(c)]$ up to polynomial degree `degree`
//! (not a full multi-rank tensor-train cross decomposition).
use ql_ad::{Real, TapeScope};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum ChebyshevTtError {
    InvalidDomain,
    DimensionMismatch,
    RankDeficient,
}
impl fmt::Display for ChebyshevTtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ChebyshevTtError {}

#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevTtConfig {
    pub degree: usize,
    pub max_rank: usize,
    pub tolerance: f64,
}
impl Default for ChebyshevTtConfig {
    fn default() -> Self {
        Self {
            degree: 8,
            max_rank: 8,
            tolerance: 1e-10,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevTensorTrain<T = f64> {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub degree: usize,
    pub ranks: Vec<usize>,
    pub cores: Vec<Vec<T>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TtGreekReport<T = f64> {
    pub value: T,
    pub delta: Vec<T>,
    pub cross_gamma: Vec<Vec<T>>,
}

fn dct_type1_chebyshev_coeffs(samples: &[f64]) -> Vec<f64> {
    let d = samples.len() - 1;
    let df = d as f64;
    let pi = std::f64::consts::PI;
    let mut coeffs = vec![0.0_f64; d + 1];
    for (k, ck) in coeffs.iter_mut().enumerate() {
        let gamma_k = if k == 0 || k == d { 2.0 } else { 1.0 };
        let mut sum = 0.0_f64;
        for (j, &yj) in samples.iter().enumerate() {
            let wj = if j == 0 || j == d { 0.5 } else { 1.0 };
            sum += wj * yj * (pi * (k * j) as f64 / df).cos();
        }
        *ck = (2.0 / (df * gamma_k)) * sum;
    }
    coeffs
}

fn chebyshev_derivative_coeffs<T: Real>(a: &[T]) -> Vec<T> {
    let n = a.len();
    if n <= 1 {
        return vec![T::zero()];
    }
    let d = n - 1;
    let mut b = vec![T::zero(); d];
    b[d - 1] = a[d] * (2.0 * d as f64);
    if d >= 2 {
        b[d - 2] = a[d - 1] * (2.0 * (d - 1) as f64);
        for k in (1..=(d - 2)).rev() {
            b[k - 1] = b[k + 1] + a[k] * (2.0 * k as f64);
        }
    }
    b[0] = b[0] * 0.5;
    b
}

fn clenshaw_eval<T: Real>(coeffs: &[T], z: T) -> T {
    if coeffs.is_empty() {
        return T::zero();
    }
    if coeffs.len() == 1 {
        return coeffs[0];
    }
    let two_z = z * 2.0;
    let mut b_k1 = T::zero();
    let mut b_k2 = T::zero();
    for k in (1..coeffs.len()).rev() {
        let b_k = two_z * b_k1 - b_k2 + coeffs[k];
        b_k2 = b_k1;
        b_k1 = b_k;
    }
    z * b_k1 - b_k2 + coeffs[0]
}

impl<T: Real> ChebyshevTensorTrain<T> {
    pub fn from_function<F>(
        lower: &[f64],
        upper: &[f64],
        cfg: &ChebyshevTtConfig,
        f: F,
    ) -> Result<Self, ChebyshevTtError>
    where
        F: Fn(&[f64]) -> f64,
    {
        if lower.is_empty()
            || lower.len() != upper.len()
            || lower
                .iter()
                .zip(upper)
                .any(|(a, b)| !a.is_finite() || !b.is_finite() || a >= b)
        {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        let d = cfg.degree.max(1);
        let mut point: Vec<f64> = lower
            .iter()
            .zip(upper)
            .map(|(&a, &b)| 0.5 * a + 0.5 * b)
            .collect();
        let center_val = f(&point);
        if !center_val.is_finite() {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        let nodes: Vec<f64> = (0..=d)
            .map(|j| (std::f64::consts::PI * j as f64 / d as f64).cos())
            .collect();
        let mut coeff = Vec::with_capacity(lower.len() * (d + 1));
        let mut samples = vec![0.0_f64; d + 1];

        for axis in 0..lower.len() {
            let a = lower[axis];
            let b = upper[axis];
            let mid = 0.5 * a + 0.5 * b;
            let half = 0.5 * b - 0.5 * a;
            for (j, &z) in nodes.iter().enumerate() {
                point[axis] = mid + half * z;
                let y = f(&point);
                if !y.is_finite() {
                    return Err(ChebyshevTtError::InvalidDomain);
                }
                samples[j] = if axis == 0 { y } else { y - center_val };
            }
            point[axis] = mid;
            for c in dct_type1_chebyshev_coeffs(&samples) {
                coeff.push(T::from_f64(c));
            }
        }

        Ok(Self {
            lower: lower.to_vec(),
            upper: upper.to_vec(),
            degree: d,
            ranks: vec![1; lower.len() + 1],
            cores: vec![coeff],
        })
    }

    fn axis_z(&self, axis: usize, x_axis: T) -> T {
        let a = self.lower[axis];
        let b = self.upper[axis];
        let mid = 0.5 * a + 0.5 * b;
        let half = 0.5 * b - 0.5 * a;
        let z = (x_axis - T::from_f64(mid)) / half;
        if z.val() < -1.0 - 4.0 * f64::EPSILON {
            T::from_f64(-1.0)
        } else if z.val() > 1.0 + 4.0 * f64::EPSILON {
            T::from_f64(1.0)
        } else {
            z
        }
    }

    fn validate_bounds(&self) -> Result<(), ChebyshevTtError> {
        if self
            .lower
            .iter()
            .zip(&self.upper)
            .any(|(&a, &b)| !a.is_finite() || !b.is_finite() || a >= b)
        {
            return Err(ChebyshevTtError::InvalidDomain);
        }
        Ok(())
    }

    pub fn evaluate(&self, x: &[T]) -> Result<T, ChebyshevTtError> {
        TapeScope::rollback_on_err(|| {
            let n = self.degree + 1;
            if x.len() != self.lower.len()
                || self.upper.len() != self.lower.len()
                || self.cores.is_empty()
                || self.cores[0].len() != x.len() * n
            {
                return Err(ChebyshevTtError::DimensionMismatch);
            }
            self.validate_bounds()?;
            if x.iter().any(|v| !v.all_lanes_finite()) {
                return Err(ChebyshevTtError::InvalidDomain);
            }
            let mut value = T::zero();
            for (axis, &xi) in x.iter().enumerate() {
                let z = self.axis_z(axis, xi);
                let off = axis * n;
                value += clenshaw_eval(&self.cores[0][off..(off + n)], z);
            }
            if !value.all_lanes_finite() {
                return Err(ChebyshevTtError::InvalidDomain);
            }
            Ok(value)
        })
    }

    pub fn eval_value_delta_gamma(&self, x: &[T]) -> Result<TtGreekReport<T>, ChebyshevTtError> {
        TapeScope::rollback_on_err(|| {
            let n = self.degree + 1;
            let m = x.len();
            if m != self.lower.len()
                || self.upper.len() != self.lower.len()
                || self.cores.is_empty()
                || self.cores[0].len() != m * n
            {
                return Err(ChebyshevTtError::DimensionMismatch);
            }
            self.validate_bounds()?;
            if x.iter().any(|v| !v.all_lanes_finite()) {
                return Err(ChebyshevTtError::InvalidDomain);
            }
            let mut value = T::zero();
            let mut delta = vec![T::zero(); m];
            let mut gamma = vec![vec![T::zero(); m]; m];
            for (axis, &xi) in x.iter().enumerate() {
                let half = 0.5 * self.upper[axis] - 0.5 * self.lower[axis];
                let dz_dx = 1.0 / half;
                let off = axis * n;
                let a = &self.cores[0][off..(off + n)];
                let z = self.axis_z(axis, xi);
                value += clenshaw_eval(a, z);
                if xi.val() >= self.lower[axis] && xi.val() <= self.upper[axis] {
                    let da = chebyshev_derivative_coeffs(a);
                    let d2a = chebyshev_derivative_coeffs(&da);
                    delta[axis] = clenshaw_eval(&da, z) * dz_dx;
                    gamma[axis][axis] = clenshaw_eval(&d2a, z) * (dz_dx * dz_dx);
                }
            }
            if !value.all_lanes_finite()
                || delta.iter().any(|d| !d.all_lanes_finite())
                || gamma.iter().flatten().any(|g| !g.all_lanes_finite())
            {
                return Err(ChebyshevTtError::InvalidDomain);
            }
            Ok(TtGreekReport {
                value,
                delta,
                cross_gamma: gamma,
            })
        })
    }
}
