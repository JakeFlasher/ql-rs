use crate::tridiagonal::solve_tridiagonal;
use ql_ad::Real;

pub trait Interpolator1D<T: Real>: Send + Sync {
    fn eval(&self, x: T) -> T;
    fn derivative(&self, x: T) -> T;
}

/// Input failures for interpolation nodes.  The infallible constructors remain
/// as compatibility adapters, while `try_new` is the service-facing boundary.
#[derive(Debug, thiserror::Error, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationError {
    #[error("interpolation requires at least two nodes")]
    TooFewNodes,
    #[error("interpolation x/y node lengths differ")]
    LengthMismatch,
    #[error("interpolation nodes must be finite")]
    NonFiniteNode,
    #[error("interpolation x nodes must be strictly increasing")]
    NonIncreasingNodes,
    #[error("log-interpolation y nodes must be strictly positive")]
    NonPositiveNode,
    #[error("interpolation parameter out of valid range")]
    InvalidParameter,
}

pub(crate) fn validate_nodes_min<T: Real>(
    x: &[f64],
    y: &[T],
    min_nodes: usize,
) -> Result<(), InterpolationError> {
    if x.len() < min_nodes {
        return Err(InterpolationError::TooFewNodes);
    }
    if x.len() != y.len() {
        return Err(InterpolationError::LengthMismatch);
    }
    if x.iter().any(|value| !value.is_finite()) || y.iter().any(|value| !value.all_lanes_finite()) {
        return Err(InterpolationError::NonFiniteNode);
    }
    if x.windows(2).any(|window| window[1] <= window[0]) {
        return Err(InterpolationError::NonIncreasingNodes);
    }
    Ok(())
}

fn validate_nodes<T: Real>(x: &[f64], y: &[T]) -> Result<(), InterpolationError> {
    validate_nodes_min(x, y, 2)
}

#[inline]
pub(crate) fn locate(xs: &[f64], z: f64) -> usize {
    if xs.len() < 2 || z <= xs[0] {
        0
    } else if z >= xs[xs.len() - 1] {
        xs.len() - 2
    } else {
        xs.partition_point(|v| *v <= z)
            .saturating_sub(1)
            .min(xs.len() - 2)
    }
}

pub(crate) fn natural_spline_second_derivs_1d<T: Real>(nodes: &[f64], values: &[T]) -> Vec<T> {
    let n = nodes.len();
    let mut second = vec![T::zero(); n];
    if n > 2 {
        let m = n - 2;
        let mut lo = vec![T::zero(); m.saturating_sub(1)];
        let mut di = vec![T::zero(); m];
        let mut up = vec![T::zero(); m.saturating_sub(1)];
        let mut rhs = vec![T::zero(); m];
        let mut prev_h = nodes[1] - nodes[0];
        let mut prev_sec = (values[1] - values[0]) / prev_h;
        for i in 1..n - 1 {
            let h1 = nodes[i + 1] - nodes[i];
            let sec = (values[i + 1] - values[i]) / h1;
            let j = i - 1;
            if j > 0 {
                lo[j - 1] = T::from_f64(prev_h);
            }
            di[j] = T::from_f64(2.0 * (prev_h + h1));
            if j + 1 < m {
                up[j] = T::from_f64(h1);
            }
            rhs[j] = T::from_f64(6.0) * (sec - prev_sec);
            prev_h = h1;
            prev_sec = sec;
        }
        let mut scratch = vec![T::zero(); m];
        solve_tridiagonal(&lo, &di, &up, &rhs, &mut second[1..n - 1], &mut scratch);
    }
    second
}
#[derive(Debug, Clone, PartialEq)]
pub struct LinearInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    pub flat_extrapolation: bool,
}
impl<T: Real> LinearInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes(&x, &y)?;
        Ok(Self {
            x,
            y,
            flat_extrapolation: false,
        })
    }
    pub fn with_flat_extrapolation(mut self, v: bool) -> Self {
        self.flat_extrapolation = v;
        self
    }
}
impl<T: Real> Interpolator1D<T> for LinearInterpolator<T> {
    fn eval(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len());
        if n < 2 {
            return self.y.first().copied().unwrap_or_else(T::zero);
        }
        let x = &self.x[..n];
        let y = &self.y[..n];
        let i = locate(x, z.val());
        if self.flat_extrapolation && (z.val() < x[0] || z.val() > x[n - 1]) {
            return if z.val() < x[0] {
                y[0]
            } else {
                y.last().copied().unwrap_or_else(T::zero)
            };
        };
        let h = x[i + 1] - x[i];
        y[i] + (z - T::from_f64(x[i])) * (y[i + 1] - y[i]) / h
    }
    fn derivative(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len());
        if n < 2 {
            return T::zero();
        }
        let x = &self.x[..n];
        let y = &self.y[..n];
        let i = locate(x, z.val());
        if self.flat_extrapolation && (z.val() < x[0] || z.val() > x[n - 1]) {
            T::zero()
        } else {
            (y[i + 1] - y[i]) / (x[i + 1] - x[i])
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct LogLinearInterpolator<T: Real> {
    pub inner: LinearInterpolator<T>,
}
impl<T: Real> LogLinearInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes(&x, &y)?;
        if y.iter().any(|value| value.val() <= 0.0) {
            return Err(InterpolationError::NonPositiveNode);
        }
        let log_y: Vec<_> = y.into_iter().map(|value| value.ln()).collect();
        Ok(Self {
            inner: LinearInterpolator {
                x,
                y: log_y,
                flat_extrapolation: false,
            },
        })
    }
}
impl<T: Real> Interpolator1D<T> for LogLinearInterpolator<T> {
    fn eval(&self, z: T) -> T {
        self.inner.eval(z).exp()
    }
    fn derivative(&self, z: T) -> T {
        let e = self.inner.eval(z).exp();
        e * self.inner.derivative(z)
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct FlatForwardInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub log_y: Vec<T>,
}
impl<T: Real> FlatForwardInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes(&x, &y)?;
        if y.iter().any(|value| value.val() <= 0.0) {
            return Err(InterpolationError::NonPositiveNode);
        }
        Ok(Self {
            x,
            log_y: y.into_iter().map(|value| value.ln()).collect(),
        })
    }
}
impl<T: Real> Interpolator1D<T> for FlatForwardInterpolator<T> {
    fn eval(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.log_y.len());
        if n < 2 {
            return self.log_y.first().copied().unwrap_or_else(T::zero).exp();
        }
        let x = &self.x[..n];
        let log_y = &self.log_y[..n];
        let i = locate(x, z.val());
        let slope = (log_y[i + 1] - log_y[i]) / (x[i + 1] - x[i]);
        (log_y[i] + (z - T::from_f64(x[i])) * slope).exp()
    }
    fn derivative(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.log_y.len());
        if n < 2 {
            return T::zero();
        }
        let x = &self.x[..n];
        let log_y = &self.log_y[..n];
        let i = locate(x, z.val());
        let slope = (log_y[i + 1] - log_y[i]) / (x[i + 1] - x[i]);
        slope * (log_y[i] + (z - T::from_f64(x[i])) * slope).exp()
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct MonotoneCubicInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    pub slopes: Vec<T>,
}
impl<T: Real> MonotoneCubicInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes(&x, &y)?;
        let n = x.len();
        let mut sec = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            sec.push((y[i + 1] - y[i]) / (x[i + 1] - x[i]));
        }
        let mut m = vec![T::zero(); n];
        m[0] = sec[0];
        m[n - 1] = sec[n - 2];
        for i in 1..n - 1 {
            m[i] = if sec[i - 1].val() * sec[i].val() <= 0.0 {
                T::zero()
            } else {
                (sec[i - 1] + sec[i]) * 0.5
            };
        }
        for i in 0..n - 1 {
            if sec[i].val() == 0.0 {
                m[i] = T::zero();
                m[i + 1] = T::zero();
            } else {
                let a = m[i] / sec[i];
                let b = m[i + 1] / sec[i];
                let s = a * a + b * b;
                if s.val() > 9.0 {
                    let t = T::from_f64(3.0) / s.sqrt();
                    m[i] = t * a * sec[i];
                    m[i + 1] = t * b * sec[i];
                }
            }
        }
        Ok(Self { x, y, slopes: m })
    }
}
impl<T: Real> Interpolator1D<T> for MonotoneCubicInterpolator<T> {
    fn eval(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len()).min(self.slopes.len());
        if n < 2 {
            return self.y.first().copied().unwrap_or_else(T::zero);
        }
        let x = &self.x[..n];
        let y = &self.y[..n];
        let slopes = &self.slopes[..n];
        let i = locate(x, z.val());
        let h = x[i + 1] - x[i];
        let t = (z - T::from_f64(x[i])) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = T::from_f64(2.0) * t3 - T::from_f64(3.0) * t2 + T::one();
        let h10 = t3 - T::from_f64(2.0) * t2 + t;
        let h01 = -T::from_f64(2.0) * t3 + T::from_f64(3.0) * t2;
        let h11 = t3 - t2;
        h00 * y[i] + h10 * (slopes[i] * h) + h01 * y[i + 1] + h11 * (slopes[i + 1] * h)
    }
    fn derivative(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len()).min(self.slopes.len());
        if n < 2 {
            return T::zero();
        }
        let x = &self.x[..n];
        let y = &self.y[..n];
        let slopes = &self.slopes[..n];
        let i = locate(x, z.val());
        let h = x[i + 1] - x[i];
        let t = (z - T::from_f64(x[i])) / h;
        let t2 = t * t;
        let a = (T::from_f64(6.0) * t2 - T::from_f64(6.0) * t) * y[i]
            + (T::from_f64(3.0) * t2 - T::from_f64(4.0) * t + T::one()) * (slopes[i] * h)
            + (-T::from_f64(6.0) * t2 + T::from_f64(6.0) * t) * y[i + 1]
            + (T::from_f64(3.0) * t2 - T::from_f64(2.0) * t) * (slopes[i + 1] * h);
        a / h
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct NaturalCubicSpline<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    pub second: Vec<T>,
}
impl<T: Real> NaturalCubicSpline<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes(&x, &y)?;
        let second = natural_spline_second_derivs_1d(&x, &y);
        Ok(Self { x, y, second })
    }
}
impl<T: Real> Interpolator1D<T> for NaturalCubicSpline<T> {
    fn eval(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len()).min(self.second.len());
        if n < 2 {
            return self.y.first().copied().unwrap_or_else(T::zero);
        }
        let x = &self.x[..n];
        let y = &self.y[..n];
        let second = &self.second[..n];
        let i = locate(x, z.val());
        let h = x[i + 1] - x[i];
        let a = (T::from_f64(x[i + 1]) - z) / h;
        let b = (z - T::from_f64(x[i])) / h;
        a * y[i]
            + b * y[i + 1]
            + ((a * a * a - a) * second[i] + (b * b * b - b) * second[i + 1]) * (h * h / 6.0)
    }
    fn derivative(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len()).min(self.second.len());
        if n < 2 {
            return T::zero();
        }
        let x = &self.x[..n];
        let y = &self.y[..n];
        let second = &self.second[..n];
        let i = locate(x, z.val());
        let h = x[i + 1] - x[i];
        let a = (T::from_f64(x[i + 1]) - z) / h;
        let b = (z - T::from_f64(x[i])) / h;
        (y[i + 1] - y[i]) / h
            + ((-T::from_f64(3.0) * a * a + T::one()) * second[i]
                + (T::from_f64(3.0) * b * b - T::one()) * second[i + 1])
                * h
                / 6.0
    }
}
