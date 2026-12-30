use crate::tridiagonal::solve_tridiagonal;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};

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

pub(crate) fn finite_coefficients<T: Real>(values: Vec<T>) -> Result<Vec<T>, InterpolationError> {
    if values.iter().any(|v| !v.all_lanes_finite()) {
        return Err(InterpolationError::NonFiniteNode);
    }
    Ok(values)
}

fn log_nodes<T: Real>(x: &[f64], y: Vec<T>) -> Result<Vec<T>, InterpolationError> {
    validate_nodes(x, &y)?;
    if y.iter().any(|value| value.val() <= 0.0) {
        return Err(InterpolationError::NonPositiveNode);
    }
    TapeScope::rollback_on_err(|| finite_coefficients(y.into_iter().map(Real::ln).collect()))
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

pub(crate) fn natural_spline_second_derivs_1d<T: Real>(
    nodes: &[f64],
    values: &[T],
) -> Result<Vec<T>, InterpolationError> {
    let n = nodes.len();
    let mut second = vec![T::zero(); n];
    if n > 2 {
        let m = n - 2;
        let mut lo = vec![T::zero(); m.saturating_sub(1)];
        let mut di = vec![T::zero(); m];
        let mut up = vec![T::zero(); m.saturating_sub(1)];
        let mut rhs = vec![T::zero(); m];
        let slope = |i| secant(nodes[i], nodes[i + 1], values[i], values[i + 1]);
        let mut prev_sec = slope(0);
        for i in 1..n - 1 {
            let h0 = nodes[i] - nodes[i - 1];
            let h1 = nodes[i + 1] - nodes[i];
            let sec = slope(i);
            let j = i - 1;
            let diagonal = 2. * (h0 + h1);
            let diff = sec.val() - prev_sec.val();
            let (left, right) = if diagonal.is_normal()
                && (6. * diff).is_finite()
                && sec.all_lanes_finite()
                && prev_sec.all_lanes_finite()
            {
                di[j] = T::from_f64(diagonal);
                rhs[j] = T::from_f64(6.) * (sec - prev_sec);
                (h0, h1)
            } else {
                // Normalize this row before rounding either its width
                // or its second divided difference to binary64.
                let c = ScaledJetCoeff::from_f64;
                let l = c(nodes[i]) - c(nodes[i - 1]);
                let r = c(nodes[i + 1]) - c(nodes[i]);
                let inv = c(0.5) / (l + r);
                let (a, b) = (inv * 6. / l, inv * 6. / r);
                di[j] = T::one();
                rhs[j] = T::sum_products(&[
                    (a, [values[i - 1]]),
                    (-a, [values[i]]),
                    (b, [values[i + 1]]),
                    (-b, [values[i]]),
                ]);
                ((l * inv).to_f64(), (r * inv).to_f64())
            };
            if j > 0 {
                lo[j - 1] = T::from_f64(left);
            }
            if j + 1 < m {
                up[j] = T::from_f64(right);
            }
            prev_sec = sec;
        }
        let mut scratch = vec![T::zero(); m];
        solve_tridiagonal(&lo, &di, &up, &rhs, &mut second[1..n - 1], &mut scratch);
    }
    finite_coefficients(second)
}
#[inline]
fn secant<T: Real>(a: f64, b: f64, left: T, right: T) -> T {
    let h = b - a;
    if h.is_normal() {
        let delta = right - left;
        if delta.all_lanes_finite() {
            return delta / h;
        }
    }
    let c = ScaledJetCoeff::from_f64;
    let inv = c(1.) / (c(b) - c(a));
    T::sum_products(&[(inv, [right]), (-inv, [left])])
}

#[inline]
fn linear_segment<T: Real>(a: f64, b: f64, z: T, left: T, right: T) -> T {
    let width = b - a;
    // Anchor at the final knot when the left ordinate would absorb
    // its value. An active query still carries the segment's slope.
    let (anchor, base) = if z.val() == b || (z.val() - b).abs() < 1e-5 * width {
        (b, right)
    } else {
        (a, left)
    };
    let dx = z.val() - anchor;
    let dy = right.val() - left.val();
    if dx == 0. {
        if !z.has_nonzero_derivative_lanes() {
            return base;
        }
        // Only the ordinate and the query have first-order exposure at
        // a knot. Keep the ordinate dependence of the slope for Hessians.
        if !T::needs_second_order() && !T::has_nested_derivatives() {
            let slope = dy / width;
            if slope.is_normal() || dy == 0. {
                return base + (z - anchor) * slope;
            }
        }
    }
    // A zero offset at a knot still has a live slope. Forming dx*dy
    // before division can discard that slope or a mixed derivative.
    // Likewise, a near-zero crossing can lose the entire query offset.
    let product = dx * dy;
    let ordinary = width.is_normal()
        && product.is_normal()
        && (base.val() + product / width).abs() > 1e-8 * base.val().abs();
    if ordinary {
        let result = base + (z - anchor) * (right - left) / width;
        if result.all_lanes_finite() {
            return result;
        }
    } else if dy == 0.
        && !left.has_nonzero_derivative_lanes()
        && !right.has_nonzero_derivative_lanes()
        && z.val().is_finite()
    {
        return left;
    }
    let c = ScaledJetCoeff::from_f64;
    let inv = c(1.) / (c(b) - c(a));
    T::sum_products(&[
        (inv, [z, right]),
        (-inv, [z, left]),
        (inv, [T::from_f64(b), left]),
        (-inv, [T::from_f64(a), right]),
    ])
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

    /// Evaluate on a prevalidated increasing grid without constructing a
    /// temporary column. Only the two bracketing ordinates are requested.
    /// The end intervals extend linearly outside the grid.
    pub fn eval_with(x: &[f64], z: T, mut ordinate: impl FnMut(usize) -> T) -> T {
        if x.len() < 2 || z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let i = locate(x, z.val());
        let (a, b) = (x[i], x[i + 1]);
        if !z.has_nonzero_derivative_lanes() {
            if z.val() == a {
                return ordinate(i);
            }
            if z.val() == b {
                return ordinate(i + 1);
            }
        }
        let (left, right) = (ordinate(i), ordinate(i + 1));
        linear_segment(a, b, z, left, right)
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
        if self.flat_extrapolation && (z.val() < x[0] || z.val() > x[n - 1]) {
            return if z.val() < x[0] {
                y[0]
            } else {
                y.last().copied().unwrap_or_else(T::zero)
            };
        };
        Self::eval_with(x, z, |i| y[i])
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
            secant(x[i], x[i + 1], y[i], y[i + 1])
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
        let log_y = log_nodes(&x, y)?;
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
        let log_y = log_nodes(&x, y)?;
        Ok(Self { x, log_y })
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
        LinearInterpolator::eval_with(x, z, |i| log_y[i]).exp()
    }
    fn derivative(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.log_y.len());
        if n < 2 {
            return T::zero();
        }
        let i = locate(&self.x[..n], z.val());
        self.eval(z) * secant(self.x[i], self.x[i + 1], self.log_y[i], self.log_y[i + 1])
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
        let slopes = TapeScope::rollback_on_err(|| Self::node_slopes(&x, &y))?;
        Ok(Self { x, y, slopes })
    }

    fn node_slopes(x: &[f64], y: &[T]) -> Result<Vec<T>, InterpolationError> {
        let n = x.len();
        let mut sec = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let slope = secant(x[i], x[i + 1], y[i], y[i + 1]);
            if !slope.all_lanes_finite() {
                return Err(InterpolationError::NonFiniteNode);
            }
            sec.push(slope);
        }
        // Two nodes define a line even when its zero slope has active derivatives.
        if n == 2 {
            return Ok(vec![sec[0]; 2]);
        }
        let mut m = vec![T::zero(); n];
        m[0] = sec[0];
        m[n - 1] = sec[n - 2];
        for i in 1..n - 1 {
            let (left, right) = (sec[i - 1].val(), sec[i].val());
            m[i] =
                if left == 0. || right == 0. || left.is_sign_positive() != right.is_sign_positive()
                {
                    T::zero()
                } else if (left + right).is_finite() {
                    (sec[i - 1] + sec[i]) * 0.5
                } else {
                    sec[i - 1] * 0.5 + sec[i] * 0.5
                };
        }
        for i in 0..n - 1 {
            if sec[i].val() == 0.0 {
                m[i] = T::zero();
                m[i + 1] = T::zero();
                continue;
            }
            // Only record ratios when the limiter is active. Its direction is
            // unchanged by a common rescaling if the raw norm overflows.
            let u = m[i].val() / sec[i].val();
            let v = m[i + 1].val() / sec[i].val();
            let norm2 = u * u + v * v;
            if norm2 > 9.0 {
                let scale = if norm2.is_finite() {
                    sec[i]
                } else {
                    T::from_f64(
                        m[i].val()
                            .abs()
                            .max(m[i + 1].val().abs())
                            .copysign(sec[i].val()),
                    )
                };
                let a = m[i] / scale;
                let b = m[i + 1] / scale;
                let t = T::from_f64(3.0) / (a * a + b * b).sqrt();
                m[i] = t * a * sec[i];
                m[i + 1] = t * b * sec[i];
            }
        }
        finite_coefficients(m)
    }

    // Factor out the secant on a two-node grid. Slopes can also be
    // supplied independently through the public fields.
    fn on_secant(&self, i: usize, z: T, derivative: bool) -> T {
        let (a, b) = (self.x[i], self.x[i + 1]);
        let (left, right) = (self.y[i], self.y[i + 1]);
        let slope = secant(a, b, left, right);
        let d0 = self.slopes[i] - slope;
        let d1 = self.slopes[i + 1] - slope;
        let linear = if derivative {
            slope
        } else {
            linear_segment(a, b, z, left, right)
        };
        if passive_zero(d0) && passive_zero(d1) {
            return linear;
        }
        let u = linear_segment(a, b, z, T::one(), T::zero());
        let v = linear_segment(a, b, z, T::zero(), T::one());
        if derivative {
            linear + (T::one() - v * 3.) * u * d0 + (v * 3. - 2.) * v * d1
        } else {
            let width = ScaledJetCoeff::from_f64(b) - ScaledJetCoeff::from_f64(a);
            linear + T::sum_products(&[(width, [u, v, u, d0]), (-width, [u, v, v, d1])])
        }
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
        if n == 2 || !h.is_normal() || y[i].val().abs().max(y[i + 1].val().abs()) > f64::MAX / 8. {
            return self.on_secant(i, z, false);
        }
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
        if n == 2 || !h.is_normal() || y[i].val().abs().max(y[i + 1].val().abs()) > f64::MAX / 8. {
            return self.on_secant(i, z, true);
        }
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
        let second = TapeScope::rollback_on_err(|| natural_spline_second_derivs_1d(&x, &y))?;
        Ok(Self { x, y, second })
    }
}
fn passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0. && !x.has_nonzero_derivative_lanes()
}

#[derive(Clone, Copy)]
pub(crate) enum SplineBasisOrder {
    Value,
    FirstDeriv,
    SecondDeriv,
}

impl SplineBasisOrder {
    #[inline]
    pub(crate) fn linear<T: Real>(self, a: f64, b: f64, z: T, l: T, r: T) -> T {
        match self {
            Self::Value => linear_segment(a, b, z, l, r),
            Self::FirstDeriv => secant(a, b, l, r),
            Self::SecondDeriv => T::zero(),
        }
    }

    #[inline]
    pub(crate) fn cell<T: Real>(self, x0: f64, x1: f64, xq: T) -> impl Fn(T, T, T, T) -> T {
        move |y0, y1, m0, m1| {
            if matches!(self, Self::SecondDeriv) {
                return linear_segment(x0, x1, xq, m0, m1);
            }
            let linear = self.linear(x0, x1, xq, y0, y1);
            if (matches!(self, Self::Value)
                && (xq.val() == x0 || xq.val() == x1)
                && !xq.has_nonzero_derivative_lanes())
                || (passive_zero(m0) && passive_zero(m1))
            {
                return linear;
            }
            let h = x1 - x0;
            let (a, b) = if h.is_normal() {
                ((T::from_f64(x1) - xq) / h, (xq - T::from_f64(x0)) / h)
            } else {
                (
                    linear_segment(x0, x1, xq, T::one(), T::zero()),
                    linear_segment(x0, x1, xq, T::zero(), T::one()),
                )
            };
            // a³−a = −ab(1+a). The factored form retains the small
            // curvature correction next to an endpoint.
            if matches!(self, Self::Value) {
                let s = h * h / 6.;
                if s.is_normal() && a.val().abs().max(b.val().abs()) < 1e90 {
                    linear - a * b * ((T::one() + a) * m0 + (T::one() + b) * m1) * s
                } else {
                    let width = ScaledJetCoeff::from_f64(x1) - ScaledJetCoeff::from_f64(x0);
                    let w = width * width / 6.;
                    linear
                        - T::sum_products(&[
                            (w, [a, b, T::one() + a, m0]),
                            (w, [a, b, T::one() + b, m1]),
                        ])
                }
            } else {
                let correction = (T::one() - a * a * 3.) * m0 + (b * b * 3. - T::one()) * m1;
                if h.is_normal() {
                    linear + correction * (h / 6.)
                } else {
                    let w = (ScaledJetCoeff::from_f64(x1) - ScaledJetCoeff::from_f64(x0)) / 6.;
                    linear + T::sum_products(&[(w, [correction])])
                }
            }
        }
    }
}

impl<T: Real> NaturalCubicSpline<T> {
    fn evaluate(&self, z: T, order: SplineBasisOrder) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len()).min(self.second.len());
        if n < 2 {
            return if matches!(order, SplineBasisOrder::Value) {
                self.y.first().copied().unwrap_or_else(T::zero)
            } else {
                T::zero()
            };
        }
        let i = locate(&self.x[..n], z.val());
        order.cell(self.x[i], self.x[i + 1], z)(
            self.y[i],
            self.y[i + 1],
            self.second[i],
            self.second[i + 1],
        )
    }
}
impl<T: Real> Interpolator1D<T> for NaturalCubicSpline<T> {
    fn eval(&self, z: T) -> T {
        self.evaluate(z, SplineBasisOrder::Value)
    }
    fn derivative(&self, z: T) -> T {
        self.evaluate(z, SplineBasisOrder::FirstDeriv)
    }
}
