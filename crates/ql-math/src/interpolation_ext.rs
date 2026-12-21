//! Extended 1D and 2D interpolators matching QuantLib `ql/math/interpolations`.

use crate::interpolation::{
    InterpolationError, Interpolator1D, locate, natural_spline_second_derivs_1d, validate_nodes_min,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::Real;

/// Backward-flat (right-continuous on `(x_i, x_{i+1}]`) 1D interpolator
/// matching `QuantLib::BackwardFlatInterpolation`.
#[derive(Debug, Clone, PartialEq)]
pub struct BackwardFlatInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    primitive_nodes: Vec<T>,
}

impl<T: Real> BackwardFlatInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid backward-flat interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes_min(&x, &y, 1)?;
        let n = x.len();
        let mut primitive_nodes = vec![T::zero(); n];
        for i in 1..n {
            let dx = x[i] - x[i - 1];
            primitive_nodes[i] = primitive_nodes[i - 1] + y[i] * dx;
        }
        Ok(Self {
            x,
            y,
            primitive_nodes,
        })
    }

    pub fn primitive(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len());
        if n == 0 {
            return T::zero();
        }
        if n == 1 {
            return (z - T::from_f64(self.x[0])) * self.y[0];
        }
        if z.val() <= self.x[0] {
            return (z - T::from_f64(self.x[0])) * self.y[0];
        }
        let i = locate(&self.x[..n], z.val());
        let dx = z - T::from_f64(self.x[i]);
        self.primitive_nodes[i] + dx * self.y[i + 1]
    }
}

impl<T: Real> Interpolator1D<T> for BackwardFlatInterpolator<T> {
    fn eval(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len());
        if n == 0 {
            return T::zero();
        }
        if n == 1 || z.val() <= self.x[0] {
            return self.y[0];
        }
        if z.val() >= self.x[n - 1] {
            return self.y[n - 1];
        }
        let i = locate(&self.x[..n], z.val());
        if z.val() == self.x[i] {
            self.y[i]
        } else {
            self.y[i + 1]
        }
    }

    fn derivative(&self, z: T) -> T {
        if z.val().is_nan() {
            T::from_f64(f64::NAN)
        } else {
            T::zero()
        }
    }
}

/// Forward-flat (piecewise-constant right-continuous on `[x_i, x_{i+1})`) 1D interpolator
/// matching `QuantLib::ForwardFlatInterpolation`.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardFlatInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    primitive_nodes: Vec<T>,
}

impl<T: Real> ForwardFlatInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid forward-flat interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes_min(&x, &y, 2)?;
        let n = x.len();
        let mut primitive_nodes = vec![T::zero(); n];
        for i in 1..n {
            let dx = x[i] - x[i - 1];
            primitive_nodes[i] = primitive_nodes[i - 1] + y[i - 1] * dx;
        }
        Ok(Self {
            x,
            y,
            primitive_nodes,
        })
    }

    pub fn primitive(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len());
        if n == 0 {
            return T::zero();
        }
        if n == 1 {
            return (z - T::from_f64(self.x[0])) * self.y[0];
        }
        if z.val() >= self.x[n - 1] {
            return self.primitive_nodes[n - 1] + (z - T::from_f64(self.x[n - 1])) * self.y[n - 1];
        }
        let i = locate(&self.x[..n], z.val());
        let dx = z - T::from_f64(self.x[i]);
        self.primitive_nodes[i] + dx * self.y[i]
    }
}

impl<T: Real> Interpolator1D<T> for ForwardFlatInterpolator<T> {
    fn eval(&self, z: T) -> T {
        if z.val().is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.x.len().min(self.y.len());
        if n == 0 {
            return T::zero();
        }
        if z.val() >= self.x[n - 1] {
            return self.y[n - 1];
        }
        let i = locate(&self.x[..n], z.val());
        self.y[i]
    }

    fn derivative(&self, z: T) -> T {
        if z.val().is_nan() {
            T::from_f64(f64::NAN)
        } else {
            T::zero()
        }
    }
}

fn compute_barycentric_weights(x: &[f64]) -> Result<Vec<f64>, InterpolationError> {
    let n = x.len();
    if n == 0 {
        return Err(InterpolationError::TooFewNodes);
    }
    if n == 1 {
        return Ok(vec![1.0]);
    }
    let span = x[n - 1] - x[0];
    if !span.is_finite() || span <= 0.0 {
        return Err(InterpolationError::NonIncreasingNodes);
    }
    // Compute log|prod_{j != i} (4/(b-a))*(x_i - x_j)| and shift by the median/mean
    // log magnitude so weights never underflow or overflow even at high degree.
    let c_m1 = 4.0 / span;
    let mut log_abs = vec![0.0_f64; n];
    let mut signs = vec![1.0_f64; n];
    for i in 0..n {
        let mut s_log = 0.0;
        let mut sgn = 1.0;
        let xi = x[i];
        for (j, &xj) in x.iter().enumerate() {
            if i != j {
                let d = c_m1 * (xi - xj);
                if d == 0.0 || !d.is_finite() {
                    return Err(InterpolationError::NonIncreasingNodes);
                }
                if d < 0.0 {
                    sgn = -sgn;
                }
                s_log += d.abs().ln();
            }
        }
        log_abs[i] = -s_log;
        signs[i] = sgn;
    }
    let max_log = log_abs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lambda = Vec::with_capacity(n);
    for i in 0..n {
        lambda.push(signs[i] * (log_abs[i] - max_log).exp());
    }
    Ok(lambda)
}

fn nearest_node_and_min_gap(x: &[f64], zv: f64) -> (usize, f64, f64) {
    let n = x.len();
    let mut nearest_idx = 0;
    let mut nearest_dist = (zv - x[0]).abs();
    for (i, &xi) in x.iter().enumerate().skip(1) {
        let d = (zv - xi).abs();
        if d < nearest_dist {
            nearest_dist = d;
            nearest_idx = i;
        }
    }
    let min_gap = if nearest_idx == 0 {
        x[1] - x[0]
    } else if nearest_idx + 1 == n {
        x[n - 1] - x[n - 2]
    } else {
        (x[nearest_idx] - x[nearest_idx - 1]).min(x[nearest_idx + 1] - x[nearest_idx])
    };
    (nearest_idx, nearest_dist, min_gap)
}

fn barycentric_eval_slice<T: Real>(x: &[f64], lambda: &[f64], y: &[T], z: T) -> T {
    if !z.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    let n = x.len();
    if n == 0 {
        return T::zero();
    }
    if n == 1 {
        return y[0];
    }
    // Check whether z.val() is close to any node x_k. Using the desingularized
    // barycentric form P(z) = y_k + [sum_{j != k} r_j(z) (y_j - y_k)] / [1 + sum_{j != k} r_j(z)]
    // with r_j(z) = ((z - x_k) / lambda_k) * (lambda_j / (z - x_j)) eliminates 0/0 while
    // keeping exact Dual and Dual2 jets right at and through x_k.
    let (nearest_idx, nearest_dist, min_gap) = nearest_node_and_min_gap(x, z.val());

    if nearest_dist <= 1e-4 * min_gap {
        let k = nearest_idx;
        let delta = z - T::from_f64(x[k]);
        let inv_lk = 1.0 / lambda[k];
        let mut num = T::zero();
        let mut den = T::one();
        let yk = y[k];
        for j in 0..n {
            if j != k {
                let rj = delta * (lambda[j] * inv_lk) / (z - T::from_f64(x[j]));
                num += rj * (y[j] - yk);
                den += rj;
            }
        }
        yk + num / den
    } else {
        let mut num = T::zero();
        let mut den = T::zero();
        for i in 0..n {
            let alpha = T::from_f64(lambda[i]) / (z - T::from_f64(x[i]));
            num += alpha * y[i];
            den += alpha;
        }
        num / den
    }
}

fn barycentric_deriv_slice<T: Real>(x: &[f64], lambda: &[f64], y: &[T], z: T) -> T {
    if !z.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    let n = x.len();
    if n <= 1 {
        return T::zero();
    }
    let (nearest_idx, nearest_dist, min_gap) = nearest_node_and_min_gap(x, z.val());

    if nearest_dist <= 1e-4 * min_gap {
        let k = nearest_idx;
        let xk = x[k];
        let delta = z - T::from_f64(xk);
        let inv_lk = 1.0 / lambda[k];
        let yk = y[k];
        let mut num = T::zero();
        let mut den = T::one();
        let mut dnum = T::zero();
        let mut dden = T::zero();
        for j in 0..n {
            if j != k {
                let xj = x[j];
                let z_minus_xj = z - T::from_f64(xj);
                let ratio_l = lambda[j] * inv_lk;
                let rj = delta * ratio_l / z_minus_xj;
                // d/dz [(z - x_k)/(z - x_j)] = (x_k - x_j) / (z - x_j)^2
                let drj = T::from_f64(ratio_l * (xk - xj)) / (z_minus_xj * z_minus_xj);
                let dy = y[j] - yk;
                num += rj * dy;
                den += rj;
                dnum += drj * dy;
                dden += drj;
            }
        }
        (dnum * den - num * dden) / (den * den)
    } else {
        let mut num = T::zero();
        let mut den = T::zero();
        let mut dnum = T::zero();
        let mut dden = T::zero();
        for i in 0..n {
            let z_minus_xi = z - T::from_f64(x[i]);
            let alpha = T::from_f64(lambda[i]) / z_minus_xi;
            let dalpha = -alpha / z_minus_xi;
            num += alpha * y[i];
            den += alpha;
            dnum += dalpha * y[i];
            dden += dalpha;
        }
        (dnum * den - num * dden) / (den * den)
    }
}

/// Barycentric Lagrange polynomial interpolator matching `QuantLib::LagrangeInterpolation`
/// (Berrut & Trefethen, SIAM Review 2004).
#[derive(Debug, Clone, PartialEq)]
pub struct LagrangeInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    lambda: Vec<f64>,
}

impl<T: Real> LagrangeInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid Lagrange interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes_min(&x, &y, 2)?;
        let lambda = compute_barycentric_weights(&x)?;
        Ok(Self { x, y, lambda })
    }

    pub fn barycentric_weights(&self) -> &[f64] {
        &self.lambda
    }

    /// Evaluate the interpolant at `z` with an updated `y` vector on the same `x` nodes.
    pub fn eval_with_y(&self, y: &[T], z: T) -> Result<T, InterpolationError> {
        if y.len() != self.x.len() {
            return Err(InterpolationError::LengthMismatch);
        }
        if y.iter().any(|v| !v.all_lanes_finite()) {
            return Err(InterpolationError::NonFiniteNode);
        }
        Ok(barycentric_eval_slice(&self.x, &self.lambda, y, z))
    }
}

impl<T: Real> Interpolator1D<T> for LagrangeInterpolator<T> {
    fn eval(&self, z: T) -> T {
        barycentric_eval_slice(&self.x, &self.lambda, &self.y, z)
    }

    fn derivative(&self, z: T) -> T {
        barycentric_deriv_slice(&self.x, &self.lambda, &self.y, z)
    }
}

/// Chebyshev node family matching `QuantLib::ChebyshevInterpolation::PointsType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChebyshevPointsKind {
    /// Roots of $T_n(x)$: $x_i = -\cos((i + 1/2)\pi / n)$ on $[-1, 1]$.
    FirstKind,
    /// Extrema of $T_{n-1}(x)$ (Chebyshev–Lobatto): $x_i = -\cos(i\pi / (n - 1))$ on $[-1, 1]$.
    SecondKind,
}

/// Barycentric Chebyshev interpolator on $[-1, 1]$ or a general affine interval $[a, b]$,
/// matching `QuantLib::ChebyshevInterpolation`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChebyshevInterpolator<T: Real> {
    x_unit: Vec<f64>,
    lambda: Vec<f64>,
    pub y: Vec<T>,
    pub kind: ChebyshevPointsKind,
    pub a: f64,
    pub b: f64,
}

impl<T: Real> ChebyshevInterpolator<T> {
    /// Chebyshev nodes on `[-1, 1]` in strictly increasing order.
    pub fn nodes(n: usize, kind: ChebyshevPointsKind) -> Vec<f64> {
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![0.0];
        }
        match kind {
            ChebyshevPointsKind::FirstKind => (0..n)
                .map(|i| -((i as f64 + 0.5) * std::f64::consts::PI / n as f64).cos())
                .collect(),
            ChebyshevPointsKind::SecondKind => (0..n)
                .map(|i| -(i as f64 * std::f64::consts::PI / (n - 1) as f64).cos())
                .collect(),
        }
    }

    /// Chebyshev nodes mapped affinely onto `[a, b]`.
    pub fn nodes_on_interval(n: usize, a: f64, b: f64, kind: ChebyshevPointsKind) -> Vec<f64> {
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        Self::nodes(n, kind)
            .into_iter()
            .map(|u| mid + half * u)
            .collect()
    }

    fn unit_weights(n: usize, kind: ChebyshevPointsKind) -> Vec<f64> {
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![1.0];
        }
        match kind {
            ChebyshevPointsKind::FirstKind => (0..n)
                .map(|i| {
                    let sgn = if i % 2 == 0 { 1.0 } else { -1.0 };
                    sgn * ((i as f64 + 0.5) * std::f64::consts::PI / n as f64).sin()
                })
                .collect(),
            ChebyshevPointsKind::SecondKind => (0..n)
                .map(|i| {
                    let sgn = if i % 2 == 0 { 1.0 } else { -1.0 };
                    let edge = if i == 0 || i + 1 == n { 0.5 } else { 1.0 };
                    sgn * edge
                })
                .collect(),
        }
    }

    pub fn new(y: Vec<T>, kind: ChebyshevPointsKind) -> Self {
        Self::try_new(y, kind).expect("valid Chebyshev interpolation values")
    }

    pub fn try_new(y: Vec<T>, kind: ChebyshevPointsKind) -> Result<Self, InterpolationError> {
        Self::try_new_on_interval(-1.0, 1.0, y, kind)
    }

    pub fn try_new_on_interval(
        a: f64,
        b: f64,
        y: Vec<T>,
        kind: ChebyshevPointsKind,
    ) -> Result<Self, InterpolationError> {
        if y.len() < 2 {
            return Err(InterpolationError::TooFewNodes);
        }
        if !a.is_finite() || !b.is_finite() || y.iter().any(|v| !v.all_lanes_finite()) {
            return Err(InterpolationError::NonFiniteNode);
        }
        if b <= a {
            return Err(InterpolationError::NonIncreasingNodes);
        }
        let n = y.len();
        let x_unit = Self::nodes(n, kind);
        let lambda = Self::unit_weights(n, kind);
        Ok(Self {
            x_unit,
            lambda,
            y,
            kind,
            a,
            b,
        })
    }

    pub fn from_function<F: FnMut(f64) -> T>(
        n: usize,
        mut f: F,
        kind: ChebyshevPointsKind,
    ) -> Result<Self, InterpolationError> {
        Self::from_function_on_interval(-1.0, 1.0, n, &mut f, kind)
    }

    pub fn from_function_on_interval<F: FnMut(f64) -> T>(
        a: f64,
        b: f64,
        n: usize,
        mut f: F,
        kind: ChebyshevPointsKind,
    ) -> Result<Self, InterpolationError> {
        if n < 2 {
            return Err(InterpolationError::TooFewNodes);
        }
        if !a.is_finite() || !b.is_finite() {
            return Err(InterpolationError::NonFiniteNode);
        }
        if b <= a {
            return Err(InterpolationError::NonIncreasingNodes);
        }
        let xs = Self::nodes_on_interval(n, a, b, kind);
        let ys: Vec<T> = xs.into_iter().map(&mut f).collect();
        Self::try_new_on_interval(a, b, ys, kind)
    }

    pub fn grid_nodes(&self) -> Vec<f64> {
        Self::nodes_on_interval(self.y.len(), self.a, self.b, self.kind)
    }

    pub fn update_y(&mut self, y: Vec<T>) -> Result<(), InterpolationError> {
        if y.len() != self.y.len() {
            return Err(InterpolationError::LengthMismatch);
        }
        if y.iter().any(|v| !v.all_lanes_finite()) {
            return Err(InterpolationError::NonFiniteNode);
        }
        self.y = y;
        Ok(())
    }
}

impl<T: Real> Interpolator1D<T> for ChebyshevInterpolator<T> {
    fn eval(&self, z: T) -> T {
        let mid = 0.5 * (self.a + self.b);
        let half = 0.5 * (self.b - self.a);
        let u = (z - T::from_f64(mid)) / half;
        barycentric_eval_slice(&self.x_unit, &self.lambda, &self.y, u)
    }

    fn derivative(&self, z: T) -> T {
        let mid = 0.5 * (self.a + self.b);
        let half = 0.5 * (self.b - self.a);
        let u = (z - T::from_f64(mid)) / half;
        barycentric_deriv_slice(&self.x_unit, &self.lambda, &self.y, u) / half
    }
}

/// Symmetric kernel family for 1D Nadaraya–Watson / Hakala–Wystup kernel interpolation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kernel1DKind {
    /// Gaussian kernel $K(d) = \exp(-\frac{1}{2}(d / h)^2)$ (`QuantLib::GaussianKernel(0, h)`).
    Gaussian { bandwidth: f64 },
    /// Quartic (biweight) kernel $K(d) = (1 - (d / h)^2)^2 \mathbf{1}_{|d| < h}$.
    Quartic { bandwidth: f64 },
}

// Subtract a centered midpoint across zero. Within one sign, keep a half
// gap measured from a node so adjacent large endpoints stay distinct.
fn midpoint_offset<T: Real>(z: T, a: f64, b: f64) -> T {
    if a.is_sign_negative() != b.is_sign_negative() {
        z - a.midpoint(b)
    } else {
        (z - a) - b.midpoint(-a)
    }
}

impl Kernel1DKind {
    #[inline]
    pub fn bandwidth(self) -> f64 {
        match self {
            Self::Gaussian { bandwidth } | Self::Quartic { bandwidth } => bandwidth,
        }
    }

    // Return the weight and its derivative in bandwidth units.
    fn weight<T: Real>(self, z: T, node: f64, anchor: f64, derivative: bool) -> (T, T) {
        match self {
            Self::Gaussian { bandwidth } => {
                // Divide every weight by the nearest node's weight. The log ratio
                // is affine in z and the normalized denominator is at least one.
                if node == anchor {
                    return (T::one(), T::zero());
                }
                let half_gap = node.midpoint(-anchor);
                let slope = (half_gap / bandwidth) * 2.0;
                let offset = midpoint_offset(z, anchor, node);
                let k = if offset.val() == 0.0 && !offset.has_nonzero_derivative_lanes() {
                    T::one()
                } else {
                    (offset / bandwidth * slope).exp()
                };
                let dk = if derivative && k.val() != 0.0 {
                    k * slope
                } else {
                    T::zero()
                };
                (k, dk)
            }
            Self::Quartic { bandwidth } => {
                let s = (z - node) / bandwidth;
                let s2 = s * s;
                if s2.val() >= 1.0 {
                    return (T::zero(), T::zero());
                }
                let t = T::one() - s2;
                let dk = if derivative { -t * s * 3.75 } else { T::zero() };
                (t * t * 0.9375, dk)
            }
        }
    }
}

/// 1D Nadaraya–Watson kernel interpolator (`QuantLib::KernelInterpolation`).
///
/// By default (`exact_node_fit = true`, matching QuantLib / Hakala–Wystup), solves
/// $M \alpha = y$ on the normalized Nadaraya–Watson kernel basis so $f(x_i) = y_i$ at
/// every node. Use [`Self::try_new_regression`] for pure Nadaraya–Watson smoothing
/// ($\alpha = y$).
#[derive(Debug, Clone, PartialEq)]
pub struct KernelInterpolator1D<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    alpha: Vec<T>,
    pub kernel: Kernel1DKind,
    pub exact_node_fit: bool,
}

impl<T: Real> KernelInterpolator1D<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>, kernel: Kernel1DKind) -> Self {
        Self::try_new(x, y, kernel).expect("valid 1D kernel interpolation inputs")
    }

    /// Exact node-interpolating Nadaraya–Watson kernel interpolator (`QuantLib::KernelInterpolation`).
    pub fn try_new(
        x: Vec<f64>,
        y: Vec<T>,
        kernel: Kernel1DKind,
    ) -> Result<Self, InterpolationError> {
        Self::try_new_with_mode(x, y, kernel, true, 1e-7)
    }

    /// Pure Nadaraya–Watson kernel regression estimator $\hat{f}(z) = \frac{\sum_i K(z - x_i) y_i}{\sum_i K(z - x_i)}$.
    pub fn try_new_regression(
        x: Vec<f64>,
        y: Vec<T>,
        kernel: Kernel1DKind,
    ) -> Result<Self, InterpolationError> {
        Self::try_new_with_mode(x, y, kernel, false, 1e-7)
    }

    pub fn try_new_with_mode(
        x: Vec<f64>,
        y: Vec<T>,
        kernel: Kernel1DKind,
        exact_node_fit: bool,
        inv_tol: f64,
    ) -> Result<Self, InterpolationError> {
        validate_nodes_min(&x, &y, 2)?;
        let bw = kernel.bandwidth();
        if !bw.is_finite() {
            return Err(InterpolationError::NonFiniteNode);
        }
        if bw <= 0.0 {
            return Err(InterpolationError::NonPositiveNode);
        }
        let n = x.len();
        if !exact_node_fit {
            return Ok(Self {
                x,
                alpha: y.clone(),
                y,
                kernel,
                exact_node_fit: false,
            });
        }

        if !inv_tol.is_finite() || inv_tol <= 0.0 {
            return Err(InterpolationError::InvalidParameter);
        }

        let mut m = DMatrix::<f64>::zeros(n, n);
        for row in 0..n {
            let mut gamma = 0.0;
            for col in 0..n {
                let kv = kernel.weight(x[row], x[col], x[row], false).0;
                m[(row, col)] = kv;
                gamma += kv;
            }
            if !gamma.is_finite() || gamma <= 0.0 {
                return Err(InterpolationError::NonFiniteNode);
            }
            let inv_gamma = 1.0 / gamma;
            for col in 0..n {
                m[(row, col)] *= inv_gamma;
            }
        }

        // Invert M in f64 once so alpha_i = sum_j (M^-1)_{i,j} y_j preserves exact AD jets wrt y.
        let qr = m.clone().qr();
        let inv_m = match qr.try_inverse() {
            Some(inv) => inv,
            None => m
                .clone()
                .svd(true, true)
                .pseudo_inverse(1e-12)
                .map_err(|_| InterpolationError::NonFiniteNode)?,
        };

        let y_primal = DVector::from_iterator(n, y.iter().map(|v| v.val()));
        let alpha_primal = &inv_m * &y_primal;
        let residual = (&m * &alpha_primal - &y_primal).amax();
        let scale = y_primal.amax().max(1.0);
        if !residual.is_finite() || residual >= inv_tol * scale {
            return Err(InterpolationError::NonFiniteNode);
        }

        let mut alpha = vec![T::zero(); n];
        for i in 0..n {
            let mut acc = T::zero();
            for j in 0..n {
                acc += y[j] * inv_m[(i, j)];
            }
            alpha[i] = acc;
        }

        Ok(Self {
            x,
            y,
            alpha,
            kernel,
            exact_node_fit: true,
        })
    }

    fn interpolate(&self, z: T, derivative: bool) -> T {
        if !z.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let i = locate(&self.x, z.val());
        let (a, b) = (self.x[i], self.x[i + 1]);
        let offset = midpoint_offset(z.val(), a, b);
        let nearest = if offset <= 0.0 { i } else { i + 1 };
        if offset == 0.0
            && z.has_nonzero_derivative_lanes()
            && let Kernel1DKind::Gaussian { bandwidth } = self.kernel
        {
            // When only a tied pair contributes, their normalized weights are
            // (1 ± tanh(u))/2. This retains exact zero curvature at the tie.
            let absent = |node| self.kernel.weight(z.val(), node, a, false).0 == 0.0;
            if (i == 0 || absent(self.x[i - 1])) && (i + 2 == self.x.len() || absent(self.x[i + 2]))
            {
                let rate = b.midpoint(-a) / bandwidth;
                let t = (midpoint_offset(z, a, b) / bandwidth * rate).tanh();
                let left = self.alpha[i] * 0.5;
                let right = self.alpha[i + 1] * 0.5;
                return if derivative {
                    (right - left) * (T::one() - t * t) * (rate / bandwidth)
                } else {
                    left + right + (right - left) * t
                };
            }
        }
        let mut scale = None;
        let mut num = T::zero();
        let mut den = T::zero();
        let mut dnum = T::zero();
        let mut dden = T::zero();
        for (&node, &alpha) in self.x.iter().zip(&self.alpha) {
            let (k, dk) = self.kernel.weight(z, node, self.x[nearest], derivative);
            // Only contributing marks can overflow a sum. Scaling for an
            // out-of-support mark could erase the small marks in support.
            if scale.is_none() && k.val() != 0.0 && alpha.val().abs() > f64::MAX.sqrt() {
                let s = alpha.val().abs();
                num = num / s;
                dnum = dnum / s;
                scale = Some(s);
            }
            let alpha = scale.map_or(alpha, |s| alpha / s);
            num += alpha * k;
            den += k;
            if derivative {
                dnum += alpha * dk;
                dden += dk;
            }
        }
        if den.val() <= 0.0 {
            return if derivative {
                T::zero()
            } else {
                self.y[nearest]
            };
        }
        let value = if derivative {
            (dnum - num / den * dden) / den / self.kernel.bandwidth()
        } else {
            num / den
        };
        scale.map_or(value, |s| value * s)
    }
}

impl<T: Real> Interpolator1D<T> for KernelInterpolator1D<T> {
    fn eval(&self, z: T) -> T {
        self.interpolate(z, false)
    }

    fn derivative(&self, z: T) -> T {
        self.interpolate(z, true)
    }
}

/// Generic 2D surface interpolator trait over rectilinear `(x_i, y_j, z_{ij})` grids.
pub trait Interpolator2D<T: Real>: Send + Sync {
    fn eval(&self, x: T, y: T) -> T;
    fn derivative_x(&self, x: T, y: T) -> T;
    fn derivative_y(&self, x: T, y: T) -> T;
}

fn validate_grid_2d<T: Real>(x: &[f64], y: &[f64], z: &[Vec<T>]) -> Result<(), InterpolationError> {
    if x.len() < 2 || y.len() < 2 {
        return Err(InterpolationError::TooFewNodes);
    }
    if z.len() != x.len() || z.iter().any(|row| row.len() != y.len()) {
        return Err(InterpolationError::LengthMismatch);
    }
    if x.iter().any(|v| !v.is_finite())
        || y.iter().any(|v| !v.is_finite())
        || z.iter()
            .any(|row| row.iter().any(|v| !v.all_lanes_finite()))
    {
        return Err(InterpolationError::NonFiniteNode);
    }
    if x.windows(2).any(|w| w[1] <= w[0]) || y.windows(2).any(|w| w[1] <= w[0]) {
        return Err(InterpolationError::NonIncreasingNodes);
    }
    Ok(())
}

fn grid_2d_from_flat<T: Real>(
    x: &[f64],
    y: &[f64],
    z_flat: Vec<T>,
) -> Result<Vec<Vec<T>>, InterpolationError> {
    if x.len() < 2 || y.len() < 2 {
        return Err(InterpolationError::TooFewNodes);
    }
    let ny = y.len();
    if z_flat.len() != x.len().saturating_mul(ny) {
        return Err(InterpolationError::LengthMismatch);
    }
    Ok(z_flat.chunks_exact(ny).map(|c| c.to_vec()).collect())
}

fn grid_2d_from_quantlib_matrix<T: Real>(
    x: &[f64],
    y: &[f64],
    z_yx: &[Vec<T>],
) -> Result<Vec<Vec<T>>, InterpolationError> {
    if x.len() < 2 || y.len() < 2 {
        return Err(InterpolationError::TooFewNodes);
    }
    if z_yx.len() != y.len() || z_yx.iter().any(|r| r.len() != x.len()) {
        return Err(InterpolationError::LengthMismatch);
    }
    let mut z = vec![vec![T::zero(); y.len()]; x.len()];
    for (j, row) in z_yx.iter().enumerate() {
        for (i, &val) in row.iter().enumerate() {
            z[i][j] = val;
        }
    }
    Ok(z)
}

#[inline]
fn clamp_grid_coords_2d<T: Real>(
    x: &[f64],
    y: &[f64],
    flat_extrapolation: bool,
    xq: T,
    yq: T,
) -> (T, T, bool, bool) {
    if !flat_extrapolation {
        return (xq, yq, false, false);
    }
    let clamp_axis = |axis: &[f64], q: T| -> (T, bool) {
        if q.val() < axis[0] {
            (T::from_f64(axis[0]), true)
        } else if q.val() > axis[axis.len() - 1] {
            (T::from_f64(axis[axis.len() - 1]), true)
        } else {
            (q, false)
        }
    };
    let (xc, clamped_x) = clamp_axis(x, xq);
    let (yc, clamped_y) = clamp_axis(y, yq);
    (xc, yc, clamped_x, clamped_y)
}

/// Rectilinear 2D bilinear interpolator on `(x_i, y_j, z_{ij})` grids
/// (`z[i][j] = f(x[i], y[j])`), matching `QuantLib::BilinearInterpolation`.
#[derive(Debug, Clone, PartialEq)]
pub struct BilinearInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<Vec<T>>,
    pub flat_extrapolation: bool,
}

impl<T: Real> BilinearInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<f64>, z: Vec<Vec<T>>) -> Self {
        Self::try_new(x, y, z).expect("valid 2D bilinear interpolation grid")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<f64>, z: Vec<Vec<T>>) -> Result<Self, InterpolationError> {
        validate_grid_2d(&x, &y, &z)?;
        Ok(Self {
            x,
            y,
            z,
            flat_extrapolation: false,
        })
    }

    /// Build from row-major flat storage of length `x.len() * y.len()` where
    /// `z_flat[i * y.len() + j]` is $z_{ij}$.
    pub fn try_from_flat(
        x: Vec<f64>,
        y: Vec<f64>,
        z_flat: Vec<T>,
    ) -> Result<Self, InterpolationError> {
        let z = grid_2d_from_flat(&x, &y, z_flat)?;
        Self::try_new(x, y, z)
    }

    /// Build from QuantLib's transposed `z_yx[j][i]` matrix layout (`rows = y.len()`, `cols = x.len()`).
    pub fn try_from_quantlib_matrix(
        x: Vec<f64>,
        y: Vec<f64>,
        z_yx: &[Vec<T>],
    ) -> Result<Self, InterpolationError> {
        let z = grid_2d_from_quantlib_matrix(&x, &y, z_yx)?;
        Self::try_new(x, y, z)
    }

    pub fn with_flat_extrapolation(mut self, v: bool) -> Self {
        self.flat_extrapolation = v;
        self
    }

    pub fn derivative_xy(&self, xq: T, yq: T) -> T {
        if !xq.all_lanes_finite() || !yq.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let (xc, yc, clamped_x, clamped_y) =
            clamp_grid_coords_2d(&self.x, &self.y, self.flat_extrapolation, xq, yq);
        if clamped_x || clamped_y {
            return T::zero();
        }
        let i = locate(&self.x, xc.val());
        let j = locate(&self.y, yc.val());
        let hx = self.x[i + 1] - self.x[i];
        let hy = self.y[j + 1] - self.y[j];
        (self.z[i + 1][j + 1] - self.z[i + 1][j] - self.z[i][j + 1] + self.z[i][j]) / (hx * hy)
    }
}

impl<T: Real> Interpolator2D<T> for BilinearInterpolator<T> {
    fn eval(&self, xq: T, yq: T) -> T {
        if !xq.all_lanes_finite() || !yq.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let (xc, yc, _, _) =
            clamp_grid_coords_2d(&self.x, &self.y, self.flat_extrapolation, xq, yq);
        let i = locate(&self.x, xc.val());
        let j = locate(&self.y, yc.val());
        let t = (xc - T::from_f64(self.x[i])) / (self.x[i + 1] - self.x[i]);
        let u = (yc - T::from_f64(self.y[j])) / (self.y[j + 1] - self.y[j]);
        let omt = T::one() - t;
        let omu = T::one() - u;
        omt * omu * self.z[i][j]
            + t * omu * self.z[i + 1][j]
            + omt * u * self.z[i][j + 1]
            + t * u * self.z[i + 1][j + 1]
    }

    fn derivative_x(&self, xq: T, yq: T) -> T {
        if !xq.all_lanes_finite() || !yq.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let (xc, yc, clamped_x, _) =
            clamp_grid_coords_2d(&self.x, &self.y, self.flat_extrapolation, xq, yq);
        if clamped_x {
            return T::zero();
        }
        let i = locate(&self.x, xc.val());
        let j = locate(&self.y, yc.val());
        let hx = self.x[i + 1] - self.x[i];
        let u = (yc - T::from_f64(self.y[j])) / (self.y[j + 1] - self.y[j]);
        let omu = T::one() - u;
        (omu * (self.z[i + 1][j] - self.z[i][j]) + u * (self.z[i + 1][j + 1] - self.z[i][j + 1]))
            / hx
    }

    fn derivative_y(&self, xq: T, yq: T) -> T {
        if !xq.all_lanes_finite() || !yq.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let (xc, yc, _, clamped_y) =
            clamp_grid_coords_2d(&self.x, &self.y, self.flat_extrapolation, xq, yq);
        if clamped_y {
            return T::zero();
        }
        let i = locate(&self.x, xc.val());
        let j = locate(&self.y, yc.val());
        let hy = self.y[j + 1] - self.y[j];
        let t = (xc - T::from_f64(self.x[i])) / (self.x[i + 1] - self.x[i]);
        let omt = T::one() - t;
        (omt * (self.z[i][j + 1] - self.z[i][j]) + t * (self.z[i + 1][j + 1] - self.z[i + 1][j]))
            / hy
    }
}

#[derive(Clone, Copy)]
enum SplineBasisOrder {
    Value,
    FirstDeriv,
    SecondDeriv,
}

#[inline]
fn spline_cell_weights<T: Real>(x0: f64, x1: f64, xq: T, order: SplineBasisOrder) -> (T, T, T, T) {
    let h = x1 - x0;
    let a = (T::from_f64(x1) - xq) / h;
    let b = (xq - T::from_f64(x0)) / h;
    match order {
        SplineBasisOrder::Value => {
            let s = h * h / 6.0;
            (a, b, (a * a * a - a) * s, (b * b * b - b) * s)
        }
        SplineBasisOrder::FirstDeriv => {
            let inv_h = 1.0 / h;
            let s = h / 6.0;
            (
                T::from_f64(-inv_h),
                T::from_f64(inv_h),
                (-T::from_f64(3.0) * a * a + T::one()) * s,
                (T::from_f64(3.0) * b * b - T::one()) * s,
            )
        }
        SplineBasisOrder::SecondDeriv => (T::zero(), T::zero(), a, b),
    }
}

/// Rectilinear 2D natural bicubic spline interpolator on `(x_i, y_j, z_{ij})` grids
/// (`z[i][j] = f(x[i], y[j])`), matching `QuantLib::BicubicSpline`.
///
/// Precomputes the exact tensor-product natural cubic spline second-derivative tables
/// $(z_{xx}, z_{yy}, z_{xxyy})$ at construction so every evaluation and partial derivative
/// runs in $O(\log N_x + \log N_y)$ time with zero heap allocations while propagating
/// exact `Dual` and `Dual2` jets wrt both query coordinates and grid values.
#[derive(Debug, Clone, PartialEq)]
pub struct BicubicSplineInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<Vec<T>>,
    z_xx: Vec<Vec<T>>,
    z_yy: Vec<Vec<T>>,
    z_xxyy: Vec<Vec<T>>,
    pub flat_extrapolation: bool,
}

impl<T: Real> BicubicSplineInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<f64>, z: Vec<Vec<T>>) -> Self {
        Self::try_new(x, y, z).expect("valid 2D bicubic spline grid")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<f64>, z: Vec<Vec<T>>) -> Result<Self, InterpolationError> {
        validate_grid_2d(&x, &y, &z)?;
        let nx = x.len();
        let ny = y.len();

        // 1. Natural spline second derivatives along y for each fixed x_i.
        let mut z_yy = Vec::with_capacity(nx);
        for row in &z {
            z_yy.push(natural_spline_second_derivs_1d(&y, row));
        }

        // 2. Natural spline second derivatives along x for each fixed y_j.
        let mut z_xx = vec![vec![T::zero(); ny]; nx];
        let mut col_buf = vec![T::zero(); nx];
        for j in 0..ny {
            for i in 0..nx {
                col_buf[i] = z[i][j];
            }
            let d2x = natural_spline_second_derivs_1d(&x, &col_buf);
            for i in 0..nx {
                z_xx[i][j] = d2x[i];
            }
        }

        // 3. Cross second derivatives z_xxyy via natural spline along y of z_xx[i][..].
        let mut z_xxyy = Vec::with_capacity(nx);
        for row_xx in &z_xx {
            z_xxyy.push(natural_spline_second_derivs_1d(&y, row_xx));
        }

        Ok(Self {
            x,
            y,
            z,
            z_xx,
            z_yy,
            z_xxyy,
            flat_extrapolation: false,
        })
    }

    pub fn try_from_flat(
        x: Vec<f64>,
        y: Vec<f64>,
        z_flat: Vec<T>,
    ) -> Result<Self, InterpolationError> {
        let z = grid_2d_from_flat(&x, &y, z_flat)?;
        Self::try_new(x, y, z)
    }

    pub fn try_from_quantlib_matrix(
        x: Vec<f64>,
        y: Vec<f64>,
        z_yx: &[Vec<T>],
    ) -> Result<Self, InterpolationError> {
        let z = grid_2d_from_quantlib_matrix(&x, &y, z_yx)?;
        Self::try_new(x, y, z)
    }

    pub fn with_flat_extrapolation(mut self, v: bool) -> Self {
        self.flat_extrapolation = v;
        self
    }

    #[inline]
    fn eval_orders(&self, xq: T, yq: T, ox: SplineBasisOrder, oy: SplineBasisOrder) -> T {
        if !xq.all_lanes_finite() || !yq.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        let (xc, yc, clamped_x, clamped_y) =
            clamp_grid_coords_2d(&self.x, &self.y, self.flat_extrapolation, xq, yq);

        if (clamped_x && !matches!(ox, SplineBasisOrder::Value))
            || (clamped_y && !matches!(oy, SplineBasisOrder::Value))
        {
            return T::zero();
        }

        let i = locate(&self.x, xc.val());
        let j = locate(&self.y, yc.val());
        let (wx0, wx1, vx0, vx1) = spline_cell_weights(self.x[i], self.x[i + 1], xc, ox);
        let (wy0, wy1, vy0, vy1) = spline_cell_weights(self.y[j], self.y[j + 1], yc, oy);

        let s0 = wx0 * self.z[i][j]
            + wx1 * self.z[i + 1][j]
            + vx0 * self.z_xx[i][j]
            + vx1 * self.z_xx[i + 1][j];
        let s1 = wx0 * self.z[i][j + 1]
            + wx1 * self.z[i + 1][j + 1]
            + vx0 * self.z_xx[i][j + 1]
            + vx1 * self.z_xx[i + 1][j + 1];
        let syy0 = wx0 * self.z_yy[i][j]
            + wx1 * self.z_yy[i + 1][j]
            + vx0 * self.z_xxyy[i][j]
            + vx1 * self.z_xxyy[i + 1][j];
        let syy1 = wx0 * self.z_yy[i][j + 1]
            + wx1 * self.z_yy[i + 1][j + 1]
            + vx0 * self.z_xxyy[i][j + 1]
            + vx1 * self.z_xxyy[i + 1][j + 1];

        wy0 * s0 + wy1 * s1 + vy0 * syy0 + vy1 * syy1
    }

    pub fn derivative_xy(&self, xq: T, yq: T) -> T {
        self.eval_orders(
            xq,
            yq,
            SplineBasisOrder::FirstDeriv,
            SplineBasisOrder::FirstDeriv,
        )
    }

    pub fn second_derivative_x(&self, xq: T, yq: T) -> T {
        self.eval_orders(
            xq,
            yq,
            SplineBasisOrder::SecondDeriv,
            SplineBasisOrder::Value,
        )
    }

    pub fn second_derivative_y(&self, xq: T, yq: T) -> T {
        self.eval_orders(
            xq,
            yq,
            SplineBasisOrder::Value,
            SplineBasisOrder::SecondDeriv,
        )
    }
}

impl<T: Real> Interpolator2D<T> for BicubicSplineInterpolator<T> {
    fn eval(&self, xq: T, yq: T) -> T {
        self.eval_orders(xq, yq, SplineBasisOrder::Value, SplineBasisOrder::Value)
    }

    fn derivative_x(&self, xq: T, yq: T) -> T {
        self.eval_orders(
            xq,
            yq,
            SplineBasisOrder::FirstDeriv,
            SplineBasisOrder::Value,
        )
    }

    fn derivative_y(&self, xq: T, yq: T) -> T {
        self.eval_orders(
            xq,
            yq,
            SplineBasisOrder::Value,
            SplineBasisOrder::FirstDeriv,
        )
    }
}
