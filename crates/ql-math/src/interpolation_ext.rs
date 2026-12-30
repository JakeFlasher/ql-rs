//! Extended 1D and 2D interpolators matching QuantLib `ql/math/interpolations`.

use crate::interpolation::{
    InterpolationError, Interpolator1D, LinearInterpolator, SplineBasisOrder, locate,
    natural_spline_second_derivs_1d, validate_nodes_min,
};
use crate::scaled_math::dd_two_sum;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Jet1, Real, ScaledJetCoeff, TapeScope};

// Retain the rounding remainder of each prefix. A partial interval or
// a later fixing can cancel the entire rounded balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Primitive<T: Real>(T, T);

impl<T: Real> Primitive<T> {
    pub(crate) fn plus(self, area: T) -> T {
        self.0 + area + self.1
    }

    pub(crate) fn extend(self, z: T, anchor: f64, rate: T) -> T {
        let span = dd_two_sum(z.val(), -anchor);
        if span.0.is_finite() && (span.0 * rate.val()).is_finite() {
            let subtotal = rate.mul_add(z - anchor, self.0);
            let low = if span.1 == 0. {
                self.1
            } else {
                self.1 + rate * span.1
            };
            return subtotal + low;
        }
        let one = ScaledJetCoeff::from_f64(1.);
        T::sum_products(&[
            (one, [self.0, T::one()]),
            (one, [self.1, T::one()]),
            (one, [z, rate]),
            (-one, [T::from_f64(anchor), rate]),
        ])
    }
}

pub(crate) fn primitive_nodes<T: Real>(
    x: &[f64],
    step_values: &[T],
) -> Result<Vec<Primitive<T>>, InterpolationError> {
    TapeScope::rollback_on_err(|| {
        let mut primitive = Vec::with_capacity(x.len());
        let (mut high, mut low) = (T::zero(), T::zero());
        primitive.push(Primitive(high, low));
        let w = ScaledJetCoeff::from_f64;
        for (pair, &value) in x.windows(2).zip(step_values) {
            let width = dd_two_sum(pair[1], -pair[0]);
            let span = || w(pair[1]) - w(pair[0]);
            let area = (width.0.is_finite() && (value.val() * width.0).is_finite())
                .then(|| value * width.0)
                .filter(Real::all_lanes_finite);
            let (next, error) = if let Some(area) = area {
                let next = high + area;
                // TwoSum on the actual lanes retains a tiny change even
                // when the primal cash is zero.
                let tail = if high.shares_recorded_node(&high) || value.shares_recorded_node(&value)
                {
                    T::from_f64(dd_two_sum(high.val(), area.val()).1)
                } else {
                    let used = next - high;
                    (high - (next - used)) + (area - used)
                };
                let mut tail = tail + value.val().mul_add(width.0, -area.val());
                // Both endpoint coordinates can matter after cancellation
                // even if the width rounded to the larger coordinate.
                if width.1 != 0. {
                    tail += value * width.1;
                }
                (next, tail)
            } else {
                let next = T::sum_products(&[(w(1.), [high]), (span(), [value])]);
                let error =
                    T::sum_products(&[(w(1.), [high]), (span(), [value]), (w(-1.), [next])]);
                (next, error)
            };
            low += error;
            high = next;
            if !high.all_lanes_finite()
                || !low.all_lanes_finite()
                || !(high.val() + low.val()).is_finite()
            {
                return Err(InterpolationError::NonFiniteNode);
            }
            primitive.push(Primitive(high, low));
        }
        Ok(primitive)
    })
}

/// Backward-flat (piecewise constant on `(x_i, x_{i+1}]`) 1D interpolator
/// matching `QuantLib::BackwardFlatInterpolation`.
#[derive(Debug, Clone, PartialEq)]
pub struct BackwardFlatInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    primitive_nodes: Vec<Primitive<T>>,
}

impl<T: Real> BackwardFlatInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid backward-flat interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes_min(&x, &y, 1)?;
        let primitive_nodes = primitive_nodes(&x, &y[1..])?;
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
        if n == 1 || z.val() <= self.x[0] {
            return self.primitive_nodes[0].extend(z, self.x[0], self.y[0]);
        }
        let i = locate(&self.x[..n], z.val());
        if z.val() >= self.x[n - 1] {
            return self.primitive_nodes[n - 1].extend(z, self.x[n - 1], self.y[n - 1]);
        }
        self.primitive_nodes[i].extend(z, self.x[i], self.y[i + 1])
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
    primitive_nodes: Vec<Primitive<T>>,
}

impl<T: Real> ForwardFlatInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid forward-flat interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes_min(&x, &y, 2)?;
        let primitive_nodes = primitive_nodes(&x, &y)?;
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
            return self.primitive_nodes[0].extend(z, self.x[0], self.y[0]);
        }
        if z.val() >= self.x[n - 1] {
            return self.primitive_nodes[n - 1].extend(z, self.x[n - 1], self.y[n - 1]);
        }
        let i = locate(&self.x[..n], z.val());
        self.primitive_nodes[i].extend(z, self.x[i], self.y[i])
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

// A common power-of-two change of units leaves barycentric weights
// unchanged. Keep both reciprocal gaps and their derivatives in range.
fn abscissa_unit(x: &[f64]) -> f64 {
    let span = x[x.len() - 1] - x[0];
    if (1e-32..=1e32).contains(&span) {
        1.
    } else {
        crate::sample_moments::magnitude_unit(span.min(f64::MAX))
    }
}

fn compute_barycentric_weights(x: &[f64]) -> Result<Vec<f64>, InterpolationError> {
    let n = x.len();
    let inv_unit = abscissa_unit(x).recip();
    let c_m1 = 4. / (x[n - 1] * inv_unit - x[0] * inv_unit);
    let mut lambda = vec![0.0_f64; n];
    for (i, weight) in lambda.iter_mut().enumerate() {
        let xi = x[i] * inv_unit;
        for (j, &xj) in x.iter().enumerate() {
            if i != j {
                *weight -= (c_m1 * (xi - xj * inv_unit)).abs().ln();
            }
        }
    }
    // The signs alternate on the increasing grid. Normalize the largest
    // magnitude to one, and require finite ratios at every knot.
    let max_log = lambda.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (i, weight) in lambda.iter_mut().rev().enumerate() {
        let magnitude = (*weight - max_log).exp();
        if !magnitude.recip().is_finite() {
            return Err(InterpolationError::NonFiniteNode);
        }
        *weight = if i % 2 == 0 { magnitude } else { -magnitude };
    }
    Ok(lambda)
}

#[derive(Debug, Clone, PartialEq)]
struct Weights {
    normalized: Vec<f64>,
    // Clustered physical nodes require more than binary64 precision
    // in the weight ratios when large marks of opposite sign cancel.
    products: Option<Vec<ScaledJetCoeff>>,
}

// Multiply a short Taylor polynomial by (z − node) + Δz.
fn append_factor(p: &mut [ScaledJetCoeff], distance: ScaledJetCoeff) {
    for k in (1..p.len()).rev() {
        p[k] = p[k] * distance + p[k - 1];
    }
    p[0] = p[0] * distance;
}

// Divided differences retain low-degree trends when individual cardinal
// terms are much larger than the polynomial. Scale order j by j! h^j so
// uniform grids need only differences. Bound the number of passes by the
// mantissa width, while uniform differences still have exact binomials.
fn newton_trend<T: Real, Y: Real>(
    x: &[f64],
    y: &[Y],
    z: f64,
    powers: &[[T; 3]],
    include_risk: bool,
    convert: impl Fn(Y) -> T,
) -> Option<T> {
    let w = ScaledJetCoeff::from_f64;
    let n = x.len();
    // Build the basis from the nearer endpoint. Taking a right-hand
    // extrapolation from the left can cancel its individual quote risks.
    let right = z > x[0].midpoint(x[n - 1]);
    let knot = |i: usize| w(x[if right { n - 1 - i } else { i }]);
    let step = knot(1) - knot(0);
    TapeScope::rollback_on_err(|| {
        let mut d = y.iter().map(|m| w(m.val())).collect::<Vec<_>>();
        let mut risk =
            include_risk.then(|| y.iter().map(|&m| convert(m) - m.val()).collect::<Vec<_>>());
        if right {
            d.reverse();
            if let Some(r) = &mut risk {
                r.reverse();
            }
        }
        for j in 1..n.min(f64::MANTISSA_DIGITS as usize) {
            let scale = step * (j as f64);
            for i in (j..n).rev() {
                let width = knot(i) - knot(i - j);
                let equal = (width - scale).is_zero();
                let diff = d[i] - d[i - 1];
                d[i] = if equal { diff } else { (diff / width) * scale };
                if let Some(r) = &mut risk {
                    r[i] = if equal {
                        r[i] - r[i - 1]
                    } else {
                        let factor = scale / width;
                        T::sum_products(&[(factor, [r[i]]), (-factor, [r[i - 1]])])
                    };
                    if !r[i].all_lanes_finite() {
                        return Err(());
                    }
                }
            }
            if j + 1 < n
                && (!d[j..].iter().all(|v| v.is_zero())
                    || risk
                        .as_ref()
                        .is_some_and(|r| r[j..].iter().any(Real::has_nonzero_derivative_lanes)))
            {
                continue;
            }
            let mut terms = Vec::new();
            let mut p = [ScaledJetCoeff::ZERO; 4];
            p[0] = w(1.);
            let p = &mut p[..powers.len()];
            for i in 0..=j {
                for (&factor, &[a, b, c]) in p.iter().zip(powers) {
                    terms.push((factor * d[i], [T::one(), a, b, c]));
                    if let Some(r) = &risk {
                        terms.push((factor, [r[i], a, b, c]));
                    }
                }
                append_factor(p, w(z) - knot(i));
                let scale = step * ((i + 1) as f64);
                for v in p.iter_mut() {
                    *v = *v / scale;
                }
            }
            return Ok(T::sum_products(&terms));
        }
        Err(())
    })
    .ok()
}

impl Weights {
    fn new(x: &[f64], normalized: Vec<f64>) -> Self {
        let (mut widest, mut narrowest) = (0f64, f64::INFINITY);
        for pair in x.windows(2) {
            let h = pair[1] - pair[0];
            widest = widest.max(h);
            narrowest = narrowest.min(h);
        }
        let products = (narrowest * (x.len() as f64) < 1e-3 * widest)
            .then(|| (0..x.len()).map(|i| Self::raw(x, i)).collect());
        Self {
            normalized,
            products,
        }
    }
    fn raw(x: &[f64], i: usize) -> ScaledJetCoeff {
        let w = ScaledJetCoeff::from_f64;
        let mut p = w(1.);
        for (j, &node) in x.iter().enumerate() {
            if j != i {
                p = p * (w(x[i]) - w(node));
            }
        }
        w(1.) / p
    }

    // First barycentric formula, Webb, Trefethen & Gonnet (2012).
    // Prefix and suffix products give every polynomial basis and its
    // Taylor coefficients without dividing by the distance to a knot.
    #[cold]
    fn product_form<T: Real, Y: Real>(
        &self,
        x: &[f64],
        y: &[Y],
        z: T,
        convert: impl Fn(Y) -> T,
    ) -> T {
        let w = ScaledJetCoeff::from_f64;
        let n = x.len();
        let delta = z - z.val();
        let one = T::one();
        let powers = [
            [one, one, one],
            [delta, one, one],
            [delta, delta, one],
            [delta, delta, delta],
        ];
        // A nested query can also request the Hessian of the slope.
        let order = if !z.has_nonzero_derivative_lanes() {
            0
        } else if T::has_nested_derivatives() {
            3
        } else if T::needs_second_order() {
            2
        } else {
            1
        };
        let mut trend = None;
        if self.products.is_none() {
            let active = y.iter().any(Real::has_nonzero_derivative_lanes);
            let model = |risk| newton_trend(x, y, z.val(), &powers[..=order], risk, &convert);
            if let Some(v) = model(active) {
                return v;
            }
            if active {
                // On a long grid a low-degree price trend can coexist
                // with a high-degree response to an individual mark.
                trend = model(false);
            }
        }
        let pivot = (1..n).fold(0, |k, i| {
            if self.normalized[i].abs() > self.normalized[k].abs() {
                i
            } else {
                k
            }
        });
        // Remove the dominant clustered mark before any cancellation of
        // close cardinal terms. Its common value and risk enter just once.
        let shift = self.products.as_ref().map(|_| convert(y[pivot]));
        let ordinate = |i: usize| {
            let v = convert(y[i]);
            if trend.is_some() { v - y[i].val() } else { v }
        };
        let identity = [w(1.), w(0.), w(0.), w(0.)];
        let append = |p: &mut [ScaledJetCoeff; 4], node: f64| {
            append_factor(&mut p[..=order], w(z.val()) - w(node))
        };
        let mut suffix = vec![identity; n];
        for i in (0..n - 1).rev() {
            suffix[i] = suffix[i + 1];
            append(&mut suffix[i], x[i + 1]);
        }
        let mut prefix = identity;
        if self.products.is_none() {
            // Recover the common factor from one well-scaled weight.
            prefix[0] = Self::raw(x, pivot) / self.normalized[pivot];
        }
        let per_mark = (order + 1) * (1 + usize::from(shift.is_some()));
        let mut terms = Vec::with_capacity(n * per_mark + 1);
        for i in 0..n {
            let weight = self
                .products
                .as_ref()
                .map_or_else(|| w(self.normalized[i]), |p| p[i]);
            let mark = ordinate(i);
            for k in 0..=order {
                let mut c = ScaledJetCoeff::ZERO;
                for j in 0..=k {
                    c = c + prefix[j] * suffix[i][k - j];
                }
                let [a, b, d] = powers[k];
                let c = weight * c;
                terms.push((c, [mark, a, b, d]));
                if let Some(base) = shift {
                    terms.push((-c, [base, a, b, d]));
                }
            }
            append(&mut prefix, x[i]);
        }
        if let Some(base) = trend.or(shift) {
            terms.push((w(1.), [base, one, one, one]));
        }
        T::sum_products(&terms)
    }
}

// A query can be active even when the ordinates are passive. Convert each
// ordinate on demand, avoiding a temporary AD vector in that case.
#[inline]
fn barycentric<T: Real, Y: Real>(
    x: &[f64],
    weights: &Weights,
    y: &[Y],
    z: T,
    convert: impl Fn(Y) -> T,
) -> T {
    let n = x.len();
    if !z.all_lanes_finite() || n < 2 || n != y.len() || n != weights.normalized.len() {
        return T::from_f64(f64::NAN);
    }
    // Far outside a two-node interval both rounded query distances
    // can coincide. Evaluate its line directly in the original units.
    if n == 2 && (T::needs_second_order() || !(x[0]..=x[1]).contains(&z.val())) {
        return LinearInterpolator::eval_with(x, z, |i| convert(y[i]));
    }
    let inv_unit = abscissa_unit(x).recip();
    let scaled = z.val() * inv_unit;
    let node = |i: usize| x[i] * inv_unit;
    let mut k = 0;
    let mut nearest = (scaled - node(0)).abs();
    let lambda = &weights.normalized;
    let (mut lo, mut hi) = (y[0].val(), y[0].val());
    for (i, yi) in y.iter().enumerate().skip(1) {
        let d = (scaled - node(i)).abs();
        if d < nearest {
            nearest = d;
            k = i;
        }
        lo = lo.min(yi.val());
        hi = hi.max(yi.val());
    }
    if z.val() == x[k] && !z.has_nonzero_derivative_lanes() {
        return convert(y[k]);
    }
    // A common cash offset has zero derivative. Keep the active part of
    // every ordinate, even if all the quoted values are identical.
    if lo == hi
        && y.iter()
            .all(|v| v.val() == lo && !v.has_nonzero_derivative_lanes())
    {
        return convert(y[k]);
    }
    let peak = lo.abs().max(hi.abs());
    let offset = if hi - lo <= 1e-8 * peak {
        y[k].val()
    } else {
        0.
    };
    let size = (hi - offset).max(offset - lo);
    const LARGE: f64 = f64::from_bits((1023 + 512) << 52); // 2^512
    let scale = if size > LARGE {
        LARGE
    } else if size > 0. && size < 1. / LARGE {
        1. / LARGE
    } else {
        1.
    };
    let ordinate = |i: usize| {
        let yi = convert(y[i]);
        let dy = if offset == 0. { yi } else { yi - offset };
        if scale == 1. { dy } else { dy / scale }
    };
    let gap = if k == 0 {
        node(1) - node(0)
    } else if k + 1 == n {
        node(k) - node(k - 1)
    } else {
        (node(k) - node(k - 1)).min(node(k + 1) - node(k))
    };
    let near = nearest <= gap * if T::needs_second_order() { 0.125 } else { 1e-4 };
    // A very small weight at the nearest node flags cancellation in
    // the second formula even just inside an endpoint. Differentiate
    // quadratics directly to preserve their zero third derivative.
    if weights.products.is_some()
        || lambda[k].abs() < 1e-4
        || (n == 3 && T::needs_second_order() && T::has_nested_derivatives())
    {
        return weights.product_form(x, y, z, convert);
    }
    if !(x[0]..=x[n - 1]).contains(&z.val()) {
        let (mut sum, mut size) = (0., 0.);
        for (i, &weight) in lambda.iter().enumerate() {
            let term = weight / (scaled - node(i));
            sum += term;
            size += term.abs();
        }
        if !sum.is_finite() || sum.abs() <= 1e-4 * size {
            return weights.product_form(x, y, z, convert);
        }
    }
    let z = if inv_unit == 1. { z } else { z * inv_unit };
    let mut num = T::zero();
    let mut den = T::zero();
    if near {
        // Factor out lambda_k / (z-x_k). This removes the pole from
        // the value, slope and higher-order jets at a collocation node.
        den = T::one();
        let delta = z - T::from_f64(node(k));
        let inv_lk = 1. / lambda[k];
        let yk = ordinate(k);
        for (j, &weight) in lambda.iter().enumerate() {
            if j == k {
                continue;
            }
            let dz = z - T::from_f64(node(j));
            let ratio = weight * inv_lk;
            let r = delta * ratio / dz;
            let dy = ordinate(j) - yk;
            num += r * dy;
            den += r;
        }
    } else {
        for (j, &weight) in lambda.iter().enumerate() {
            let dz = z - T::from_f64(node(j));
            let alpha = T::from_f64(weight) / dz;
            let yj = ordinate(j);
            num += alpha * yj;
            den += alpha;
        }
    }
    let v = num / den;
    let value = if scale == 1. { v } else { v * scale };
    if near {
        convert(y[k]) + value
    } else if offset != 0. {
        value + offset
    } else {
        value
    }
}

fn barycentric_derivative<T: Real>(x: &[f64], weights: &Weights, y: &[T], z: T) -> T {
    if !z.all_lanes_finite()
        || x.len() < 2
        || x.len() != y.len()
        || x.len() != weights.normalized.len()
    {
        return T::from_f64(f64::NAN);
    }
    // Split the change of units across the seed and the final division.
    let seed = abscissa_unit(x).sqrt();
    let evaluate = |scale| {
        barycentric(
            x,
            weights,
            y,
            Jet1::<T> {
                v: z,
                dv: T::from_f64(scale),
            },
            Jet1::constant,
        )
        .dv
    };
    if seed == 1. {
        return evaluate(1.);
    }
    // A scaled tangent can overflow on extrapolation even when the
    // physical slope is finite. Discard its trial before retrying.
    TapeScope::rollback_on_err(|| {
        let value = evaluate(seed) / seed;
        value.all_lanes_finite().then_some(value).ok_or(())
    })
    .unwrap_or_else(|_| evaluate(1.))
}

/// Barycentric Lagrange polynomial interpolator matching `QuantLib::LagrangeInterpolation`
/// (Berrut & Trefethen, SIAM Review 2004).
#[derive(Debug, Clone, PartialEq)]
pub struct LagrangeInterpolator<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    weights: Weights,
}

impl<T: Real> LagrangeInterpolator<T> {
    pub fn new(x: Vec<f64>, y: Vec<T>) -> Self {
        Self::try_new(x, y).expect("valid Lagrange interpolation nodes")
    }

    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, InterpolationError> {
        validate_nodes_min(&x, &y, 2)?;
        let weights = Weights::new(&x, compute_barycentric_weights(&x)?);
        Ok(Self { x, y, weights })
    }

    pub fn barycentric_weights(&self) -> &[f64] {
        &self.weights.normalized
    }

    /// Evaluate the interpolant at `z` with an updated `y` vector on the same `x` nodes.
    pub fn eval_with_y(&self, y: &[T], z: T) -> Result<T, InterpolationError> {
        if y.len() != self.x.len() || y.len() != self.weights.normalized.len() {
            return Err(InterpolationError::LengthMismatch);
        }
        if !z.all_lanes_finite() || y.iter().any(|v| !v.all_lanes_finite()) {
            return Err(InterpolationError::NonFiniteNode);
        }
        TapeScope::rollback_on_err(|| {
            let value = barycentric(&self.x, &self.weights, y, z, std::convert::identity);
            value
                .all_lanes_finite()
                .then_some(value)
                .ok_or(InterpolationError::NonFiniteNode)
        })
    }
}

impl LagrangeInterpolator<f64> {
    /// Evaluate fixed ordinates at an active query, retaining its derivatives
    /// without constructing a vector of active constants.
    pub fn eval_ad<T: Real>(&self, z: T) -> T {
        barycentric(&self.x, &self.weights, &self.y, z, T::from_f64)
    }
}

impl<T: Real> Interpolator1D<T> for LagrangeInterpolator<T> {
    fn eval(&self, z: T) -> T {
        barycentric(&self.x, &self.weights, &self.y, z, std::convert::identity)
    }

    fn derivative(&self, z: T) -> T {
        barycentric_derivative(&self.x, &self.weights, &self.y, z)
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
    weights: Weights,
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
        Self::nodes(n, kind)
            .into_iter()
            .map(|u| Self::map_node(u, a, b))
            .collect()
    }

    fn map_node(u: f64, a: f64, b: f64) -> f64 {
        let mid = a.midpoint(b);
        let half = b.midpoint(-a);
        match u {
            -1. => a,
            1. => b,
            // A rounded midpoint can coincide with an endpoint.
            _ if !half.is_normal() || half.abs() < f64::EPSILON.sqrt() * mid.abs() => {
                a + (b - a) * (0.5 * (1. + u))
            }
            _ => mid + half * u,
        }
    }

    fn normalized<R: Real>(z: R, a: f64, b: f64) -> (R, f64) {
        let half = b.midpoint(-a);
        if half < f64::MIN_POSITIVE {
            // Use [0,1] when the half-width itself can round to zero.
            ((z - a) / (b - a), b - a)
        } else {
            (midpoint_offset(z, a, b) / half, half)
        }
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
        Self::build(a, b, y.len(), kind, |_| Ok(y))
    }

    fn build(
        a: f64,
        b: f64,
        n: usize,
        kind: ChebyshevPointsKind,
        samples: impl FnOnce(&[f64]) -> Result<Vec<T>, InterpolationError>,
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
        let mut xs = crate::checked_buffer(n, InterpolationError::InvalidParameter)?;
        let mut x_unit = Self::nodes(n, kind);
        for &u in &x_unit {
            let x = Self::map_node(u, a, b);
            if !x.is_finite() {
                return Err(InterpolationError::NonFiniteNode);
            }
            if x < a || x > b || xs.last().is_some_and(|&prev| x <= prev) {
                return Err(InterpolationError::NonIncreasingNodes);
            }
            xs.push(x);
        }
        // Keep the closed-form weights unless rounding the physical nodes
        // materially displaced them on the normalized interval.
        let mut displaced = false;
        for (u, &x) in x_unit.iter_mut().zip(&xs) {
            let mark = Self::normalized(x, a, b).0;
            displaced |= (mark - *u).abs() > 64. * f64::EPSILON;
            *u = mark;
        }
        let lambda = if displaced {
            compute_barycentric_weights(&x_unit)?
        } else {
            Self::unit_weights(n, kind)
        };
        let y = samples(&xs)?;
        if y.iter().any(|v| !v.all_lanes_finite()) {
            return Err(InterpolationError::NonFiniteNode);
        }
        Ok(Self {
            weights: Weights::new(&x_unit, lambda),
            x_unit,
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
        TapeScope::rollback_on_err(|| {
            Self::build(a, b, n, kind, |xs| {
                let mut ys = crate::checked_buffer(n, InterpolationError::InvalidParameter)?;
                ys.extend(xs.iter().copied().map(&mut f));
                Ok(ys)
            })
        })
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
        let (u, _) = Self::normalized(z, self.a, self.b);
        barycentric(
            &self.x_unit,
            &self.weights,
            &self.y,
            u,
            std::convert::identity,
        )
    }

    fn derivative(&self, z: T) -> T {
        let (u, scale) = Self::normalized(z, self.a, self.b);
        barycentric_derivative(&self.x_unit, &self.weights, &self.y, u) / scale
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

// Halving a subnormal gap can round its midpoint to a knot. Divide
// by the bandwidth first in that case, retaining both physical distances.
#[inline]
fn gaussian_offset<T: Real>(z: T, a: f64, b: f64, h: f64) -> (T, f64) {
    let distance = b.midpoint(-a);
    if distance.abs() < f64::MIN_POSITIVE {
        let half = ((b - a) / h) * 0.5;
        ((z - a) / h - half, half)
    } else {
        (midpoint_offset(z, a, b) / h, distance / h)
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
    #[inline]
    fn weight<T: Real>(self, z: T, node: f64, anchor: f64, derivative: bool) -> (T, T) {
        match self {
            Self::Gaussian { bandwidth } => {
                // Divide every weight by the nearest node's weight. The log ratio
                // is affine in z and the normalized denominator is at least one.
                if node == anchor {
                    return (T::one(), T::zero());
                }
                let (offset, half) = gaussian_offset(z, anchor, node, bandwidth);
                let slope = half * 2.;
                let k = if offset.val() == 0.0 && !offset.has_nonzero_derivative_lanes() {
                    T::one()
                } else {
                    (offset * slope).exp()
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

        // A consistent primal right-hand side can hide a singular basis.
        // Active node marks also require the inverse to reproduce unit shocks.
        if y.iter().any(|v| v.has_nonzero_derivative_lanes()) {
            let error = &m * &inv_m - DMatrix::identity(n, n);
            if error.iter().any(|v| !v.is_finite() || v.abs() >= inv_tol) {
                return Err(InterpolationError::NonFiniteNode);
            }
        }

        TapeScope::rollback_on_err(|| {
            let mut alpha = vec![T::zero(); n];
            for i in 0..n {
                for j in 0..n {
                    alpha[i] += y[j] * inv_m[(i, j)];
                }
                if !alpha[i].all_lanes_finite() {
                    return Err(InterpolationError::NonFiniteNode);
                }
            }

            let y_primal = DVector::from_iterator(n, y.iter().map(|v| v.val()));
            let alpha_primal = DVector::from_iterator(n, alpha.iter().map(|v| v.val()));
            let scale = y_primal.amax().max(1.0);
            let residual = &m * &alpha_primal - y_primal;
            if residual
                .iter()
                .any(|v| !v.is_finite() || v.abs() >= inv_tol * scale)
            {
                return Err(InterpolationError::NonFiniteNode);
            }
            Ok(Self {
                x,
                y,
                alpha,
                kernel,
                exact_node_fit: true,
            })
        })
    }

    #[inline]
    fn interpolate(&self, z: T, derivative: bool) -> T {
        if !z.all_lanes_finite() {
            return T::from_f64(f64::NAN);
        }
        if self.x.len() != self.alpha.len() || self.y.len() != self.alpha.len() {
            return T::from_f64(f64::NAN);
        }
        if self
            .y
            .iter()
            .all(|v| v.val() == self.y[0].val() && !v.has_nonzero_derivative_lanes())
        {
            return if derivative { T::zero() } else { self.y[0] };
        }
        let i = locate(&self.x, z.val());
        let (a, b) = (self.x[i], self.x[i + 1]);
        let offset = if (b - a).is_subnormal() {
            (z.val() - a) / (b - a) - 0.5
        } else {
            midpoint_offset(z.val(), a, b)
        };
        let nearest = if offset <= 0.0 { i } else { i + 1 };
        if let Kernel1DKind::Quartic { bandwidth } = self.kernel {
            let outside = |node: f64| (z.val() - node).abs() >= bandwidth;
            if (nearest == 0 || outside(self.x[nearest - 1]))
                && (nearest + 1 == self.x.len() || outside(self.x[nearest + 1]))
            {
                return if derivative {
                    T::zero()
                } else if outside(self.x[nearest]) {
                    self.y[nearest]
                } else {
                    self.alpha[nearest]
                };
            }
        }
        if offset == 0.0
            && z.has_nonzero_derivative_lanes()
            && let Kernel1DKind::Gaussian { bandwidth } = self.kernel
        {
            // When only a tied pair contributes, their normalized weights are
            // (1 ± tanh(u))/2. This retains exact zero curvature at the tie.
            let absent = |node| self.kernel.weight(z.val(), node, a, false).0 == 0.0;
            if (i == 0 || absent(self.x[i - 1])) && (i + 2 == self.x.len() || absent(self.x[i + 2]))
            {
                let (offset, rate) = gaussian_offset(z, a, b, bandwidth);
                let t = (offset * rate).tanh();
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

// Apply both one-dimensional operators to the same cell. A finite
// partial can depend on cancelling two overflowing x secants, in which
// case combine the rows in y first. Keep x first on ordinary grids.
#[inline(always)]
fn grid_cell<T: Real>(
    axes: [&[f64]; 2],
    z: &[Vec<T>],
    second: Option<[&[Vec<T>]; 3]>,
    flat: bool,
    query: [T; 2],
    orders: [SplineBasisOrder; 2],
) -> T {
    if !query.iter().all(Real::all_lanes_finite) {
        return T::from_f64(f64::NAN);
    }
    let [x, y] = axes;
    let (xc, yc, clamped_x, clamped_y) = clamp_grid_coords_2d(x, y, flat, query[0], query[1]);
    if (clamped_x && !matches!(orders[0], SplineBasisOrder::Value))
        || (clamped_y && !matches!(orders[1], SplineBasisOrder::Value))
    {
        return T::zero();
    }
    let (i, j) = (locate(x, xc.val()), locate(y, yc.val()));
    let width = x[i + 1] - x[i];
    let transpose = (!matches!(orders[0], SplineBasisOrder::Value)
        || xc.has_nonzero_derivative_lanes())
        && width < 2.
        && [j, j + 1].iter().any(|&col| {
            let delta = z[i + 1][col].val() - z[i][col].val();
            !delta.is_finite() || delta.abs() > f64::MAX * width
        });
    let (a, b) = if transpose { (1, 0) } else { (0, 1) };
    let positions = [i, j];
    let points = [xc, yc];
    let cell = |k: usize| {
        let start = positions[k];
        orders[k].cell(axes[k][start], axes[k][start + 1], points[k])
    };
    let (first, last) = (cell(a), cell(b));
    let row = |table: &[Vec<T>], offset: usize| {
        if transpose {
            [table[i + offset][j], table[i + offset][j + 1]]
        } else {
            [table[i][j + offset], table[i + 1][j + offset]]
        }
    };
    if let Some(d) = second {
        let interpolate = |v: &[Vec<T>], s: &[Vec<T>], k| {
            let [l, r] = row(v, k);
            let [dl, dr] = row(s, k);
            first(l, r, dl, dr)
        };
        last(
            interpolate(z, d[a], 0),
            interpolate(z, d[a], 1),
            interpolate(d[b], d[2], 0),
            interpolate(d[b], d[2], 1),
        )
    } else {
        let interpolate = |k| {
            let [l, r] = row(z, k);
            first(l, r, T::zero(), T::zero())
        };
        last(interpolate(0), interpolate(1), T::zero(), T::zero())
    }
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

    #[inline]
    fn eval_orders(&self, xq: T, yq: T, ox: SplineBasisOrder, oy: SplineBasisOrder) -> T {
        grid_cell(
            [&self.x, &self.y],
            &self.z,
            None,
            self.flat_extrapolation,
            [xq, yq],
            [ox, oy],
        )
    }

    pub fn derivative_xy(&self, xq: T, yq: T) -> T {
        self.eval_orders(
            xq,
            yq,
            SplineBasisOrder::FirstDeriv,
            SplineBasisOrder::FirstDeriv,
        )
    }
}

impl<T: Real> Interpolator2D<T> for BilinearInterpolator<T> {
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
        TapeScope::rollback_on_err(|| Self::build(x, y, z))
    }

    fn build(x: Vec<f64>, y: Vec<f64>, z: Vec<Vec<T>>) -> Result<Self, InterpolationError> {
        let nx = x.len();
        let ny = y.len();

        // 1. Natural spline second derivatives along y for each fixed x_i.
        let along_y = |rows: &[Vec<T>]| {
            rows.iter()
                .map(|row| natural_spline_second_derivs_1d(&y, row))
                .collect::<Result<Vec<_>, _>>()
        };
        let z_yy = along_y(&z)?;

        // 2. Natural spline second derivatives along x for each fixed y_j.
        let mut z_xx = vec![vec![T::zero(); ny]; nx];
        let mut col_buf = vec![T::zero(); nx];
        for j in 0..ny {
            for i in 0..nx {
                col_buf[i] = z[i][j];
            }
            let d2x = natural_spline_second_derivs_1d(&x, &col_buf)?;
            for i in 0..nx {
                z_xx[i][j] = d2x[i];
            }
        }

        // 3. Cross second derivatives z_xxyy via natural spline along y of z_xx[i][..].
        let z_xxyy = along_y(&z_xx)?;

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
        grid_cell(
            [&self.x, &self.y],
            &self.z,
            Some([&self.z_xx, &self.z_yy, &self.z_xxyy]),
            self.flat_extrapolation,
            [xq, yq],
            [ox, oy],
        )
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
