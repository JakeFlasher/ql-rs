//! Strike interpolation of a resolved FX delta smile. Both strikes and annual
//! volatilities are differentiable market inputs; the supplied order is retained.
use ql_ad::Real;
use ql_math::solve_tridiagonal;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxSmileInterpolation {
    Linear,
    /// QuantLib's delta surface calls its local Kruger interpolator "NaturalCubic".
    NaturalCubic,
    /// Kruger with the Hyman filter (inactive on Kruger's limited slopes).
    FinancialCubic,
    /// C2 spline with zero second derivative at both endpoints.
    CubicSpline,
}
#[derive(Clone, Debug, Copy, PartialEq, Eq, Error)]
pub enum FxSmileError {
    #[error("expected one or more strictly increasing positive FX strikes")]
    InvalidKnots,
    #[error("annual volatility must be finite and nonnegative")]
    InvalidVolatility,
    #[error("query strike must be positive and finite")]
    InvalidStrike,
    #[error("unrepresentable smile interpolation")]
    Numerical,
}
#[derive(Clone, Debug, PartialEq)]
pub struct FxSmileSection<T: Real = f64> {
    knots: Vec<(T, T)>,
    // Endpoint slopes in the unit interval, and its cubic coefficient.
    pieces: Vec<[T; 3]>,
    flat_wings: bool,
}
impl<T: Real> FxSmileSection<T> {
    pub fn new(
        knots: Vec<(T, T)>,
        method: FxSmileInterpolation,
        flat_wings: bool,
    ) -> Result<Self, FxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if knots.is_empty()
                || knots
                    .iter()
                    .any(|(k, _)| !k.all_lanes_finite() || k.val() <= 0.)
                || knots.windows(2).any(|w| w[0].0.val() >= w[1].0.val())
            {
                return Err(FxSmileError::InvalidKnots);
            }
            if knots
                .iter()
                .any(|(_, v)| !v.all_lanes_finite() || v.val() < 0.)
            {
                return Err(FxSmileError::InvalidVolatility);
            }
            let mut pieces = Vec::with_capacity(knots.len() - 1);
            if knots.len() > 2 && method != FxSmileInterpolation::Linear {
                // The cubic coefficients use unit-interval slopes. Changing
                // strike units before the solve keeps the secants representable.
                let level = knots[knots.len() - 1].0.val();
                let unit = if level < 1e-50 || knots[0].0.val() > 1e50 {
                    level.max(f64::MIN_POSITIVE)
                } else {
                    1.
                };
                let h = knots
                    .windows(2)
                    .map(|p| (p[1].0 - p[0].0) / unit)
                    .collect::<Vec<_>>();
                let sec = knots
                    .windows(2)
                    .zip(&h)
                    .map(|(p, &w)| (p[1].1 - p[0].1) / w)
                    .collect::<Vec<_>>();
                if h.iter().chain(&sec).any(|v| !v.all_lanes_finite()) {
                    return Err(FxSmileError::Numerical);
                }
                let slopes = match method {
                    FxSmileInterpolation::CubicSpline => spline_slopes(&h, &sec),
                    // A same-sign Kruger slope is at most 2 min(|sL|,|sR|).
                    // Hyman permits at least 3 min; turning points are already
                    // zero. End slopes are <= 1.5 |s|, below Hyman's 3 |s| bound.
                    _ => kruger_slopes(&sec),
                };
                for (i, &width) in h.iter().enumerate() {
                    let dy = knots[i + 1].1 - knots[i].1;
                    let a = slopes[i] * width;
                    let b = slopes[i + 1] * width;
                    pieces.push([a, b, (a - dy) + (b - dy)]);
                }
            } else {
                for p in knots.windows(2) {
                    let dy = p[1].1 - p[0].1;
                    pieces.push([dy, dy, T::zero()]);
                }
            }
            if pieces.iter().flatten().any(|v| !v.all_lanes_finite()) {
                return Err(FxSmileError::Numerical);
            }
            Ok(Self {
                knots,
                pieces,
                flat_wings,
            })
        })
    }
    pub fn knots(&self) -> &[(T, T)] {
        &self.knots
    }

    /// Outside the grid hold the endpoint volatility or continue the nearest
    /// interval's polynomial. An invalid negative extrapolate is not a zero vol.
    /// At an interior knot use the segment on its right; the final knot uses
    /// the segment on its left. At kinks AD follows the selected branch.
    pub fn volatility(&self, strike: T) -> Result<T, FxSmileError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !strike.all_lanes_finite() || strike.val() <= 0. {
                return Err(FxSmileError::InvalidStrike);
            }
            let n = self.knots.len();
            let first = self.knots[0];
            let last = self.knots[n - 1];
            if n == 1 || self.flat_wings && strike.val() < first.0.val() {
                return Ok(first.1);
            }
            if self.flat_wings && strike.val() > last.0.val() {
                return Ok(last.1);
            }
            let i = self
                .knots
                .partition_point(|(x, _)| x.val() <= strike.val())
                .saturating_sub(1)
                .min(n - 2);
            let (x, y) = self.knots[i];
            let (xx, yy) = self.knots[i + 1];
            let [a, b, c] = self.pieces[i];
            let h = xx - x;
            let dy = yy - y;
            // Anchor at the closer endpoint so its value is reproduced exactly,
            // without discarding the sensitivity to movement of that endpoint.
            let (t, base, lin, quad) = if strike.val() - x.val() <= xx.val() - strike.val() {
                ((strike - x) / h, y, a, dy - a - c)
            } else {
                ((strike - xx) / h, yy, b, b - dy + c)
            };
            let vol = c.mul_add(t, quad).mul_add(t, lin).mul_add(t, base);
            if !vol.all_lanes_finite() {
                return Err(FxSmileError::Numerical);
            }
            if vol.val() < 0. {
                return Err(FxSmileError::InvalidVolatility);
            }
            Ok(vol)
        })
    }
}
fn kruger_slopes<T: Real>(sec: &[T]) -> Vec<T> {
    let n = sec.len() + 1;
    let mut d = vec![T::zero(); n];
    for (i, w) in sec.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        // Reciprocal-free harmonic mean; multiply neither tiny nor enormous secants.
        if (a.val() > 0. && b.val() > 0.) || (a.val() < 0. && b.val() < 0.) {
            let (small, large) = if a.val().abs() <= b.val().abs() {
                (a, b)
            } else {
                (b, a)
            };
            d[i + 1] = small / ((T::one() + small / large) * 0.5);
        }
    }
    d[0] = sec[0] + (sec[0] - d[1]) * 0.5;
    d[n - 1] = sec[n - 2] + (sec[n - 2] - d[n - 2]) * 0.5;
    d
}
fn spline_slopes<T: Real>(h: &[T], sec: &[T]) -> Vec<T> {
    let n = h.len() + 1;
    let mut lo = vec![T::one(); n - 1];
    let mut hi = lo.clone();
    let mut rhs = vec![T::zero(); n];
    rhs[0] = sec[0] * 3.;
    rhs[n - 1] = sec[n - 2] * 3.;
    // Normalize the derivative system to diagonal 2, including natural endpoint rows.
    for i in 1..n - 1 {
        let sum = h[i - 1] + h[i];
        lo[i - 1] = h[i] / sum;
        hi[i] = h[i - 1] / sum;
        rhs[i] = (lo[i - 1] * sec[i - 1] + hi[i] * sec[i]) * 3.;
    }
    let mut out = vec![T::zero(); n];
    let mut scratch = out.clone();
    solve_tridiagonal(
        &lo,
        &vec![T::from_f64(2.); n],
        &hi,
        &rhs,
        &mut out,
        &mut scratch,
    );
    out
}
