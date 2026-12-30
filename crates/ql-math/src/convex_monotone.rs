//! Hagan & West (2006) convex-monotone interpolation with QuantLib's
//! quadratic blend, positivity adjustment and optional final flat period.

use crate::interpolation::{InterpolationError, Interpolator1D, validate_nodes_min};
use crate::interpolation_ext::{Primitive, primitive_nodes};
use crate::sample_moments::magnitude_unit;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};

#[derive(Debug, Clone, Copy)]
enum Measure {
    Value,
    Integral,
    Slope,
    Curvature,
}

// In normalized coordinates each non-quadratic section has up to two
// parabolic edges tangent to the same level. The interval between them
// can have zero length. Keep both widths instead of subtracting from one.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Profile<T: Real> {
    Quadratic {
        change: T,
        bend: T,
    },
    Edges {
        widths: [T; 2],
        heights: [T; 2],
        level: T,
        gap: T,
        extend_zero: bool,
    },
}

impl<T: Real> Profile<T> {
    fn positive_edges(
        ends: [T; 2],
        widths: [T; 2],
        average: T,
        mass: T,
        extend_zero: bool,
    ) -> Self {
        // Scale the widths so the two positive edges have the quoted area.
        let ratio = average / mass;
        Self::Edges {
            widths: widths.map(|w| w * ratio),
            heights: ends,
            level: T::zero(),
            gap: T::one() - ratio,
            extend_zero,
        }
    }

    fn quadratic([l, r]: [T; 2], [a, b]: [T; 2], average: T, positive: bool) -> Self {
        if positive && (l.val() + r.val()) > 3. * average.val() {
            // At the first interior zero the two parabolas meet in
            // the ratio sqrt(l):sqrt(r). A smaller mean needs a flat floor.
            let root = |x: T| if x.val() > 0. { x.sqrt() } else { T::zero() };
            let (a, b) = (root(l), root(r));
            let mass = (l + r - a * b) / 3.;
            if average.val() < mass.val() {
                return Self::positive_edges(
                    [l, r],
                    [a / (a + b), b / (a + b)],
                    average,
                    mass,
                    a.val() == 0.,
                );
            }
            // Near first contact evaluate from the minimum. Its height
            // (l*r−s²)/bend is nonnegative, including at a double root.
            let s = l + r - average * 3.;
            let bend = l + r + s * 2.;
            let level = (average - mass) * 3. * (a * b + s) / bend;
            return Self::Edges {
                widths: [(l + s) / bend, (r + s) / bend],
                heights: [l - level, r - level],
                level,
                gap: T::zero(),
                extend_zero: false,
            };
        }
        Self::Quadratic {
            bend: (a + b) * 3.,
            change: b - a,
        }
    }

    fn convex(f: [T; 2], [a, b]: [T; 2], average: T, bounds: [f64; 2], positive: bool) -> Self {
        let [l, r] = f;

        let [lower, upper] = bounds;
        let bounded = [T::from_f64(lower), T::from_f64(upper)];
        let widths = if a.val() != 0.
            && b.val() != 0.
            && a.val().is_sign_negative() != b.val().is_sign_negative()
        {
            // Equations 49–52. Compress the nonconstant edge until the
            // monotonicity bound applies, then switch to the two-edge case.
            let i = usize::from(a.val().abs() < b.val().abs());
            let (small, big) = if i == 0 { (b, a) } else { (a, b) };
            let width = small * 3. / (small - big);
            if width.val() > lower {
                let mut widths = [T::zero(); 2];
                widths[i] = width;
                return Self::Edges {
                    widths,
                    level: f[1 - i],
                    heights: if i == 0 {
                        [a - b, T::zero()]
                    } else {
                        [T::zero(), b - a]
                    },
                    gap: T::one() - width,
                    extend_zero: false,
                };
            }
            [bounded[i], bounded[1 - i]]
        } else {
            // Equations 53–56. The shorter width can be less than one ulp
            // at the far endpoint, even for an ordinary length interval.
            let sum = a + b;
            let ratio = [b / sum, a / sum];
            if ratio[0].val() < lower {
                bounded
            } else if ratio[1].val() < lower {
                [bounded[1], bounded[0]]
            } else {
                ratio
            }
        };
        let [u, v] = widths;
        let offset = -(a * u + b * v) * 0.5;
        let level = average + offset;
        if positive && level.val() <= 0. {
            let mass = (u * l + v * r) / 3.;
            if mass.val() > 0. {
                return Self::positive_edges(f, widths, average, mass, false);
            }
        }
        Self::Edges {
            widths,
            heights: [a - offset, b - offset],
            level,
            gap: T::zero(),
            extend_zero: false,
        }
    }

    fn finite(&self) -> bool {
        match *self {
            Self::Quadratic { bend, change } => {
                bend.all_lanes_finite() && change.all_lanes_finite()
            }
            Self::Edges {
                widths,
                heights,
                level,
                gap,
                ..
            } => {
                widths.iter().chain(&heights).all(Real::all_lanes_finite)
                    && level.all_lanes_finite()
                    && gap.all_lanes_finite()
            }
        }
    }

    // Work from the nearer endpoint. The section value, primitive from
    // that endpoint and slope all use the same local parabolic coordinate.
    #[inline]
    fn sample(&self, x: T, side: usize, ends: [T; 2], measure: Measure) -> T {
        let (start, end) = (ends[side], ends[1 - side]);
        match *self {
            Self::Quadratic { bend, change } => {
                let linear = if side == 0 { change } else { -change } - bend;
                match measure {
                    Measure::Value => start + x * (linear + bend * x),
                    Measure::Integral => x * (start + x * (linear * 0.5 + bend * x / 3.)),
                    Measure::Slope => linear + bend * x * 2.,
                    Measure::Curvature => bend * 2.,
                }
            }
            Self::Edges {
                widths,
                heights,
                level,
                gap,
                extend_zero,
            } => {
                let (near_height, far_height) = (heights[side], heights[1 - side]);
                let (w, other) = (widths[side], widths[1 - side]);
                // A clipped quadratic with a zero initial mark continues
                // the original parabola to the left of the grid.
                if extend_zero && side == 0 && x.val() <= 0. {
                    let u = x / other;
                    return match measure {
                        Measure::Value => end * u * u,
                        Measure::Integral => end * u * u * x / 3.,
                        Measure::Slope => end * u * 2. / other,
                        Measure::Curvature => end * 2. / other / other,
                    };
                }
                let from_start = w.val() > 0.
                    && (x.val() < w.val()
                        || x.val() == w.val() && (side == 0 || gap.val() > 0. && other.val() > 0.));
                if from_start {
                    let u = x / w;
                    let rem = T::one() - u;
                    return match measure {
                        Measure::Value if u.val() < 0.5 => {
                            start - near_height * u * (T::from_f64(2.) - u)
                        }
                        Measure::Value => level + near_height * rem * rem,
                        Measure::Integral => x * (start - near_height * u * (T::one() - u / 3.)),
                        Measure::Slope => -near_height * rem * 2. / w,
                        Measure::Curvature => near_height * 2. / w / w,
                    };
                }
                let boundary = w + gap;
                let from_end = other.val() > 0.
                    && (x.val() > boundary.val()
                        || x.val() == boundary.val()
                            && (side == 1 || gap.val() > 0. && w.val() > 0.));
                let base = || level * x + near_height * w / 3.;
                if !from_end {
                    return match measure {
                        Measure::Value => level,
                        Measure::Integral => base(),
                        Measure::Slope | Measure::Curvature => T::zero(),
                    };
                }
                let u = (x - boundary) / other;
                match measure {
                    Measure::Value => level + far_height * u * u,
                    Measure::Integral => base() + far_height * other * u * u * u / 3.,
                    Measure::Slope => far_height * u * 2. / other,
                    Measure::Curvature => far_height * 2. / other / other,
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Section<T: Real> {
    ends: [T; 2],
    unit: f64,
    flat: bool,
    primary: Profile<T>,
    secondary: Option<(Profile<T>, f64)>,
}

impl<T: Real> Section<T> {
    #[inline]
    fn new(
        mut ends: [T; 2],
        adjust: impl FnOnce([T; 2], f64) -> [T; 2],
        average: T,
        quadraticity: f64,
        monotonicity: f64,
        positive: bool,
        flat: bool,
    ) -> Result<Self, InterpolationError> {
        let flat = flat || (positive && average.val() == 0.);
        if flat {
            ends = [average; 2];
        }
        let size = ends[0]
            .val()
            .abs()
            .max(ends[1].val().abs())
            .max(average.val().abs());
        let unit = if size > 0. && !(1e-120..=1e120).contains(&size) {
            magnitude_unit(size)
        } else {
            1.
        };
        let avg = if unit == 1. {
            average
        } else {
            ends = ends.map(|y| y / unit);
            average / unit
        };
        let g = if flat {
            [T::zero(); 2]
        } else {
            adjust(ends.map(|x| x - avg), unit)
        };
        let [a, b] = g.map(T::val);
        let flat_tol = 1e-14 * avg.val().abs().max(f64::MIN_POSITIVE);
        let quadratic = || Profile::quadratic(ends, g, avg, positive);
        let pure = quadraticity == 1.
            || a.abs().max(b.abs()) <= flat_tol
            || a > 0. && -0.5 * a >= b && b >= -2. * a
            || a < 0. && -0.5 * a <= b && b <= -2. * a;
        let (primary, secondary) = if pure {
            (quadratic(), None)
        } else {
            let bounds = [(1. - monotonicity) * 0.5, (1. + monotonicity) * 0.5];
            let profile = Profile::convex(ends, g, avg, bounds, positive);
            (
                profile,
                (quadraticity > 0.).then(|| (quadratic(), quadraticity)),
            )
        };
        if !primary.finite() || secondary.is_some_and(|(p, _)| !p.finite()) {
            return Err(InterpolationError::NonFiniteNode);
        }
        Ok(Self {
            ends,
            unit,
            flat,
            primary,
            secondary,
        })
    }

    #[cold]
    fn scaled(&self, z: T, start: f64, end: f64, side: usize, measure: Measure) -> T {
        // Differentiate in physical units. A unit query can produce
        // an unrepresentable slope or curvature in normalized time.
        let w = ScaledJetCoeff::from_f64;
        let span = w(end) - w(start);
        let x = T::from_f64(((w(z.val()) - w(start)) / span).to_f64());
        let eval = |m| self.sample(x, side, m);
        let scale = match measure {
            Measure::Integral => w(self.unit) * span,
            Measure::Value => w(self.unit),
            Measure::Slope => w(self.unit) / span,
            Measure::Curvature => w(self.unit) / span / span,
        };
        let value = eval(measure);
        if z.has_nonzero_derivative_lanes() {
            let (d1, d2) = match measure {
                Measure::Integral => (eval(Measure::Value), eval(Measure::Slope)),
                Measure::Value => (eval(Measure::Slope), eval(Measure::Curvature)),
                Measure::Slope => (eval(Measure::Curvature), T::zero()),
                Measure::Curvature => (T::zero(), T::zero()),
            };
            let delta = z - z.val();
            T::sum_products(&[
                (scale, [value, T::one(), T::one()]),
                (scale / span, [delta, d1, T::one()]),
                (scale / span / span * 0.5, [delta, delta, d2]),
            ])
        } else {
            T::sum_products(&[(scale, [value])])
        }
    }

    #[inline]
    fn sample(&self, u: T, side: usize, measure: Measure) -> T {
        let main = self.primary.sample(u, side, self.ends, measure);
        if let Some((q, weight)) = &self.secondary {
            main + (q.sample(u, side, self.ends, measure) - main) * *weight
        } else {
            main
        }
    }
}

#[inline]
fn junction<T: Real>([a, b, c]: [f64; 3], left: T, right: T) -> T {
    let (h0, h1) = (b - a, c - b);
    let span = h0 + h1;
    if span.is_normal() {
        let (x, y) = (h1 / span, h0 / span);
        if x.is_normal() && y.is_normal() {
            return left * x + right * y;
        }
    }
    let w = ScaledJetCoeff::from_f64;
    let h = w(c) - w(a);
    T::sum_products(&[((w(c) - w(b)) / h, [left]), ((w(b) - w(a)) / h, [right])])
}

// A short interval can have adjacent forwards rounding almost to its
// quoted average. Evaluate g = (neighbour − average) times the adjacent
// width weight directly, before any division by the short interval.
#[inline]
fn section_deviations<T: Real>(
    x: &[f64],
    y: &[T],
    i: usize,
    mut g: [T; 2],
    unit: f64,
    positive: bool,
) -> [T; 2] {
    let h = x[i] - x[i - 1];
    let w = ScaledJetCoeff::from_f64;
    let length = || w(x[i]) - w(x[i - 1]);
    for (side, j) in [i - 1, i + 1].into_iter().enumerate() {
        if j == 0 || j == x.len() {
            continue;
        }
        let (a, b) = (x[i + side - 2], x[i + side]);
        if h < 1e-5 * (b - a) {
            let weight = length() / (w(b) - w(a)) / unit;
            g[side] = T::sum_products(&[(weight, [y[j]]), (-weight, [y[i]])]);
            if (i == 1 || i + 1 == x.len())
                && (!positive || g[side].val() * 0.5 <= y[i].val() / unit)
            {
                g[1 - side] = g[side] * -0.5;
            }
        }
    }
    g
}

#[inline]
fn natural_end<T: Real>(average: T, neighbour: T, positive: bool) -> T {
    let f = if average.val().abs() > f64::MAX * 0.5 {
        let w = ScaledJetCoeff::from_f64;
        T::sum_products(&[(w(1.5), [average]), (w(-0.5), [neighbour])])
    } else {
        average * 1.5 - neighbour * 0.5
    };
    if positive && f.val() < 0. {
        T::zero()
    } else {
        f
    }
}

/// Hagan & West (2006) convex-monotone 1D interpolator with QuantLib's
/// blending and endpoint conventions.
///
/// For input grid `x_0 < x_1 < ... < x_{n-1}` and discrete section averages `y_1, ..., y_{n-1}`
/// (`y_0` is validated for finiteness and ignored per QuantLib's `dataSizeAdjustment = 1`
/// convention), constructs section-wise monotone/quadratic forward curves whose integral over
/// `[x_{i-1}, x_i]` recovers `(x_i - x_{i-1}) * y_i` identically.
/// With `force_positive`, a quadratic is clipped only if its minimum
/// inside the interval would be negative. Roots outside the interval
/// leave the section unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexMonotoneInterpolator<T: Real = f64> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    pub quadraticity: f64,
    pub monotonicity: f64,
    pub force_positive: bool,
    pub constant_last_period: bool,
    sections: Vec<Section<T>>,
    primitive: Vec<Primitive<T>>,
    extrapolation: T,
}

impl<T: Real> ConvexMonotoneInterpolator<T> {
    pub const DEFAULT_QUADRATICITY: f64 = 0.3;
    pub const DEFAULT_MONOTONICITY: f64 = 0.7;
    pub const DEFAULT_FORCE_POSITIVE: bool = false;

    pub fn new(
        xs: Vec<f64>,
        ys: Vec<T>,
        quadraticity: f64,
        monotonicity: f64,
        force_positive: bool,
    ) -> Self {
        Self::try_new(xs, ys, quadraticity, monotonicity, force_positive)
            .expect("valid convex-monotone interpolation inputs")
    }

    pub fn new_default(xs: Vec<f64>, ys: Vec<T>) -> Self {
        Self::try_default(xs, ys).expect("valid convex-monotone interpolation inputs")
    }

    pub fn try_default(xs: Vec<f64>, ys: Vec<T>) -> Result<Self, InterpolationError> {
        Self::try_new(
            xs,
            ys,
            Self::DEFAULT_QUADRATICITY,
            Self::DEFAULT_MONOTONICITY,
            Self::DEFAULT_FORCE_POSITIVE,
        )
    }

    pub fn try_new(
        xs: Vec<f64>,
        ys: Vec<T>,
        quadraticity: f64,
        monotonicity: f64,
        force_positive: bool,
    ) -> Result<Self, InterpolationError> {
        Self::try_with_options(xs, ys, quadraticity, monotonicity, force_positive, false)
    }

    pub fn try_with_options(
        xs: Vec<f64>,
        ys: Vec<T>,
        quadraticity: f64,
        monotonicity: f64,
        force_positive: bool,
        constant_last_period: bool,
    ) -> Result<Self, InterpolationError> {
        TapeScope::rollback_on_err(|| {
            validate_nodes_min(&xs, &ys, 2)?;
            if !quadraticity.is_finite() || !monotonicity.is_finite() {
                return Err(InterpolationError::NonFiniteNode);
            }
            if !(0.0..=1.0).contains(&quadraticity) || !(0.0..=1.0).contains(&monotonicity) {
                return Err(InterpolationError::InvalidParameter);
            }
            if force_positive && ys[1..].iter().any(|v| v.val() < 0.0) {
                return Err(InterpolationError::NonPositiveNode);
            }

            let n = xs.len();
            let primitive = primitive_nodes(&xs, &ys[1..])?;
            let mut f = vec![ys[1]; n];
            if n > 2 {
                for i in 1..n - 1 {
                    f[i] = junction([xs[i - 1], xs[i], xs[i + 1]], ys[i], ys[i + 1]);
                }
                f[0] = natural_end(ys[1], f[1], force_positive);
                f[n - 1] = natural_end(ys[n - 1], f[n - 2], force_positive);
                if f.iter().any(|x| !x.all_lanes_finite()) {
                    return Err(InterpolationError::NonFiniteNode);
                }
            }
            let mut sections = Vec::with_capacity(n - 1);
            for i in 1..n {
                sections.push(Section::new(
                    [f[i - 1], f[i]],
                    |g, unit| section_deviations(&xs, &ys, i, g, unit, force_positive),
                    ys[i],
                    quadraticity,
                    monotonicity,
                    force_positive,
                    constant_last_period && i == n - 1,
                )?);
            }
            let last = &sections[n - 2];
            let extrapolation = if last.flat { ys[n - 1] } else { f[n - 1] };
            Ok(Self {
                x: xs,
                y: ys,
                quadraticity,
                monotonicity,
                force_positive,
                constant_last_period,
                sections,
                primitive,
                extrapolation,
            })
        })
    }

    #[inline]
    fn sample(&self, z: T, measure: Measure) -> T {
        if !z.all_lanes_finite() || self.x.len() != self.primitive.len() {
            return T::from_f64(f64::NAN);
        }
        let last = self.x.len() - 1;
        if z.val() >= self.x[last] || last == 1 {
            let i = if last == 1 && z.val() < self.x[last] {
                0
            } else {
                last
            };
            return match measure {
                Measure::Value => self.extrapolation,
                Measure::Slope | Measure::Curvature => T::zero(),
                Measure::Integral => self.primitive[i].extend(z, self.x[i], self.extrapolation),
            };
        }
        // QuantLib searches the right endpoints with upper_bound.
        let i = self.x[1..].partition_point(|&x| x <= z.val());
        let (a, b) = (self.x[i], self.x[i + 1]);
        let section = &self.sections[i];
        if section.flat {
            let rate = section.ends[0] * section.unit;
            return match measure {
                Measure::Value => rate,
                Measure::Integral => self.primitive[i].extend(z, a, rate),
                Measure::Slope | Measure::Curvature => T::zero(),
            };
        }
        let side = usize::from(z.val() > a.midpoint(b));
        let (start, end) = if side == 0 { (a, b) } else { (b, a) };
        let width = end - start;
        let unit = section.unit;
        let result = if (1e-100..=1e100).contains(&width.abs())
            && (unit == 1. || ((width * unit).is_normal() && (unit / width).is_normal()))
            && (z.val() - start).is_finite()
        {
            let x = (z - start) / width;
            let value = section.sample(x, side, measure);
            match measure {
                Measure::Value => value * unit,
                Measure::Integral => value * (width * unit),
                Measure::Slope => value * (unit / width),
                Measure::Curvature => value * (unit / width / width),
            }
        } else {
            section.scaled(z, start, end, side, measure)
        };
        if matches!(measure, Measure::Integral) {
            self.primitive[i + side].plus(result)
        } else {
            result
        }
    }

    #[inline]
    pub fn eval(&self, z: T) -> T {
        self.sample(z, Measure::Value)
    }

    #[inline]
    pub fn primitive(&self, z: T) -> T {
        self.sample(z, Measure::Integral)
    }

    #[inline]
    pub fn derivative(&self, z: T) -> T {
        self.sample(z, Measure::Slope)
    }
}

impl<T: Real> Interpolator1D<T> for ConvexMonotoneInterpolator<T> {
    fn eval(&self, x: T) -> T {
        ConvexMonotoneInterpolator::eval(self, x)
    }

    fn derivative(&self, x: T) -> T {
        ConvexMonotoneInterpolator::derivative(self, x)
    }
}
