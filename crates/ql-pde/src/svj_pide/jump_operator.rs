//! Non-local jump integral operators on non-uniform log-spot grids (`SinhGrid1D`),
//! generic over `<T: Real>`:
//!
//! - **Kou double-exponential jumps**: exact Toivanen (2008) $O(N_x)$ recursive
//!   piecewise-exponential sweep across non-uniform cells ($O(N_x N_v)$ per step,
//!   zero $O(N_x^2)$ dense jump matrix) with exact analytical wing tails.
//! - **Merton Gaussian jumps**: exact analytical wing tails paired with either
//!   adaptive cell Gaussian quadrature (exact piecewise-linear cell moments with
//!   cancellation-free Gauss–Legendre on narrow cells) or mapped
//!   Gaussian-weighted Gauss–Legendre quadrature mapped onto `SinhGrid1D`.

use super::{MertonQuadratureMode, SvjJumpLaw, SvjPideError};
use ql_ad::{Real, TapeScope};
use ql_math::quadrature::gauss_legendre;

fn validate_x_nodes(x_nodes: &[f64]) -> Result<(), SvjPideError> {
    if x_nodes.len() < 3 || x_nodes.iter().any(|x| !x.is_finite()) {
        return Err(SvjPideError::InvalidGrid(
            "jump operator requires at least 3 finite x nodes",
        ));
    }
    if x_nodes.windows(2).any(|w| w[1] <= w[0]) {
        return Err(SvjPideError::InvalidGrid(
            "x_nodes must be strictly increasing and finite",
        ));
    }
    Ok(())
}

/// Asymptotic affine-in-$S$ wing specification outside $[x_0, x_{N_x - 1}]$:
/// $$u(z) = \begin{cases} A_L + B_L e^z, & z < x_0, \\ A_R + B_R e^z, & z > x_{N_x - 1}. \end{cases}$$
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WingAsymptotic<T: Real = f64> {
    pub a_left: T,
    pub b_left: T,
    pub a_right: T,
    pub b_right: T,
}

impl<T: Real> Default for WingAsymptotic<T> {
    fn default() -> Self {
        Self {
            a_left: T::zero(),
            b_left: T::zero(),
            a_right: T::zero(),
            b_right: T::zero(),
        }
    }
}

impl<T: Real> WingAsymptotic<T> {
    #[inline]
    pub fn constant(left: T, right: T) -> Self {
        Self {
            a_left: left,
            b_left: T::zero(),
            a_right: right,
            b_right: T::zero(),
        }
    }

    #[inline]
    pub fn eval_left(&self, z: T) -> T {
        if self.b_left.val() == 0.0 && !self.b_left.has_nonzero_derivative_lanes() {
            self.a_left
        } else {
            self.a_left + self.b_left * z.exp()
        }
    }

    #[inline]
    pub fn eval_right(&self, z: T) -> T {
        if self.b_right.val() == 0.0 && !self.b_right.has_nonzero_derivative_lanes() {
            self.a_right
        } else {
            self.a_right + self.b_right * z.exp()
        }
    }
}

/// Exact Toivanen (2008) piecewise-linear cell weights for exponential kernel $e^{-a s}$:
/// - `exp_neg_a` $= e^{-a}$
/// - `w0` $= \frac{1 - e^{-a}}{a} - e^{-a}$ (weight on the far endpoint of the cell)
/// - `w1` $= 1 - \frac{1 - e^{-a}}{a}$ (weight on the near endpoint of the cell)
///
/// Satisfies $w_0(a) + w_1(a) = 1 - e^{-a}$ and $w_0(a), w_1(a) > 0$ for all $a > 0$.
#[inline]
pub(crate) fn toivanen_exp_weights<T: Real>(a: T) -> (T, T, T) {
    let exp_neg_a = (-a).exp();
    if a.val().abs() <= 1e-2 {
        let near = a * ql_math::ou_moments::decay_moment2(a);
        (exp_neg_a, -(-a).exp_m1() - near, near)
    } else {
        let ratio = -(-a).exp_m1() / a;
        (exp_neg_a, ratio - exp_neg_a, T::one() - ratio)
    }
}

/// Precomputed $O(N_x)$ Toivanen (2008) recursive operator for Kou double-exponential jumps.
#[derive(Clone, Debug)]
pub struct KouToivanenOperator<T: Real> {
    nx: usize,
    x0: f64,
    x_last: f64,
    p_up: T,
    q_down: T,
    eta_up: T,
    eta_down: T,
    exp_down: Vec<T>,
    w0_down: Vec<T>,
    w1_down: Vec<T>,
    exp_up: Vec<T>,
    w0_up: Vec<T>,
    w1_up: Vec<T>,
}

impl<T: Real> KouToivanenOperator<T> {
    pub fn new(x_nodes: &[f64], p_up: T, eta_up: T, eta_down: T) -> Result<Self, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            validate_x_nodes(x_nodes)?;
            SvjJumpLaw::KouDoubleExp {
                p_up,
                eta_up,
                eta_down,
            }
            .validate()?;
            let nx = x_nodes.len();
            let q_down = T::one() - p_up;
            let mut exp_down = Vec::with_capacity(nx - 1);
            let mut w0_down = Vec::with_capacity(nx - 1);
            let mut w1_down = Vec::with_capacity(nx - 1);
            let mut exp_up = Vec::with_capacity(nx - 1);
            let mut w0_up = Vec::with_capacity(nx - 1);
            let mut w1_up = Vec::with_capacity(nx - 1);
            for i in 0..nx - 1 {
                let h = x_nodes[i + 1] - x_nodes[i];
                let (ed, w0d, w1d) = toivanen_exp_weights(eta_down * h);
                let (eu, w0u, w1u) = toivanen_exp_weights(eta_up * h);
                exp_down.push(ed);
                w0_down.push(q_down * w0d);
                w1_down.push(q_down * w1d);
                exp_up.push(eu);
                w0_up.push(p_up * w0u);
                w1_up.push(p_up * w1u);
            }
            Ok(Self {
                nx,
                x0: x_nodes[0],
                x_last: x_nodes[nx - 1],
                p_up,
                q_down,
                eta_up,
                eta_down,
                exp_down,
                w0_down,
                w1_down,
                exp_up,
                w0_up,
                w1_up,
            })
        })
    }

    /// Evaluate the full jump integral $\mathcal{I}(u)(x_i) = \int_{-\infty}^\infty u(z) g(z - x_i)\,dz$
    /// for a 1D slice `u_col` of length `nx` into `out_col` in strict $O(N_x)$ operations.
    pub fn eval_slice_1d(&self, u_col: &[T], wing: WingAsymptotic<T>, out_col: &mut [T]) {
        let nx = self.nx;
        debug_assert_eq!(u_col.len(), nx);
        debug_assert_eq!(out_col.len(), nx);

        // Exact analytical left wing tail at i = 0:
        // I_0^- = q_down * (A_L + B_L * exp(x_0) * eta_down / (eta_down + 1)).
        let mut i_minus = if wing.b_left.val() == 0.0 && !wing.b_left.has_nonzero_derivative_lanes()
        {
            self.q_down * wing.a_left
        } else {
            self.q_down
                * (wing.a_left
                    + wing.b_left * (self.eta_down / (self.eta_down + T::one())) * self.x0.exp())
        };
        out_col[0] = i_minus;
        for i in 0..nx - 1 {
            i_minus = self.exp_down[i] * i_minus
                + self.w0_down[i] * u_col[i]
                + self.w1_down[i] * u_col[i + 1];
            out_col[i + 1] = i_minus;
        }

        // Exact analytical right wing tail at i = nx - 1:
        // I_{nx-1}^+ = p_up * (A_R + B_R * exp(x_{nx-1}) * eta_up / (eta_up - 1)).
        let mut i_plus = if wing.b_right.val() == 0.0
            && !wing.b_right.has_nonzero_derivative_lanes()
        {
            self.p_up * wing.a_right
        } else {
            self.p_up
                * (wing.a_right
                    + wing.b_right * (self.eta_up / (self.eta_up - T::one())) * self.x_last.exp())
        };
        out_col[nx - 1] += i_plus;
        for i in (0..nx - 1).rev() {
            i_plus =
                self.exp_up[i] * i_plus + self.w1_up[i] * u_col[i] + self.w0_up[i] * u_col[i + 1];
            out_col[i] += i_plus;
        }
    }

    /// Apply $\mathcal{I}(u)$ across all $N_v$ variance slices (row-major `[i * nv + j]`)
    /// in strict $O(N_x N_v)$ time using a reusable 1D scratch buffer of length `nx`.
    pub fn apply_2d<F>(&self, u: &[T], nv: usize, wing_for_v: F, scale: T, out: &mut [T])
    where
        F: FnMut(usize) -> WingAsymptotic<T>,
    {
        apply_2d_with(self.nx, u, nv, wing_for_v, scale, out, |c, w, o| {
            self.eval_slice_1d(c, w, o);
        });
    }
}

fn apply_2d_with<T: Real, F, E>(
    nx: usize,
    u: &[T],
    nv: usize,
    mut wing_for_v: F,
    scale: T,
    out: &mut [T],
    mut eval_slice: E,
) where
    F: FnMut(usize) -> WingAsymptotic<T>,
    E: FnMut(&[T], WingAsymptotic<T>, &mut [T]),
{
    debug_assert_eq!(u.len(), nx * nv);
    debug_assert_eq!(out.len(), nx * nv);
    let mut col_u = vec![T::zero(); nx];
    let mut col_out = vec![T::zero(); nx];
    for j in 0..nv {
        for i in 0..nx {
            col_u[i] = u[i * nv + j];
        }
        let wing = wing_for_v(j);
        eval_slice(&col_u, wing, &mut col_out);
        for i in 0..nx {
            out[i * nv + j] = scale * col_out[i];
        }
    }
}

/// 6-point Gauss–Legendre nodes and weights on $[0, 1]$ for cancellation-free
/// integration of narrow Gaussian cells ($\Delta z < 0.25$).
const GL6_NODES_01: [f64; 6] = [
    0.033_765_242_898_423_99,
    0.169_395_306_766_867_74,
    0.380_690_406_958_401_55,
    0.619_309_593_041_598_5,
    0.830_604_693_233_132_3,
    0.966_234_757_101_576,
];
const GL6_WEIGHTS_01: [f64; 6] = [
    0.085_662_246_189_585_17,
    0.180_380_786_524_069_3,
    0.233_956_967_286_345_52,
    0.233_956_967_286_345_52,
    0.180_380_786_524_069_3,
    0.085_662_246_189_585_17,
];

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

// Past 80 standard deviations the omitted Gaussian correction remains
// negligible even under two large derivative seeds. Avoid dividing by a
// tiny sigma on that branch.
fn standardized<T: Real>(distance: T, sigma: T) -> T {
    if distance.val().abs() > 80. * sigma.val() {
        T::from_f64(80_f64.copysign(distance.val()))
    } else {
        distance / sigma
    }
}

fn interval_mass<T: Real>(z0: T, z1: T) -> T {
    if z0.val() > 0. {
        (-z0).norm_cdf() - (-z1).norm_cdf()
    } else {
        z1.norm_cdf() - z0.norm_cdf()
    }
}

// Completing the square gives exp(m + sigma²/2) Phi(tilted).
// In the tail combine the exponential and density at the finite boundary.
fn exponential_wing<T: Real>(log_moment: T, boundary: f64, z: T, tilted: T) -> T {
    if tilted.val() < -6. {
        (T::from_f64(boundary) - z * z * 0.5).exp()
            * INV_SQRT_2PI
            * ql_math::normal_mills_ratio_ad(-tilted)
    } else {
        log_moment.exp() * tilted.norm_cdf()
    }
}

/// Gaussian cell weights for the piecewise-linear interpolant between two
/// distances from the conditional mean. Use physical distances in the first
/// moment to retain a narrow jump even if the standardized span overflows.
fn merton_cell_weights<T: Real>(left: T, right: T, width: f64, sigma: T) -> (T, T) {
    let z0 = standardized(left, sigma);
    if width < 0.25 * sigma.val() {
        let dz = T::from_f64(width) / sigma;
        let mut c_left = T::zero();
        let mut c_right = T::zero();
        for (&s, &w) in GL6_NODES_01.iter().zip(GL6_WEIGHTS_01.iter()) {
            let z = z0 + dz * s;
            let phi_w = z.norm_pdf() * w;
            c_left += phi_w * (1.0 - s);
            c_right += phi_w * s;
        }
        (dz * c_left, dz * c_right)
    } else {
        let z1 = standardized(right, sigma);
        let prob = interval_mass(z0, z1);
        let moment = sigma * (z0.norm_pdf() - z1.norm_pdf());
        (
            (right * prob - moment) / width,
            (moment - left * prob) / width,
        )
    }
}

#[derive(Clone, Debug)]
enum Interior<T> {
    Cells {
        first: usize,
        weights: Vec<T>,
    },
    Quadrature {
        points: Vec<(usize, T, T)>,
        multiplier: T,
    },
}

impl<T: Real> Interior<T> {
    fn mapped(x: &[f64], m: T, sigma: T, z0: T, z1: T, nodes: &[f64], weights: &[f64]) -> Self {
        let mass = interval_mass(z0, z1);
        let a = z0.max_val(T::from_f64(-12.));
        let b = z1.min_val(T::from_f64(12.));
        let mid = (a + b) * 0.5;
        let half = (b - a) * 0.5;
        let mut points = Vec::new();
        let mut total = T::zero();
        if b.val() > a.val() && mass.val() > 0. {
            points.reserve(nodes.len());
            for (&node, &weight) in nodes.iter().zip(weights) {
                let t = mid + half * node;
                let location = m + sigma * t;
                let k = x
                    .partition_point(|&z| z <= location.val())
                    .clamp(1, x.len() - 1)
                    - 1;
                let frac = (location - x[k]) / (x[k + 1] - x[k]);
                let w = (t * t * (-0.5)).exp() * INV_SQRT_2PI * half * weight;
                total += w;
                points.push((k, frac, w));
            }
        }
        Self::Quadrature {
            points,
            multiplier: if total.val() > 0. {
                mass / total
            } else {
                T::zero()
            },
        }
    }

    fn cells(x: &[f64], xi: f64, mu: T, sigma: T) -> Self {
        let n = x.len();
        let distance = |v: f64| T::from_f64(v - xi) - mu;
        let cutoff = 9.5 * sigma.val();
        let first = x
            .partition_point(|&v| (v - xi) - mu.val() < -cutoff)
            .saturating_sub(1)
            .min(n - 2);
        let last = x
            .partition_point(|&v| (v - xi) - mu.val() <= cutoff)
            .clamp(first + 1, n - 1);
        let mut weights = vec![T::zero(); last - first + 1];
        for k in first..last {
            let (left, right) =
                merton_cell_weights(distance(x[k]), distance(x[k + 1]), x[k + 1] - x[k], sigma);
            weights[k - first] += left;
            weights[k + 1 - first] += right;
        }
        Self::Cells { first, weights }
    }
}

/// Banded interpolation coefficients and exact Gaussian tails for one log-spot node.
#[derive(Clone, Debug)]
struct MertonRow<T> {
    interior: Interior<T>,
    left_const: T,
    left_exp: T,
    right_const: T,
    right_exp: T,
}

impl<T: Real> MertonRow<T> {
    fn new(x: &[f64], xi: f64, mu: T, sigma: T, rule: Option<(&[f64], &[f64])>) -> Self {
        let n = x.len();
        let m = T::from_f64(xi) + mu;
        let zero = T::zero();
        let one = T::one();
        let mut row = Self {
            interior: Interior::Cells {
                first: 0,
                weights: Vec::new(),
            },
            left_const: zero,
            left_exp: zero,
            right_const: zero,
            right_exp: zero,
        };
        if sigma.val() == 0. {
            if m.val() <= x[0] {
                row.left_const = one;
                row.left_exp = m.exp();
            } else if m.val() >= x[n - 1] {
                row.right_const = one;
                row.right_exp = m.exp();
            } else {
                let first = x.partition_point(|&v| v <= m.val()) - 1;
                let t = (m - x[first]) / (x[first + 1] - x[first]);
                row.interior = Interior::Cells {
                    first,
                    weights: vec![one - t, t],
                };
            }
            return row;
        }

        // If a single interior knot covers the Gaussian mass, integrate
        // both linear ramps directly. This also keeps mu/sigma Hessians
        // finite when intermediate derivatives of Phi grow as 1/sigma².
        let reach = 80. * sigma.val();
        let k = x.partition_point(|&v| (v - xi) - mu.val() < -reach);
        if k > 0
            && k + 1 < n
            && (x[k] - xi) - mu.val() <= reach
            && (x[k + 1] - xi) - mu.val() > reach
        {
            let ramp =
                |call| ql_vol::bachelier_price(mu, T::from_f64(x[k] - xi), sigma, one, one, call);
            let left = ramp(false) / (x[k] - x[k - 1]);
            let right = ramp(true) / (x[k + 1] - x[k]);
            row.interior = Interior::Cells {
                first: k - 1,
                weights: vec![left, one - left - right, right],
            };
            return row;
        }

        let z0 = standardized(T::from_f64(x[0] - xi) - mu, sigma);
        let z1 = standardized(T::from_f64(x[n - 1] - xi) - mu, sigma);
        let log_moment = m + sigma * 0.5 * sigma;
        row.left_const = z0.norm_cdf();
        row.right_const = (-z1).norm_cdf();
        row.left_exp = exponential_wing(log_moment, x[0], z0, z0 - sigma);
        row.right_exp = exponential_wing(log_moment, x[n - 1], z1, sigma - z1);
        if let Some((nodes, weights)) = rule {
            row.interior = Interior::mapped(x, m, sigma, z0, z1, nodes, weights);
        } else if z0.val() < 9.5 && z1.val() > -9.5 {
            row.interior = Interior::cells(x, xi, mu, sigma);
        }
        row
    }
}

/// Precomputed adaptive-cell Merton jump operator with analytical wing tails.
#[derive(Clone, Debug)]
pub struct MertonCellOperator<T: Real> {
    rows: Vec<MertonRow<T>>,
}

impl<T: Real> MertonCellOperator<T> {
    pub fn new(x_nodes: &[f64], mu_j: T, sigma_j: T) -> Result<Self, SvjPideError> {
        Self::build(x_nodes, mu_j, sigma_j, None)
    }

    fn build(
        x_nodes: &[f64],
        mu_j: T,
        sigma_j: T,
        order: Option<usize>,
    ) -> Result<Self, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            validate_x_nodes(x_nodes)?;
            SvjJumpLaw::Merton { mu_j, sigma_j }.validate()?;
            if order.is_some_and(|n| !(4..=128).contains(&n)) {
                return Err(SvjPideError::InvalidParameters(
                    "Gauss-Hermite order must be in 4..=128",
                ));
            }
            if sigma_j.val() == 0. && sigma_j.has_nonzero_derivative_lanes() {
                return Err(SvjPideError::InvalidParameters(
                    "active AD lane on sigma_j = 0 is not smooth for Merton jump operator",
                ));
            }
            let rule = order.map(gauss_legendre);
            let quadrature = rule.as_ref().map(|r| (r.nodes(), r.weights()));
            let rows = x_nodes
                .iter()
                .map(|&xi| MertonRow::new(x_nodes, xi, mu_j, sigma_j, quadrature))
                .collect();
            Ok(Self { rows })
        })
    }

    pub fn eval_slice_1d(&self, u_col: &[T], wing: WingAsymptotic<T>, out_col: &mut [T]) {
        debug_assert_eq!(u_col.len(), self.rows.len());
        debug_assert_eq!(out_col.len(), self.rows.len());
        let has_al = wing.a_left.val() != 0. || wing.a_left.has_nonzero_derivative_lanes();
        let has_bl = wing.b_left.val() != 0. || wing.b_left.has_nonzero_derivative_lanes();
        let has_ar = wing.a_right.val() != 0. || wing.a_right.has_nonzero_derivative_lanes();
        let has_br = wing.b_right.val() != 0. || wing.b_right.has_nonzero_derivative_lanes();
        for (out, row) in out_col.iter_mut().zip(&self.rows) {
            let mut value = T::zero();
            if let Interior::Cells { first, weights } = &row.interior {
                for (offset, &w) in weights.iter().enumerate() {
                    value += w * u_col[first + offset];
                }
            }
            if has_al {
                value += wing.a_left * row.left_const;
            }
            if has_bl {
                value += wing.b_left * row.left_exp;
            }
            if has_ar {
                value += wing.a_right * row.right_const;
            }
            if has_br {
                value += wing.b_right * row.right_exp;
            }
            if let Interior::Quadrature { points, multiplier } = &row.interior {
                let mut interior = T::zero();
                for &(k, t, w) in points {
                    interior += (u_col[k] * (T::one() - t) + u_col[k + 1] * t) * w;
                }
                value += interior * *multiplier;
            }
            *out = value;
        }
    }

    pub fn apply_2d<F>(&self, u: &[T], nv: usize, wing_for_v: F, scale: T, out: &mut [T])
    where
        F: FnMut(usize) -> WingAsymptotic<T>,
    {
        apply_2d_with(self.rows.len(), u, nv, wing_for_v, scale, out, |c, w, o| {
            self.eval_slice_1d(c, w, o)
        });
    }
}

/// Gaussian-weighted quadrature on the interior with analytical wing tails.
/// The historical name denotes a mapped Gauss-Legendre rule for this kernel.
#[derive(Clone, Debug)]
pub struct MertonGaussHermiteOperator<T: Real>(MertonCellOperator<T>);

impl<T: Real> MertonGaussHermiteOperator<T> {
    pub fn new(x_nodes: &[f64], mu_j: T, sigma_j: T, order: usize) -> Result<Self, SvjPideError> {
        MertonCellOperator::build(x_nodes, mu_j, sigma_j, Some(order)).map(Self)
    }

    pub fn eval_slice_1d(&self, u_col: &[T], wing: WingAsymptotic<T>, out_col: &mut [T]) {
        self.0.eval_slice_1d(u_col, wing, out_col)
    }

    pub fn apply_2d<F>(&self, u: &[T], nv: usize, wing_for_v: F, scale: T, out: &mut [T])
    where
        F: FnMut(usize) -> WingAsymptotic<T>,
    {
        self.0.apply_2d(u, nv, wing_for_v, scale, out)
    }
}

/// Unified 1D log-spot jump integral operator supporting Kou $O(N_x)$ Toivanen sweep
/// and Merton adaptive-cell / Gauss–Hermite quadrature.
#[derive(Clone, Debug)]
pub enum JumpOperator1D<T: Real> {
    Kou(KouToivanenOperator<T>),
    MertonCell(MertonCellOperator<T>),
    MertonGaussHermite(MertonGaussHermiteOperator<T>),
}

impl<T: Real> JumpOperator1D<T> {
    pub fn build(
        x_nodes: &[f64],
        law: &SvjJumpLaw<T>,
        merton_quad: MertonQuadratureMode,
    ) -> Result<Self, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            validate_x_nodes(x_nodes)?;
            law.validate()?;
            match *law {
                SvjJumpLaw::KouDoubleExp {
                    p_up,
                    eta_up,
                    eta_down,
                } => Ok(Self::Kou(KouToivanenOperator::new(
                    x_nodes, p_up, eta_up, eta_down,
                )?)),
                SvjJumpLaw::Merton { mu_j, sigma_j } => match merton_quad {
                    MertonQuadratureMode::AdaptiveCell => Ok(Self::MertonCell(
                        MertonCellOperator::new(x_nodes, mu_j, sigma_j)?,
                    )),
                    MertonQuadratureMode::GaussHermite(order) => Ok(Self::MertonGaussHermite(
                        MertonGaussHermiteOperator::new(x_nodes, mu_j, sigma_j, order)?,
                    )),
                },
            }
        })
    }

    pub fn eval_slice_1d(&self, u_col: &[T], wing: WingAsymptotic<T>, out_col: &mut [T]) {
        match self {
            Self::Kou(op) => op.eval_slice_1d(u_col, wing, out_col),
            Self::MertonCell(op) => op.eval_slice_1d(u_col, wing, out_col),
            Self::MertonGaussHermite(op) => op.eval_slice_1d(u_col, wing, out_col),
        }
    }

    pub fn apply_2d<F>(&self, u: &[T], nv: usize, wing_for_v: F, scale: T, out: &mut [T])
    where
        F: FnMut(usize) -> WingAsymptotic<T>,
    {
        match self {
            Self::Kou(op) => op.apply_2d(u, nv, wing_for_v, scale, out),
            Self::MertonCell(op) => op.apply_2d(u, nv, wing_for_v, scale, out),
            Self::MertonGaussHermite(op) => op.apply_2d(u, nv, wing_for_v, scale, out),
        }
    }
}
