//! Non-local jump integral operators on non-uniform log-spot grids (`SinhGrid1D`),
//! generic over `<T: Real>`:
//!
//! - **Kou double-exponential jumps**: exact Toivanen (2008) $O(N_x)$ recursive
//!   piecewise-exponential sweep across non-uniform cells ($O(N_x N_v)$ per step,
//!   zero $O(N_x^2)$ dense jump matrix) with exact analytical wing tails.
//! - **Merton Gaussian jumps**: exact analytical wing tails paired with either
//!   adaptive cell Gaussian quadrature (exact piecewise-linear cell moments with
//!   cancellation-free Gauss–Legendre on narrow cells) or probabilists'
//!   Gauss–Hermite quadrature mapped onto `SinhGrid1D`.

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
/// Uses cancellation-free Horner Taylor expansions for $a \le 10^{-2}$ so all
/// forward/reverse AD derivatives remain smooth and accurate.
#[inline]
pub(crate) fn toivanen_exp_weights<T: Real>(a: T) -> (T, T, T) {
    let exp_neg_a = (-a).exp();
    if a.val().abs() <= 1e-2 {
        // w1(a) = sum_{k=1..8} (-1)^(k-1) a^k / (k+1)!
        // w0(a) = sum_{k=1..8} (-1)^(k-1) k a^k / (k+1)!
        const W1_C: [f64; 8] = [
            1.0 / 2.0,
            -1.0 / 6.0,
            1.0 / 24.0,
            -1.0 / 120.0,
            1.0 / 720.0,
            -1.0 / 5_040.0,
            1.0 / 40_320.0,
            -1.0 / 362_880.0,
        ];
        const W0_C: [f64; 8] = [
            1.0 / 2.0,
            -2.0 / 6.0,
            3.0 / 24.0,
            -4.0 / 120.0,
            5.0 / 720.0,
            -6.0 / 5_040.0,
            7.0 / 40_320.0,
            -8.0 / 362_880.0,
        ];
        let mut p1 = T::from_f64(W1_C[7]);
        let mut p0 = T::from_f64(W0_C[7]);
        for k in (0..7).rev() {
            p1 = p1 * a + W1_C[k];
            p0 = p0 * a + W0_C[k];
        }
        (exp_neg_a, a * p0, a * p1)
    } else {
        let one_minus_exp = -(-a).exp_m1();
        let phi1 = one_minus_exp / a;
        let w1 = T::one() - phi1;
        let w0 = phi1 - exp_neg_a;
        (exp_neg_a, w0, w1)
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
    pub fn apply_2d<F>(&self, u: &[T], nv: usize, mut wing_for_v: F, scale: T, out: &mut [T])
    where
        F: FnMut(usize) -> WingAsymptotic<T>,
    {
        let nx = self.nx;
        debug_assert_eq!(u.len(), nx * nv);
        debug_assert_eq!(out.len(), nx * nv);
        let mut col_u = vec![T::zero(); nx];
        let mut col_out = vec![T::zero(); nx];
        for j in 0..nv {
            for i in 0..nx {
                col_u[i] = u[i * nv + j];
            }
            let wing = wing_for_v(j);
            self.eval_slice_1d(&col_u, wing, &mut col_out);
            for i in 0..nx {
                out[i * nv + j] = scale * col_out[i];
            }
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

/// Exact Gaussian cell weights $(c^L, c^R)$ for piecewise-linear $u$ on $[x_k, x_{k+1}]$
/// integrated against $\mathcal{N}(m, \sigma^2)$, where $z_0 = (x_k - m)/\sigma$,
/// $z_1 = (x_{k+1} - m)/\sigma$, $\Delta z = z_1 - z_0 > 0$.
#[inline]
fn merton_cell_weights<T: Real>(z0: T, z1: T) -> (T, T) {
    let dz = z1 - z0;
    if dz.val() < 0.25 {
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
        let prob = if z0.val() > 0.0 {
            (-z0).norm_cdf() - (-z1).norm_cdf()
        } else {
            z1.norm_cdf() - z0.norm_cdf()
        };
        let m1 = z0.norm_pdf() - z1.norm_pdf();
        let inv_dz = T::one() / dz;
        let c_left = (z1 * prob - m1) * inv_dz;
        let c_right = (m1 - z0 * prob) * inv_dz;
        (c_left, c_right)
    }
}

/// Sparse banded Merton row weights + analytical wing coefficients for one node $x_i$.
#[derive(Clone, Debug)]
struct MertonRow<T: Real> {
    col_start: usize,
    weights: Vec<T>,
    left_const: T,
    left_exp: T,
    right_const: T,
    right_exp: T,
}

/// Precomputed adaptive-cell Merton Gaussian jump operator on non-uniform `SinhGrid1D`
/// with exact analytical wing tails.
#[derive(Clone, Debug)]
pub struct MertonCellOperator<T: Real> {
    nx: usize,
    rows: Vec<MertonRow<T>>,
}

impl<T: Real> MertonCellOperator<T> {
    pub fn new(x_nodes: &[f64], mu_j: T, sigma_j: T) -> Result<Self, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            validate_x_nodes(x_nodes)?;
            SvjJumpLaw::Merton { mu_j, sigma_j }.validate()?;
            let nx = x_nodes.len();
            let x0 = x_nodes[0];
            let x_last = x_nodes[nx - 1];
            let mut rows = Vec::with_capacity(nx);

            let is_det = sigma_j.val() == 0.0 && !sigma_j.has_nonzero_derivative_lanes();
            let half_s2 = T::from_f64(0.5) * sigma_j * sigma_j;

            for &xi in x_nodes {
                let m = T::from_f64(xi) + mu_j;
                if is_det {
                    let mv = m.val();
                    if mv <= x0 {
                        rows.push(MertonRow {
                            col_start: 0,
                            weights: Vec::new(),
                            left_const: T::one(),
                            left_exp: m.exp(),
                            right_const: T::zero(),
                            right_exp: T::zero(),
                        });
                    } else if mv >= x_last {
                        rows.push(MertonRow {
                            col_start: 0,
                            weights: Vec::new(),
                            left_const: T::zero(),
                            left_exp: T::zero(),
                            right_const: T::one(),
                            right_exp: m.exp(),
                        });
                    } else {
                        let k = x_nodes.partition_point(|&nd| nd <= mv).clamp(1, nx - 1) - 1;
                        let h = x_nodes[k + 1] - x_nodes[k];
                        let w_r = (m - x_nodes[k]) / h;
                        let w_l = T::one() - w_r;
                        rows.push(MertonRow {
                            col_start: k,
                            weights: vec![w_l, w_r],
                            left_const: T::zero(),
                            left_exp: T::zero(),
                            right_const: T::zero(),
                            right_exp: T::zero(),
                        });
                    }
                    continue;
                }

                // Guard against sigma_j == 0 with active derivative lane: treat tiny floor cleanly.
                let sig = if sigma_j.val() == 0.0 {
                    return Err(SvjPideError::InvalidParameters(
                        "AD differentiation wrt sigma_j at sigma_j = 0 requires positive sigma_j",
                    ));
                } else {
                    sigma_j
                };
                let inv_sig = T::one() / sig;
                let d_left = (T::from_f64(x0) - m) * inv_sig;
                let d_right = (m - T::from_f64(x_last)) * inv_sig;
                let exp_m_half = (m + half_s2).exp();

                let left_const = d_left.norm_cdf();
                let left_exp = if (d_left - sig).val() < -38.0 {
                    T::zero()
                } else {
                    exp_m_half * (d_left - sig).norm_cdf()
                };
                let right_const = d_right.norm_cdf();
                let right_exp = if (d_right + sig).val() < -38.0 {
                    T::zero()
                } else {
                    exp_m_half * (d_right + sig).norm_cdf()
                };

                // Determine active cell band within +/- 9.5 sigma around m.
                let cutoff = 9.5 * sig.val();
                let lo_val = m.val() - cutoff;
                let hi_val = m.val() + cutoff;
                if hi_val <= x0 || lo_val >= x_last {
                    rows.push(MertonRow {
                        col_start: 0,
                        weights: Vec::new(),
                        left_const,
                        left_exp,
                        right_const,
                        right_exp,
                    });
                    continue;
                }
                let k_start = x_nodes
                    .partition_point(|&nd| nd < lo_val)
                    .saturating_sub(1)
                    .min(nx - 2);
                let k_end = x_nodes
                    .partition_point(|&nd| nd <= hi_val)
                    .clamp(k_start + 1, nx - 1);
                let width = k_end - k_start + 1;
                let mut weights = vec![T::zero(); width];
                for k in k_start..k_end {
                    let z0 = (T::from_f64(x_nodes[k]) - m) * inv_sig;
                    let z1 = (T::from_f64(x_nodes[k + 1]) - m) * inv_sig;
                    let (cl, cr) = merton_cell_weights(z0, z1);
                    weights[k - k_start] += cl;
                    weights[k - k_start + 1] += cr;
                }
                rows.push(MertonRow {
                    col_start: k_start,
                    weights,
                    left_const,
                    left_exp,
                    right_const,
                    right_exp,
                });
            }

            Ok(Self { nx, rows })
        })
    }

    pub fn eval_slice_1d(&self, u_col: &[T], wing: WingAsymptotic<T>, out_col: &mut [T]) {
        let nx = self.nx;
        debug_assert_eq!(u_col.len(), nx);
        debug_assert_eq!(out_col.len(), nx);
        let has_bl = wing.b_left.val() != 0.0 || wing.b_left.has_nonzero_derivative_lanes();
        let has_br = wing.b_right.val() != 0.0 || wing.b_right.has_nonzero_derivative_lanes();
        let has_al = wing.a_left.val() != 0.0 || wing.a_left.has_nonzero_derivative_lanes();
        let has_ar = wing.a_right.val() != 0.0 || wing.a_right.has_nonzero_derivative_lanes();

        for (i, row) in self.rows.iter().enumerate() {
            let mut acc = T::zero();
            for (offset, &w) in row.weights.iter().enumerate() {
                acc += w * u_col[row.col_start + offset];
            }
            if has_al {
                acc += wing.a_left * row.left_const;
            }
            if has_bl {
                acc += wing.b_left * row.left_exp;
            }
            if has_ar {
                acc += wing.a_right * row.right_const;
            }
            if has_br {
                acc += wing.b_right * row.right_exp;
            }
            out_col[i] = acc;
        }
    }

    pub fn apply_2d<F>(&self, u: &[T], nv: usize, mut wing_for_v: F, scale: T, out: &mut [T])
    where
        F: FnMut(usize) -> WingAsymptotic<T>,
    {
        let nx = self.nx;
        let mut col_u = vec![T::zero(); nx];
        let mut col_out = vec![T::zero(); nx];
        for j in 0..nv {
            for i in 0..nx {
                col_u[i] = u[i * nv + j];
            }
            let wing = wing_for_v(j);
            self.eval_slice_1d(&col_u, wing, &mut col_out);
            for i in 0..nx {
                out[i * nv + j] = scale * col_out[i];
            }
        }
    }
}

/// Smooth Gaussian-density Merton jump operator on `SinhGrid1D` combining exact
/// analytical Gaussian wing tails on $(-\infty, x_0] \cup [x_{N_x - 1}, \infty)$ with
/// smooth mapped interior quadrature strictly over $(x_0, x_{N_x - 1})$, preserving
/// exact `<T: Real>` `mu_j` / `sigma_j` derivatives across barrier overshoot rebates.
#[derive(Clone, Debug)]
pub struct MertonGaussHermiteOperator<T: Real> {
    nx: usize,
    x_nodes: Vec<f64>,
    mu_j: T,
    sigma_j: T,
    gl_nodes: Vec<f64>,
    gl_weights: Vec<f64>,
}

impl<T: Real> MertonGaussHermiteOperator<T> {
    pub fn new(x_nodes: &[f64], mu_j: T, sigma_j: T, order: usize) -> Result<Self, SvjPideError> {
        TapeScope::rollback_on_err(|| {
            validate_x_nodes(x_nodes)?;
            SvjJumpLaw::Merton { mu_j, sigma_j }.validate()?;
            if !(4..=128).contains(&order) {
                return Err(SvjPideError::InvalidParameters(
                    "Gauss-Hermite order must be in 4..=128",
                ));
            }
            if sigma_j.val() == 0.0 && sigma_j.has_nonzero_derivative_lanes() {
                return Err(SvjPideError::InvalidParameters(
                    "active AD lane on sigma_j = 0 is not smooth for Merton jump operator",
                ));
            }
            let rule = gauss_legendre(order);
            Ok(Self {
                nx: x_nodes.len(),
                x_nodes: x_nodes.to_vec(),
                mu_j,
                sigma_j,
                gl_nodes: rule.nodes().to_vec(),
                gl_weights: rule.weights().to_vec(),
            })
        })
    }

    pub fn eval_slice_1d(&self, u_col: &[T], wing: WingAsymptotic<T>, out_col: &mut [T]) {
        const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
        let nx = self.nx;
        let x0 = self.x_nodes[0];
        let x_last = self.x_nodes[nx - 1];
        let is_det = self.sigma_j.val() == 0.0 && !self.sigma_j.has_nonzero_derivative_lanes();
        let half_s2 = T::from_f64(0.5) * self.sigma_j * self.sigma_j;
        let has_al = wing.a_left.val() != 0.0 || wing.a_left.has_nonzero_derivative_lanes();
        let has_bl = wing.b_left.val() != 0.0 || wing.b_left.has_nonzero_derivative_lanes();
        let has_ar = wing.a_right.val() != 0.0 || wing.a_right.has_nonzero_derivative_lanes();
        let has_br = wing.b_right.val() != 0.0 || wing.b_right.has_nonzero_derivative_lanes();

        for (i, &xi) in self.x_nodes.iter().enumerate() {
            let m = T::from_f64(xi) + self.mu_j;
            if is_det {
                let mv = m.val();
                out_col[i] = if mv <= x0 {
                    wing.eval_left(m)
                } else if mv >= x_last {
                    wing.eval_right(m)
                } else {
                    let k = self
                        .x_nodes
                        .partition_point(|&nd| nd <= mv)
                        .clamp(1, nx - 1)
                        - 1;
                    let h = self.x_nodes[k + 1] - self.x_nodes[k];
                    let t = (m - self.x_nodes[k]) / h;
                    u_col[k] * (T::one() - t) + u_col[k + 1] * t
                };
                continue;
            }

            let z_lo = (T::from_f64(x0) - m) / self.sigma_j;
            let z_hi = (T::from_f64(x_last) - m) / self.sigma_j;
            let exp_ms = (m + half_s2).exp();

            // Exact analytical Gaussian wing tails on (-inf, x0] and [x_last, +inf).
            let left_mass = z_lo.norm_cdf();
            let right_mass = (-z_hi).norm_cdf();
            let exact_interior_mass = (T::one() - left_mass - right_mass).max_val(T::zero());
            let mut acc = T::zero();
            if has_al {
                acc += wing.a_left * left_mass;
            }
            if has_bl {
                acc += wing.b_left * exp_ms * (z_lo - self.sigma_j).norm_cdf();
            }
            if has_ar {
                acc += wing.a_right * right_mass;
            }
            if has_br {
                acc += wing.b_right * exp_ms * (self.sigma_j - z_hi).norm_cdf();
            }

            // Smooth mapped interior integral on [a, b] = [z_lo, z_hi] \cap [-12, 12],
            // normalized to `exact_interior_mass` so constant preservation I[1] == 1 holds
            // to machine precision while retaining live <T: Real> Leibniz endpoint AD.
            let a = if z_lo.val() > -12.0 {
                z_lo
            } else {
                T::from_f64(-12.0)
            };
            let b = if z_hi.val() < 12.0 {
                z_hi
            } else {
                T::from_f64(12.0)
            };
            if b.val() > a.val() && exact_interior_mass.val() > 0.0 {
                let mid = (a + b) * 0.5;
                let half = (b - a) * 0.5;
                let mut int_u = T::zero();
                let mut int_1 = T::zero();
                for (&gl_t, &gl_w) in self.gl_nodes.iter().zip(self.gl_weights.iter()) {
                    let z_std = mid + half * gl_t;
                    let z = m + self.sigma_j * z_std;
                    let zv = z.val();
                    let k = self
                        .x_nodes
                        .partition_point(|&nd| nd <= zv)
                        .clamp(1, nx - 1)
                        - 1;
                    let h = self.x_nodes[k + 1] - self.x_nodes[k];
                    let frac = (z - self.x_nodes[k]) / h;
                    let u_val = u_col[k] * (T::one() - frac) + u_col[k + 1] * frac;
                    let w = (z_std * z_std * -0.5).exp() * INV_SQRT_2PI * half * gl_w;
                    int_u += u_val * w;
                    int_1 += w;
                }
                if int_1.val() > 1e-30 {
                    acc += int_u * (exact_interior_mass / int_1);
                }
            }
            out_col[i] = acc;
        }
    }

    pub fn apply_2d<F>(&self, u: &[T], nv: usize, mut wing_for_v: F, scale: T, out: &mut [T])
    where
        F: FnMut(usize) -> WingAsymptotic<T>,
    {
        let nx = self.nx;
        let mut col_u = vec![T::zero(); nx];
        let mut col_out = vec![T::zero(); nx];
        for j in 0..nv {
            for i in 0..nx {
                col_u[i] = u[i * nv + j];
            }
            let wing = wing_for_v(j);
            self.eval_slice_1d(&col_u, wing, &mut col_out);
            for i in 0..nx {
                out[i * nv + j] = scale * col_out[i];
            }
        }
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
