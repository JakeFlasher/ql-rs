//! Gaussian 1D state-grid rollback integrators: Hyman-monotonic Lagrange cubic spline with
//! exact Gaussian polynomial moments (matching QuantLib `Gaussian1dModel`), Gauss-Hermite
//! quadrature, and piecewise-linear Gaussian expectation (matching `HwSwaptionGrid`).

use ql_ad::Real;
use ql_math::solve_tridiagonal;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GsrGridIntegration {
    /// QuantLib `Gaussian1d` cubic spline with 4-point Lagrange endpoints, Hyman monotonicity
    /// filter, and analytical Gaussian polynomial integration on each sub-interval.
    CubicSpline {
        extrapolate_payoff: bool,
        flat_extrapolation: bool,
    },
    /// Gauss-Hermite quadrature of `order` nodes applied to the monotonic Lagrange cubic spline.
    GaussHermite { order: usize },
    /// Piecewise-linear interpolation with exact Gaussian basis expectations (`HwSwaptionGrid`).
    PiecewiseLinear,
}

impl Default for GsrGridIntegration {
    fn default() -> Self {
        Self::CubicSpline {
            extrapolate_payoff: true,
            flat_extrapolation: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GsrSwaptionGrid {
    /// Half-grid resolution: total state nodes on `[-std_devs, +std_devs]` is `2 * integration_points + 1`,
    /// unless created via [`Self::with_total_points`].
    total_points: usize,
    pub std_devs: f64,
    pub integration: GsrGridIntegration,
}

impl Default for GsrSwaptionGrid {
    fn default() -> Self {
        Self::new(64, 7.0)
    }
}

impl GsrSwaptionGrid {
    /// Construct a grid with `2 * integration_points + 1` state nodes on `[-std_devs, +std_devs]`,
    /// matching QuantLib `Gaussian1d*SwaptionEngine(model, integrationPoints, stddevs)`.
    pub fn new(integration_points: usize, std_devs: f64) -> Self {
        Self {
            total_points: 2 * integration_points + 1,
            std_devs,
            integration: GsrGridIntegration::default(),
        }
    }

    pub fn with_integration(mut self, integration: GsrGridIntegration) -> Self {
        self.integration = integration;
        self
    }

    pub fn with_total_points(
        total_points: usize,
        std_devs: f64,
        integration: GsrGridIntegration,
    ) -> Self {
        Self {
            total_points,
            std_devs,
            integration,
        }
    }

    /// Build a `GsrSwaptionGrid` matching [`crate::HwSwaptionGrid`] node-for-node.
    pub fn from_hw_grid(hw: crate::HwSwaptionGrid) -> Self {
        Self {
            total_points: hw.points,
            std_devs: hw.std_devs,
            integration: GsrGridIntegration::PiecewiseLinear,
        }
    }

    pub fn total_points(&self) -> usize {
        self.total_points
    }

    pub fn valid(&self) -> bool {
        if self.total_points < 3 || !self.std_devs.is_finite() || self.std_devs <= 0.0 {
            return false;
        }
        match self.integration {
            GsrGridIntegration::CubicSpline { .. } => self.total_points >= 5,
            GsrGridIntegration::GaussHermite { order } => {
                self.total_points >= 5 && (2..=256).contains(&order)
            }
            GsrGridIntegration::PiecewiseLinear => true,
        }
    }

    pub fn z_nodes(&self) -> Vec<f64> {
        let n = self.total_points;
        let step = 2.0 * self.std_devs / (n - 1) as f64;
        (0..n)
            .map(|i| step.mul_add(i as f64, -self.std_devs))
            .collect()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct UniformLagrangeSpline<T: Real> {
    x0: f64,
    h: f64,
    n: usize,
    y: Vec<T>,
    a: Vec<T>,
    b: Vec<T>,
    c: Vec<T>,
}

impl<T: Real> UniformLagrangeSpline<T> {
    pub(crate) fn fit(x0: f64, h: f64, y: &[T]) -> Self {
        let n = y.len();
        debug_assert!(n >= 4 && h > 0.0);
        let inv_h = 1.0 / h;
        let mut s = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            s.push((y[i + 1] - y[i]) * inv_h);
        }

        // 4-point Lagrange boundary derivatives on uniform spacing h.
        let d_left = (y[0] * (-11.0) + y[1] * 18.0 - y[2] * 9.0 + y[3] * 2.0) / (6.0 * h);
        let d_right =
            (y[n - 1] * 11.0 - y[n - 2] * 18.0 + y[n - 3] * 9.0 - y[n - 4] * 2.0) / (6.0 * h);

        let mut tmp = vec![T::zero(); n];
        tmp[0] = d_left;
        tmp[n - 1] = d_right;

        let m = n - 2;
        if m == 1 {
            tmp[1] = ((s[0] + s[1]) * 3.0 - d_left - d_right) * 0.25;
        } else if m > 1 {
            let lo = vec![T::one(); m - 1];
            let di = vec![T::from_f64(4.0); m];
            let up = vec![T::one(); m - 1];
            let mut rhs = Vec::with_capacity(m);
            for i in 1..n - 1 {
                let mut r = (s[i - 1] + s[i]) * 3.0;
                if i == 1 {
                    r -= d_left;
                }
                if i == n - 2 {
                    r -= d_right;
                }
                rhs.push(r);
            }
            let mut scratch = vec![T::zero(); m];
            solve_tridiagonal(&lo, &di, &up, &rhs, &mut tmp[1..n - 1], &mut scratch);
        }

        // Hyman monotonicity filter matching QuantLib `CubicInterpolation` (`monotonic_ = true`).
        let clamp_mag = |val: T, bound: T| -> T {
            let sign = if val.val() >= 0.0 { 1.0 } else { -1.0 };
            val.abs().min_val(bound) * sign
        };
        if tmp[0].val() * s[0].val() > 0.0 {
            tmp[0] = clamp_mag(tmp[0], s[0].abs() * 3.0);
        } else {
            tmp[0] = T::zero();
        }
        if tmp[n - 1].val() * s[n - 2].val() > 0.0 {
            tmp[n - 1] = clamp_mag(tmp[n - 1], s[n - 2].abs() * 3.0);
        } else {
            tmp[n - 1] = T::zero();
        }
        for i in 1..n - 1 {
            let pm = (s[i - 1] + s[i]) * 0.5;
            let mut cap = s[i - 1].abs().min_val(s[i].abs()).min_val(pm.abs()) * 3.0;
            if i > 1 && (s[i - 1].val() - s[i - 2].val()) * (s[i].val() - s[i - 1].val()) > 0.0 {
                let pd = (s[i - 1] * 3.0 - s[i - 2]) * 0.5;
                if pm.val() * pd.val() > 0.0 && pm.val() * (s[i - 1].val() - s[i - 2].val()) > 0.0 {
                    cap = cap.max_val(pm.abs().min_val(pd.abs()) * 1.5);
                }
            }
            if i < n - 2 && (s[i].val() - s[i - 1].val()) * (s[i + 1].val() - s[i].val()) > 0.0 {
                let pu = (s[i] * 3.0 - s[i + 1]) * 0.5;
                if pm.val() * pu.val() > 0.0 && -pm.val() * (s[i].val() - s[i - 1].val()) > 0.0 {
                    cap = cap.max_val(pm.abs().min_val(pu.abs()) * 1.5);
                }
            }
            if tmp[i].val() * pm.val() > 0.0 {
                tmp[i] = clamp_mag(tmp[i], cap);
            } else {
                tmp[i] = T::zero();
            }
        }

        let mut a = Vec::with_capacity(n - 1);
        let mut b = Vec::with_capacity(n - 1);
        let mut c = Vec::with_capacity(n - 1);
        let inv_h2 = inv_h * inv_h;
        for i in 0..n - 1 {
            a.push(tmp[i]);
            b.push((s[i] * 3.0 - tmp[i + 1] - tmp[i] * 2.0) * inv_h);
            c.push((tmp[i + 1] + tmp[i] - s[i] * 2.0) * inv_h2);
        }

        Self {
            x0,
            h,
            n,
            y: y.to_vec(),
            a,
            b,
            c,
        }
    }

    #[inline]
    pub(crate) fn eval(&self, x: T) -> T {
        let xv = x.val();
        let idx = if xv <= self.x0 {
            0
        } else {
            let raw = ((xv - self.x0) / self.h).floor();
            if raw >= (self.n - 2) as f64 {
                self.n - 2
            } else {
                raw.max(0.0) as usize
            }
        };
        let dx = x - (self.x0 + idx as f64 * self.h);
        self.y[idx] + dx * (self.a[idx] + dx * (self.b[idx] + dx * self.c[idx]))
    }
}

/// Exact integral $\int_{x_0}^{x_1} \bigl(b(z-h)^3 + c(z-h)^2 + d(z-h) + e\bigr)\,\phi(z)\,dz$
/// matching `Gaussian1dModel::gaussianShiftedPolynomialIntegral(0, b, c, d, e, h, x0, x1)`.
#[inline]
pub(crate) fn gaussian_shifted_cubic_integral<T: Real>(
    b: T,
    c: T,
    d: T,
    e: T,
    h: f64,
    x0: f64,
    x1: f64,
) -> T {
    if x1 <= x0 {
        return T::zero();
    }
    let h2 = h * h;
    let h3 = h2 * h;
    // Expand b*(z - h)^3 + c*(z - h)^2 + d*(z - h) + e = b3*z^3 + c2*z^2 + d1*z + e0:
    let b3 = b;
    let c2 = c - b * (3.0 * h);
    let d1 = b * (3.0 * h2) - c * (2.0 * h) + d;
    let e0 = -b * h3 + c * h2 - d * h + e;

    let prob = if x0 >= 0.0 {
        T::from_f64((-x0).norm_cdf() - (-x1).norm_cdf())
    } else {
        T::from_f64(x1.norm_cdf() - x0.norm_cdf())
    };
    let phi0 = x0.norm_pdf();
    let phi1 = x1.norm_pdf();
    let poly_phi = |z: f64, phi: f64| -> T { (b3 * (z * z + 2.0) + c2 * z + d1) * phi };
    (c2 + e0) * prob - (poly_phi(x1, phi1) - poly_phi(x0, phi0))
}

/// Compute probabilist's/physicist's Gauss-Hermite nodes $\xi_k$ and normalized Gaussian weights
/// $w_k$ such that $\sum_{k=0}^{n-1} w_k f(\xi_k) \approx \int_{-\infty}^\infty f(z)\phi(z)\,dz$.
pub(crate) fn gauss_hermite_standard_normal(n: usize) -> (Vec<f64>, Vec<f64>) {
    // Golub-Welsch symmetric tridiagonal Jacobi matrix for probabilist's Hermite polynomials He_n(z):
    // sub-diagonal beta_k = sqrt(k) for k = 1..n-1, diagonal = 0!
    let mut mat = nalgebra::DMatrix::<f64>::zeros(n, n);
    for k in 1..n {
        let beta = (k as f64).sqrt();
        mat[(k - 1, k)] = beta;
        mat[(k, k - 1)] = beta;
    }
    let eig = mat.symmetric_eigen();
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|j| {
            let node = eig.eigenvalues[j];
            let v0 = eig.eigenvectors[(0, j)];
            (node, v0 * v0)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1).collect();
    (nodes, weights)
}

/// Roll back a state-grid vector `next_values` (evaluated on `z_nodes` at `t_next`) to conditional
/// expectations at `t_curr` given standardized state `z_curr`, transition `(rho, sd)`, and `is_call`
/// (used only for non-flat cubic wing extrapolation in QuantLib compatibility mode).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rollback_expectation_at<T: Real>(
    next_values: &[T],
    next_spline: Option<&UniformLagrangeSpline<T>>,
    gh_rule: Option<(&[f64], &[f64])>,
    grid: GsrSwaptionGrid,
    z_nodes: &[f64],
    rho: T,
    sd: T,
    z_curr: f64,
    is_call: bool,
) -> T {
    let mean = rho * z_curr;
    if sd.val() <= 0.0 {
        return match grid.integration {
            GsrGridIntegration::PiecewiseLinear => {
                let n = z_nodes.len();
                let step = 2.0 * grid.std_devs / (n - 1) as f64;
                if mean.val() <= -grid.std_devs {
                    next_values[0]
                } else if mean.val() >= grid.std_devs {
                    next_values[n - 1]
                } else {
                    let pos = (mean.val() + grid.std_devs) / step;
                    let idx = (pos.floor() as usize).min(n - 2);
                    let frac = (mean - z_nodes[idx]) / step;
                    next_values[idx] + (next_values[idx + 1] - next_values[idx]) * frac
                }
            }
            _ => next_spline
                .expect("spline present for cubic/GH integration")
                .eval(mean),
        };
    }

    match grid.integration {
        GsrGridIntegration::PiecewiseLinear => {
            let hw = crate::HwSwaptionGrid {
                points: grid.total_points(),
                std_devs: grid.std_devs,
            };
            let step = 2.0 * grid.std_devs / (grid.total_points() - 1) as f64;
            crate::dated_hw_swaption::expectation(next_values, hw, step, mean, sd)
        }
        GsrGridIntegration::GaussHermite { .. } => {
            let spline = next_spline.expect("spline present for Gauss-Hermite");
            let (nodes, weights) = gh_rule.expect("GH rule precomputed");
            let mut acc = T::zero();
            for (&xi, &w) in nodes.iter().zip(weights) {
                acc += spline.eval(sd.mul_add(T::from_f64(xi), mean)) * w;
            }
            acc
        }
        GsrGridIntegration::CubicSpline {
            extrapolate_payoff,
            flat_extrapolation,
        } => {
            let spline0 = next_spline.expect("spline present for CubicSpline");
            let n = z_nodes.len();
            let step = 2.0 * grid.std_devs / (n - 1) as f64;
            let mut p = Vec::with_capacity(n);
            for &zj in z_nodes {
                let yg = sd.mul_add(T::from_f64(zj), mean);
                p.push(spline0.eval(yg));
            }
            let spline1 = UniformLagrangeSpline::fit(-grid.std_devs, step, &p);
            let mut price = T::zero();
            for i in 0..n - 1 {
                price += gaussian_shifted_cubic_integral(
                    spline1.c[i],
                    spline1.b[i],
                    spline1.a[i],
                    p[i],
                    z_nodes[i],
                    z_nodes[i],
                    z_nodes[i + 1],
                );
            }
            if extrapolate_payoff {
                if flat_extrapolation {
                    // Matches QuantLib Gaussian1d*SwaptionEngine flat tail convention.
                    price += gaussian_shifted_cubic_integral(
                        T::zero(),
                        T::zero(),
                        T::zero(),
                        p[n - 2],
                        z_nodes[n - 2],
                        z_nodes[n - 1],
                        100.0,
                    );
                    price += gaussian_shifted_cubic_integral(
                        T::zero(),
                        T::zero(),
                        T::zero(),
                        p[0],
                        z_nodes[0],
                        -100.0,
                        z_nodes[0],
                    );
                } else if is_call {
                    price += gaussian_shifted_cubic_integral(
                        spline1.c[n - 2],
                        spline1.b[n - 2],
                        spline1.a[n - 2],
                        p[n - 2],
                        z_nodes[n - 2],
                        z_nodes[n - 1],
                        100.0,
                    );
                } else {
                    price += gaussian_shifted_cubic_integral(
                        spline1.c[0],
                        spline1.b[0],
                        spline1.a[0],
                        p[0],
                        z_nodes[0],
                        -100.0,
                        z_nodes[0],
                    );
                }
            }
            price
        }
    }
}
