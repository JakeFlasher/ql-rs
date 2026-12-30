use nalgebra::{DMatrix, DVector};
use ql_ad::{KktQpIftError, Real};

#[derive(Clone, Debug, PartialEq)]
pub struct AgrawalBoydDifferentiableQpSpec<T: Real = f64> {
    pub q_matrix: Vec<Vec<T>>,
    pub q_linear: Vec<T>,
    pub a_eq: Vec<Vec<T>>,
    pub b_eq: Vec<T>,
    pub g_ineq: Vec<Vec<T>>,
    pub h_ineq: Vec<T>,
    pub barrier_tau: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AgrawalBoydDifferentiableQpReport<T: Real = f64> {
    pub optimal_primal_z: Vec<T>,
    pub optimal_ineq_dual_lambda: Vec<T>,
    pub optimal_eq_dual_nu: Vec<T>,
    pub optimal_objective_value: T,
    pub kkt_stationarity_max_error: T,
    pub primal_eq_feasibility_error: T,
    pub reverse_kkt_grad_q_linear: Vec<T>,
    pub reverse_kkt_grad_b_eq: Vec<T>,
    pub reverse_kkt_grad_h_ineq: Vec<T>,
}
fn dot<T: Real>(row: &[T], x: &[T]) -> T {
    row.iter().zip(x).fold(T::zero(), |a, (&v, &u)| a + v * u)
}

// At a root, a correction with the frozen inverse Jacobian recovers one
// more derivative order per pass. Keep the primal and all trial steps off tape.
fn lift_kkt<T: Real>(
    x: &DVector<f64>,
    inverse: &DMatrix<f64>,
    residual: impl Fn(&[T]) -> Vec<T>,
) -> Vec<T> {
    let mut lifted: Vec<T> = x.iter().map(|&v| T::from_f64(v)).collect();
    for _ in 0..T::derivative_order() {
        let r = residual(&lifted);
        for (i, v) in lifted.iter_mut().enumerate() {
            for (j, &e) in r.iter().enumerate() {
                *v += (e - e.val()) * inverse[(i, j)];
            }
        }
    }
    lifted
}

// Solve Gz + s = h, lambda * s = tau with independent positive slacks.
// The initial z need not satisfy any of the constraints.
fn barrier_kkt<T: Real>(
    matrix: &mut [Vec<T>],
    rhs: &[T],
    n: usize,
    m: usize,
) -> Result<(Vec<T>, Vec<T>), KktQpIftError> {
    let dim = rhs.len();
    let l = dim - 2 * m;
    let s = l + m;
    // State order is (z, equality multipliers, inequality multipliers, slacks).
    let mut jac = DMatrix::from_fn(dim, dim, |i, j| matrix[i][j].val());
    let b = DVector::from_fn(dim, |i, _| rhs[i].val());
    let mut x = DVector::zeros(dim);
    let initial = b[s].sqrt();
    if initial == 0. {
        return Err(KktQpIftError::ConvergenceFailed);
    }
    for i in 0..m {
        x[s + i] = b[l + i].max(initial);
        x[l + i] = b[s + i] / x[s + i];
    }
    for _ in 0..120 {
        let mut r = &b - &jac * &x;
        let mut converged = (0..s).all(|i| {
            let scale = jac
                .row(i)
                .iter()
                .zip(&x)
                .fold(b[i].abs(), |a, (v, x)| a.max((v * x).abs()));
            r[i].is_finite() && r[i].abs() <= 2e-13 * scale.max(f64::MIN_POSITIVE)
        });
        for i in 0..m {
            jac[(s + i, l + i)] = x[s + i];
            jac[(s + i, s + i)] = x[l + i];
            r[s + i] = b[s + i] - x[l + i] * x[s + i];
            converged &= r[s + i].abs() <= 2e-13 * b[s + i];
        }
        if converged {
            let system = ql_ad::IftSystemSensitivity::new(jac, -DMatrix::identity(dim, dim));
            if !system.lu.is_invertible() {
                return Err(KktQpIftError::SingularReducedKkt);
            }
            let inv = system.jacobian_dtheta_dq();
            let state = lift_kkt(&x, &inv, |y| {
                let mut r: Vec<_> = (0..s).map(|i| rhs[i] - dot(&matrix[i], y)).collect();
                r.extend((0..m).map(|i| rhs[s + i] - y[l + i] * y[s + i]));
                r
            });
            for i in 0..m {
                matrix[s + i][l + i] = state[s + i];
                matrix[s + i][s + i] = state[l + i];
            }
            // The loss is the quadratic alone. Its dependence on the
            // barrier solution contributes J^{-T} [Qz + q, 0, 0, 0].
            let mut seed = vec![T::zero(); dim];
            for i in 0..n {
                seed[i] = dot(&matrix[i][..n], &state) - rhs[i];
            }
            let inv_t = inv.transpose();
            let adj = &inv_t * DVector::from_fn(dim, |i, _| seed[i].val());
            let mut gradient = lift_kkt(&adj, &inv_t, |v| {
                let mut r = seed.clone();
                for (row, &vi) in matrix.iter().zip(v) {
                    for (e, &c) in r.iter_mut().zip(row) {
                        *e -= c * vi;
                    }
                }
                r
            });
            for i in 0..n {
                gradient[i] = state[i] - gradient[i];
            }
            return Ok((state, gradient));
        }
        let step = jac
            .clone()
            .lu()
            .solve(&r)
            .ok_or(KktQpIftError::SingularReducedKkt)?;
        let mut alpha = 1_f64;
        for i in l..dim {
            if step[i] < 0. {
                alpha = alpha.min(-0.99 * x[i] / step[i]);
            }
        }
        x += step * alpha;
        if !x.iter().all(|v| v.is_finite()) || x.rows(l, 2 * m).min() <= 0. {
            break;
        }
    }
    Err(KktQpIftError::ConvergenceFailed)
}

/// Convenience wrapper for [`try_solve_agrawal_boyd_differentiable_qp_layer`].
///
/// Panics on invalid data, a singular KKT system or failure to converge.
pub fn solve_agrawal_boyd_differentiable_qp_layer<T: Real>(
    s: &AgrawalBoydDifferentiableQpSpec<T>,
) -> AgrawalBoydDifferentiableQpReport<T> {
    try_solve_agrawal_boyd_differentiable_qp_layer(s).expect("differentiable QP failed")
}

/// Minimize 1/2 z' Q z + q' z subject to Az = b and Gz ≤ h.
/// A positive barrier follows the central path λᵢ (h − Gz)ᵢ = τ.
/// At zero barrier, sensitivities hold the active set and τ fixed.
/// The reported value and its gradients exclude the logarithmic penalty.
/// Failure restores the caller's tape.
pub fn try_solve_agrawal_boyd_differentiable_qp_layer<T: Real>(
    s: &AgrawalBoydDifferentiableQpSpec<T>,
) -> Result<AgrawalBoydDifferentiableQpReport<T>, KktQpIftError> {
    ql_ad::TapeScope::rollback_on_err(|| solve_qp(s))
}

fn solve_qp<T: Real>(
    s: &AgrawalBoydDifferentiableQpSpec<T>,
) -> Result<AgrawalBoydDifferentiableQpReport<T>, KktQpIftError> {
    let n = s.q_linear.len();
    let m = s.g_ineq.len();
    let p = s.a_eq.len();
    let rows = s.q_matrix.iter().chain(&s.a_eq).chain(&s.g_ineq);
    if n == 0
        || p > n
        || s.q_matrix.len() != n
        || s.b_eq.len() != p
        || s.h_ineq.len() != m
        || rows.clone().any(|r| r.len() != n)
    {
        return Err(KktQpIftError::InvalidDimension);
    }
    if rows
        .flatten()
        .chain(&s.q_linear)
        .chain(&s.b_eq)
        .chain(&s.h_ineq)
        .chain([&s.barrier_tau])
        .any(|x| !x.all_lanes_finite())
    {
        return Err(KktQpIftError::NonFiniteInput);
    }
    if s.barrier_tau.val() < 0. {
        return Err(KktQpIftError::InfeasibleBounds);
    }

    let l = n + p;
    let dim = l + 2 * m;
    let mut mat = vec![vec![T::zero(); dim]; dim];
    let mut rhs = vec![T::zero(); dim];
    let mut unit = vec![1.; dim];
    let hess_unit = s
        .q_matrix
        .iter()
        .flatten()
        .map(|x| x.val().abs())
        .fold(0., f64::max);
    let obj_unit = s
        .q_linear
        .iter()
        .map(|v| v.val().abs())
        .fold(if m > 0 { s.barrier_tau.val() } else { 0. }, f64::max)
        .max(hess_unit);
    let obj_unit = if obj_unit == 0. { 1. } else { obj_unit };
    for i in 0..n {
        rhs[i] = -s.q_linear[i] / obj_unit;
        for j in 0..n {
            let (a, b) = (s.q_matrix[i][j], s.q_matrix[j][i]);
            if (a.val() - b.val()).abs() > 1e-11 * hess_unit {
                return Err(KktQpIftError::AsymmetricHessian);
            }
            mat[i][j] = (a / obj_unit + b / obj_unit) * 0.5;
        }
    }
    // Normalize each constraint separately and restore the caller's units
    // for the multipliers and the adjoints of the right-hand sides.
    for (k, (row, &b)) in s
        .a_eq
        .iter()
        .chain(&s.g_ineq)
        .zip(s.b_eq.iter().chain(&s.h_ineq))
        .enumerate()
    {
        let i = n + k;
        unit[i] = row.iter().map(|x| x.val().abs()).fold(0., f64::max);
        if unit[i] == 0. {
            unit[i] = 1.;
        }
        rhs[i] = b / unit[i];
        for (j, &a) in row.iter().enumerate() {
            mat[i][j] = a / unit[i];
            mat[j][i] = mat[i][j];
        }
    }
    for i in l..l + m {
        mat[i][i + m] = T::one();
        rhs[i + m] = s.barrier_tau / obj_unit;
    }
    let (state, grad) = if m == 0 || s.barrier_tau.val() == 0. {
        // At tau = 0 represent each inequality by a nonnegative slack.
        let mut hessian = vec![vec![T::zero(); n + m]; n + m];
        let mut linear = vec![T::zero(); n + m];
        for i in 0..n {
            hessian[i][..n].copy_from_slice(&mat[i][..n]);
            linear[i] = -rhs[i];
        }
        let mut lower = vec![None; n + m];
        lower[n..].fill(Some(T::zero()));
        let r = ql_ad::try_solve_box_equality_qp_ift(&ql_ad::BoxEqualityQpSpec {
            hessian,
            linear,
            lower,
            upper: vec![None; n + m],
            eq_mat: mat[n..l + m]
                .iter()
                .map(|row| row[..n].iter().chain(&row[l + m..]).copied().collect())
                .collect(),
            eq_rhs: rhs[n..l + m].to_vec(),
        })?;
        let mut state = r.solution;
        state.truncate(n);
        state.extend(r.eq_multipliers);
        let mut grad = state.clone();
        for v in &mut grad[n..] {
            *v = -*v;
        }
        (state, grad)
    } else {
        // Screen curvature without perturbing the system used for pricing.
        if hess_unit > 0. {
            let h = DMatrix::from_fn(n, n, |i, j| mat[i][j].val());
            let tol = h.amax() * (n as f64 * 8. * f64::EPSILON);
            if h.symmetric_eigenvalues().min() < -tol {
                return Err(KktQpIftError::SingularReducedKkt);
            }
        }
        barrier_kkt(&mut mat, &rhs, n, m)?
    };
    let z = &state[..n];
    let unscale = |x: &[T], range: std::ops::Range<usize>| -> Vec<T> {
        let scale = ql_ad::ScaledJetCoeff::from_f64(obj_unit);
        range
            .map(|i| ql_ad::sum_products(&[(scale / unit[i], [x[i]])]))
            .collect()
    };
    let mut objective = T::zero();
    let mut stationarity = T::zero();
    let mut feas = T::zero();
    for i in 0..n {
        objective += z[i] * (dot(&mat[i][..n], z) * 0.5 - rhs[i]);
        stationarity = stationarity.max_val((dot(&mat[i], &state) - rhs[i]).abs());
    }
    for i in n..l {
        feas = feas.max_val((dot(&mat[i], z) - rhs[i]).abs() * unit[i]);
    }
    let report = AgrawalBoydDifferentiableQpReport {
        optimal_primal_z: z.to_vec(),
        optimal_ineq_dual_lambda: unscale(&state, l..l + m),
        optimal_eq_dual_nu: unscale(&state, n..l),
        optimal_objective_value: objective * obj_unit,
        kkt_stationarity_max_error: stationarity * obj_unit,
        primal_eq_feasibility_error: feas,
        reverse_kkt_grad_q_linear: grad[..n].to_vec(),
        reverse_kkt_grad_b_eq: unscale(&grad, n..l),
        reverse_kkt_grad_h_ineq: unscale(&grad, l..l + m),
    };
    if state
        .iter()
        .chain(&grad)
        .chain(&report.optimal_ineq_dual_lambda)
        .chain(&report.optimal_eq_dual_nu)
        .chain(&report.reverse_kkt_grad_b_eq)
        .chain(&report.reverse_kkt_grad_h_ineq)
        .chain([
            &report.optimal_objective_value,
            &report.kkt_stationarity_max_error,
            &report.primal_eq_feasibility_error,
        ])
        .any(|v| !v.all_lanes_finite())
    {
        return Err(KktQpIftError::NonFiniteInput);
    }
    Ok(report)
}

#[derive(Clone, Debug, PartialEq)]
pub struct DiffPolynomialRegressor {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub exponents: Vec<Vec<usize>>,
    pub coefficients: Vec<f64>,
}

// Work in local units before computing moments. Neither a large offset nor
// a change of state units should turn a varying column into a constant.
pub(crate) struct ColumnScale {
    origin: f64,
    unit: f64,
    mean: f64,
    std: f64,
}

fn column_frame(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
        (lo.min(x), hi.max(x))
    });
    if lo >= hi || !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let origin = 0_f64.clamp(lo, hi);
    Some((origin, (hi - origin).max(origin - lo)))
}

// The scaling constants cancel in the slope estimates. Differentiate the
// sample mean in local units, including for a constant column.
pub(crate) fn centered_column<T: Real>(data: &[T]) -> (Vec<T>, T, f64) {
    let (origin, unit) = column_frame(data.iter().map(|x| x.val()))
        .unwrap_or_else(|| (data.first().map_or(0., |x| x.val()), 1.));
    let mut centered: Vec<_> = data.iter().map(|&x| (x - origin) / unit).collect();
    let mean = centered.iter().copied().fold(T::zero(), |a, b| a + b) / data.len().max(1) as f64;
    for x in &mut centered {
        *x -= mean;
    }
    (centered, mean * unit + origin, unit)
}

impl ColumnScale {
    pub(crate) fn fit(values: impl ExactSizeIterator<Item = f64> + Clone) -> Option<Self> {
        let n = values.len() as f64;
        let (origin, unit) = column_frame(values.clone())?;
        let values = values.map(|x| (x - origin) / unit);
        let mean = values.clone().sum::<f64>() / n;
        let std = (values.map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
        Some(Self {
            origin,
            unit,
            mean,
            std,
        })
    }

    pub(crate) fn normalize(&self, x: f64) -> f64 {
        ((x - self.origin) / self.unit - self.mean) / self.std
    }

    pub(crate) fn moments(&self) -> (f64, f64) {
        let std = self.std * self.unit;
        (
            self.origin + self.mean * self.unit,
            if std == 0. { self.unit } else { std },
        )
    }
}

pub(crate) fn standardized_value<T: Real>(x: T, mean: f64, scale: f64) -> T {
    if (x.val() - mean).is_finite() {
        (x - mean) / scale
    } else {
        x / scale - mean / scale
    }
}

/// Clip finite Adam gradients while retaining their direction on norm overflow.
pub(crate) fn clip_gradient(grad: &mut [f64], limit: f64) {
    let norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
    if norm > limit {
        if norm.is_infinite() {
            let peak = grad.iter().map(|g| g.abs()).fold(0., f64::max);
            let scaled_norm = grad.iter().map(|g| (g / peak).powi(2)).sum::<f64>().sqrt();
            let cap = limit / scaled_norm;
            if peak > cap {
                for g in grad {
                    *g = (*g / peak) * cap;
                }
            }
        } else {
            let scale = limit / norm;
            for g in grad {
                *g *= scale;
            }
        }
    }
}

pub(crate) fn dense_polynomial_size(d: usize, degree: usize) -> Option<usize> {
    let count = ql_math::total_degree_basis_size(d, degree)?;
    std::alloc::Layout::array::<f64>(count.checked_mul(count)?).ok()?;
    Some(count)
}

pub(crate) fn enumerate_total_degree(d: usize, degree: usize) -> Option<Vec<Vec<usize>>> {
    let mut active = Vec::new();
    active.try_reserve_exact(d).ok()?;
    active.resize(d, true);
    ql_math::total_degree_multi_indices(&active, degree)
}
impl DiffPolynomialRegressor {
    fn basis_into(&self, x: &[f64], z: &mut [f64], p: &mut [f64], der: &mut [f64]) {
        let d = self.mean.len();
        assert_eq!(x.len(), d, "regressor state dimension mismatch");
        assert_eq!(z.len(), d);
        assert_eq!(p.len(), self.exponents.len());
        assert_eq!(der.len(), d * self.exponents.len());
        for (i, (&v, zi)) in x.iter().zip(z.iter_mut()).enumerate() {
            *zi = standardized_value(v, self.mean[i], self.std[i]);
        }
        der.fill(0.0);
        for (idx, e) in self.exponents.iter().enumerate() {
            let mut v = 1.;
            for i in 0..d {
                v *= z[i].powi(e[i] as i32);
            }
            p[idx] = v;
            for i in 0..d {
                if e[i] > 0 {
                    let mut q = 1.;
                    for j in 0..d {
                        if j != i {
                            q *= z[j].powi(e[j] as i32);
                        }
                    }
                    der[i * self.exponents.len() + idx] =
                        e[i] as f64 * z[i].powi((e[i] - 1) as i32) * q;
                }
            }
        }
    }
    fn basis(&self, x: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let d = self.mean.len();
        let k = self.exponents.len();
        let mut z = vec![0.; d];
        let mut p = vec![0.; k];
        let mut der_flat = vec![0.; d * k];
        self.basis_into(x, &mut z, &mut p, &mut der_flat);
        let der = (0..d)
            .map(|i| der_flat[i * k..(i + 1) * k].to_vec())
            .collect();
        (p, der)
    }
    pub fn fit(
        states: &[Vec<f64>],
        payoffs: &[f64],
        diffs: &[Vec<f64>],
        degree: usize,
        diff_weight: f64,
        ridge: f64,
    ) -> Self {
        let m = states.len();
        assert!(
            m > 0
                && payoffs.len() == m
                && diffs.len() == m
                && states.iter().all(|x| x.len() == states[0].len())
                && diffs.iter().all(|x| x.len() == states[0].len())
                && states.iter().flatten().all(|x| x.is_finite())
                && payoffs.iter().all(|x| x.is_finite())
                && diffs.iter().flatten().all(|x| x.is_finite())
                && diff_weight.is_finite()
                && diff_weight >= 0.0
                && ridge.is_finite()
                && ridge >= 0.0,
            "invalid differential-regression dimensions or parameters"
        );
        let d = states[0].len();
        assert!(d > 0, "regression requires at least one state variable");
        let (mean, std) = (0..d)
            .map(|j| {
                ColumnScale::fit(states.iter().map(|x| x[j]))
                    .map_or((states[0][j], 1e-12), |scale| scale.moments())
            })
            .unzip();
        let k = dense_polynomial_size(d, degree).expect("polynomial design too large");
        let mut model = Self {
            mean,
            std,
            exponents: enumerate_total_degree(d, degree).expect("polynomial design too large"),
            coefficients: Vec::new(),
        };
        let mut lhs = DMatrix::<f64>::zeros(k, k);
        let mut rhs = DVector::<f64>::zeros(k);
        // Bound both the intercept sum and the weighted slope labels.
        let root_weight = diff_weight.sqrt();
        let peak = payoffs.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let unit = if peak > f64::MAX / m as f64 / root_weight.max(1.) {
            peak
        } else {
            1.0
        };
        let y_norm = payoffs.iter().map(|y| y / unit).fold(0., f64::hypot);
        let slope = |s: usize, q: usize| {
            if unit == 1.0 {
                diffs[s][q] * model.std[q]
            } else {
                ql_math::scaled_math::mul_ratio(diffs[s][q], model.std[q], unit)
            }
        };
        let slope_weights: Vec<f64> = (0..d)
            .map(|q| {
                // At payoff roots retain the supplied slope weight.
                if diff_weight == 0. || y_norm == 0. {
                    return root_weight;
                }
                let z_norm = (0..m).map(|s| slope(s, q)).fold(0., f64::hypot);
                if z_norm.is_normal() {
                    return ql_math::scaled_math::mul_ratio(root_weight, y_norm, z_norm)
                        .min(f64::MAX);
                }
                // A finite label times a finite state scale may not fit.
                // Keep those units separate until the norm ratio is formed.
                let peak = diffs.iter().map(|g| g[q].abs()).fold(0., f64::max);
                if peak == 0. {
                    return root_weight;
                }
                let norm = diffs.iter().map(|g| g[q] / peak).fold(0., f64::hypot);
                (ql_ad::ScaledJetCoeff::from_f64(root_weight) * y_norm * unit
                    / peak
                    / norm
                    / model.std[q])
                    .to_f64()
                    .min(f64::MAX)
            })
            .collect();
        // Equilibrate only when the weighted Gram can round away the value
        // term. Ordinary rank-deficient fits keep their minimum-norm solution.
        let scales: Vec<f64> = model
            .exponents
            .iter()
            .map(|powers| {
                powers
                    .iter()
                    .zip(&slope_weights)
                    .filter_map(|(&p, &w)| (p != 0 && w > 1. / f64::EPSILON.sqrt()).then_some(w))
                    .fold(1., f64::max)
            })
            .collect();
        let mut z = vec![0.0; d];
        let mut p = vec![0.0; k];
        let mut der = vec![0.0; d * k];
        for s in 0..m {
            model.basis_into(&states[s], &mut z, &mut p, &mut der);
            for (p, scale) in p.iter_mut().zip(&scales) {
                *p /= scale;
            }
            for i in 0..k {
                rhs[i] += p[i] * (payoffs[s] / unit);
                for j in 0..k {
                    lhs[(i, j)] += p[i] * p[j];
                }
            }
            if diff_weight > 0. {
                for q in 0..d {
                    let weight = slope_weights[q];
                    let value = slope(s, q);
                    let z = if value.is_normal() || diffs[s][q] == 0. {
                        value * weight
                    } else {
                        (ql_ad::ScaledJetCoeff::from_f64(diffs[s][q]) * model.std[q] * weight
                            / unit)
                            .to_f64()
                    };
                    let row = &mut der[q * k..(q + 1) * k];
                    for (derivative, scale) in row.iter_mut().zip(&scales) {
                        *derivative *= weight / scale;
                    }
                    for i in 0..k {
                        rhs[i] += row[i] * z;
                        for j in 0..k {
                            lhs[(i, j)] += row[i] * row[j];
                        }
                    }
                }
            }
        }
        for i in 0..k {
            lhs[(i, i)] += ridge / scales[i] / scales[i] * m as f64;
        }
        model.coefficients = lhs
            .svd(true, true)
            .solve(&rhs, 1e-12)
            .ok()
            .map(|sol| {
                sol.iter()
                    .zip(scales)
                    .map(|(b, scale)| b / scale * unit)
                    .collect()
            })
            .unwrap_or_else(|| vec![0.0; k]);
        model
    }
    pub fn predict_value(&self, x: &[f64]) -> f64 {
        assert_eq!(
            x.len(),
            self.mean.len(),
            "regressor state dimension mismatch"
        );
        let mut value = 0.0;
        let normalized: Vec<f64> = x
            .iter()
            .zip(self.mean.iter().zip(self.std.iter()))
            .map(|(&xi, (&mean_i, &std_i))| standardized_value(xi, mean_i, std_i))
            .collect();
        for (coefficient, exponent) in self.coefficients.iter().zip(&self.exponents) {
            let mut basis = 1.0;
            for i in 0..self.mean.len() {
                basis *= normalized[i].powi(exponent[i] as i32);
            }
            value += coefficient * basis;
        }
        value
    }
    pub fn predict_gradient(&self, x: &[f64]) -> Vec<f64> {
        let (_, d) = self.basis(x);
        d.iter()
            .enumerate()
            .map(|(i, v)| {
                v.iter()
                    .zip(&self.coefficients)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / self.std[i]
            })
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GreeneWooldridgeHeckmanSelectionGmmSpec<T: Real = f64> {
    pub selection_z_scores: Vec<T>,
    pub factor_exposures_x: Vec<T>,
    pub observed_returns_y: Vec<T>,
    pub gmm_moment_conditions_bar_g: [T; 3],
    pub gmm_weighting_matrix_diag: [T; 3],
    pub sample_size_n: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GreeneWooldridgeHeckmanSelectionGmmReport<T: Real = f64> {
    pub inverse_mills_ratios: Vec<T>,
    pub naive_survivorship_biased_alpha: T,
    pub naive_factor_beta: T,
    pub heckman_corrected_alpha: T,
    pub heckman_corrected_beta: T,
    pub heckman_mills_lambda_coeff: T,
    pub survivorship_alpha_bias: T,
    pub hansen_gmm_j_statistic: T,
}
pub fn evaluate_greene_wooldridge_heckman_survivorship_and_gmm<T: Real>(
    s: &GreeneWooldridgeHeckmanSelectionGmmSpec<T>,
) -> GreeneWooldridgeHeckmanSelectionGmmReport<T> {
    let n = s
        .selection_z_scores
        .len()
        .min(s.factor_exposures_x.len())
        .min(s.observed_returns_y.len());
    let mills: Vec<_> = s.selection_z_scores[..n]
        .iter()
        .copied()
        .map(ql_math::normal_inverse_mills_ratio_ad)
        .collect();
    let (x, mx, sx) = centered_column(&s.factor_exposures_x[..n]);
    let (y, my, sy) = centered_column(&s.observed_returns_y[..n]);
    let (l, ml, sl) = centered_column(&mills);
    let (mut cxx, mut cll, mut cxl, mut cxy, mut cyl) =
        (T::zero(), T::zero(), T::zero(), T::zero(), T::zero());
    for i in 0..n {
        cxx += x[i] * x[i];
        cll += l[i] * l[i];
        cxl += x[i] * l[i];
        cxy += x[i] * y[i];
        cyl += l[i] * y[i];
    }
    let nan = T::from_f64(f64::NAN);
    let beta = if cxx.val() > 0. {
        (cxy / cxx) * (sy / sx)
    } else {
        nan
    };
    let alpha = my - beta * mx;
    let [bx, bl] =
        ql_math::checked_small_solve([[cxx, cxl], [cxl, cll]], [cxy, cyl]).unwrap_or([nan; 2]);
    let cbeta = bx * (sy / sx);
    let clambda = bl * (sy / sl);
    let calpha = my - cbeta * mx - clambda * ml;
    let mut j = T::zero();
    for i in 0..3 {
        j += s.gmm_moment_conditions_bar_g[i]
            * s.gmm_weighting_matrix_diag[i]
            * s.gmm_moment_conditions_bar_g[i];
    }
    j *= s.sample_size_n;
    GreeneWooldridgeHeckmanSelectionGmmReport {
        inverse_mills_ratios: mills,
        naive_survivorship_biased_alpha: alpha,
        naive_factor_beta: beta,
        heckman_corrected_alpha: calpha,
        heckman_corrected_beta: cbeta,
        heckman_mills_lambda_coeff: clambda,
        survivorship_alpha_bias: alpha - calpha,
        hansen_gmm_j_statistic: j,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HastieTibshiraniElasticNetGcvSpec<T: Real = f64> {
    pub design_matrix_x: Vec<[T; 3]>,
    pub response_y: Vec<T>,
    pub l1_penalty_lambda1: T,
    pub l2_penalty_lambda2: T,
    pub smoothing_eps: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HastieTibshiraniElasticNetGcvReport<T: Real = f64> {
    pub ols_weights: [T; 3],
    pub ridge_weights: [T; 3],
    pub elastic_net_weights: [T; 3],
    pub effective_degrees_of_freedom: T,
    pub in_sample_mse: T,
    pub generalized_cross_validation_gcv: T,
    pub l1_norm_shrinkage_ratio: T,
}
fn dot3<T: Real>(x: [T; 3], y: [T; 3]) -> T {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

// Restrict the normal equations to one signed support. Inactive coordinates
// get an identity row so the same checked solver covers every support size.
fn restricted_system<T: Real>(
    mut h: [[T; 3]; 3],
    mut z: [T; 3],
    l1: T,
    signs: [f64; 3],
) -> ([[T; 3]; 3], [T; 3]) {
    for i in 0..3 {
        if signs[i] == 0. {
            h[i] = [T::zero(); 3];
            h[i][i] = T::one();
            z[i] = T::zero();
        } else {
            z[i] -= l1 * signs[i];
        }
    }
    (h, z)
}

fn smooth_penalty_system<T: Real>(
    mut h: [[T; 3]; 3],
    mut z: [T; 3],
    b: [T; 3],
    l1: T,
    eps: T,
) -> ([[T; 3]; 3], [T; 3]) {
    // Newton equation at b for λ₁ Σ sqrt(bⱼ²+ε²). The Hessian uses
    // λ₁ ε²/(bⱼ²+ε²)^(3/2), including off-diagonal entries of XᵀX.
    for i in 0..3 {
        let scale = b[i].val().hypot(eps.val());
        let u = b[i] / scale;
        let v = eps / scale;
        let r = (u * u + v * v).sqrt();
        let direction = u / r;
        let curvature = v / r;
        h[i][i] += l1 / scale / r * curvature * curvature;
        z[i] -= l1 * direction * direction * direction;
    }
    (h, z)
}

fn elastic_fit<T: Real>(
    gram: [[T; 3]; 3],
    base: [[T; 3]; 3],
    rhs: [T; 3],
    l1: T,
    eps: T,
) -> Option<([T; 3], T)> {
    let a = base.map(|row| row.map(|x| x.val()));
    let z = rhs.map(|x| x.val());
    let lambda = l1.val();
    let smooth = eps.val().abs();
    let mut support = [1.; 3];
    let (b, h) = if smooth == 0. {
        // Try the 27 signed supports on primals and record just the chosen
        // solve on tape. At λ₁=0 the right derivative solves the same KKT
        // system with signs fixed only on nonzero ridge coefficients.
        let (target, penalty, fixed) = if lambda == 0. {
            ([0.; 3], 1., ql_math::checked_small_solve(a, z)?)
        } else {
            (z, lambda, [0.; 3])
        };
        let (signs, solution) = (0..27).find_map(|code| {
            let signs = std::array::from_fn(|i| [0., 1., -1.][(code / 3usize.pow(i as u32)) % 3]);
            if (0..3).any(|i| fixed[i] != 0. && fixed[i] * signs[i] <= 0.) {
                return None;
            }
            let (h, y) = restricted_system(a, target, penalty, signs);
            let b = ql_math::checked_small_solve(h, y)?;
            (0..3)
                .all(|i| {
                    if signs[i] == 0. {
                        (dot3(a[i], b) - target[i]).abs() <= penalty
                    } else {
                        fixed[i] != 0. || b[i] * signs[i] > 0.
                    }
                })
                .then_some((signs, b))
        })?;
        let (h, y) = if lambda == 0. {
            // At zero penalty the fitted-value Jacobian is the full ridge
            // Jacobian, even where a response coefficient happens to vanish.
            (
                base,
                std::array::from_fn(|i| rhs[i] + l1 * dot3(a[i], solution)),
            )
        } else {
            support = signs;
            restricted_system(base, rhs, l1, support)
        };
        (ql_math::checked_small_solve(h, y)?, h)
    } else {
        let mut b = [0.; 3];
        let mut converged = false;
        for _ in 0..64 {
            // A correlated design can amplify rounding in a coefficient
            // update even at an accurate root. Check the equations themselves.
            if (0..3).all(|i| {
                let penalty = lambda * (b[i] / f64::hypot(b[i], smooth));
                let scale = z[i].abs() + penalty.abs() + dot3(a[i].map(f64::abs), b.map(f64::abs));
                (dot3(a[i], b) - z[i] + penalty).abs() <= 64. * f64::EPSILON * scale
            }) {
                converged = true;
                break;
            }
            let (h, y) = smooth_penalty_system(a, z, b, lambda, smooth);
            let next = ql_math::checked_small_solve(h, y)?;
            let d: [f64; 3] = std::array::from_fn(|i| next[i] - b[i]);
            // Minimize along the Newton direction if a full step overshoots.
            let trial = |step: f64| std::array::from_fn(|i| b[i] + step * d[i]);
            let slope = |step| {
                let v = trial(step);
                (0..3)
                    .map(|i| d[i] * (dot3(a[i], v) - z[i] + lambda * (v[i] / v[i].hypot(smooth))))
                    .sum::<f64>()
            };
            b = if slope(1.) <= 0. {
                next
            } else {
                let (mut lo, mut hi) = (0., 1.);
                for _ in 0..36 {
                    let mid = (lo + hi) * 0.5;
                    if slope(mid) < 0. { lo = mid } else { hi = mid }
                }
                trial(hi)
            };
        }
        if !converged {
            return None;
        }
        // Two Newton corrections at the root recover first and second jets.
        let mut b = b.map(T::from_f64);
        for _ in 0..2 {
            let (h, y) = smooth_penalty_system(base, rhs, b, l1, eps);
            b = ql_math::checked_small_solve(h, y)?;
        }
        (b, smooth_penalty_system(base, rhs, b, l1, eps).0)
    };
    // Trace of the fitted-response Jacobian X H⁻¹ Xᵀ on the active design.
    let mut df = T::zero();
    for i in 0..3 {
        if support[i] != 0. {
            let col = std::array::from_fn(|j| {
                if support[j] == 0. {
                    T::zero()
                } else {
                    gram[i][j]
                }
            });
            df += ql_math::checked_small_solve(h, col)?[i];
        }
    }
    Some((b, df))
}

/// Fit least squares, ridge and the elastic net. A positive `smoothing_eps`
/// replaces each absolute value with sqrt(β² + ε²). At zero use the exact
/// signed support, with inactive coefficients at a threshold tie.
pub fn solve_hastie_tibshirani_elastic_net_and_gcv<T: Real>(
    s: &HastieTibshiraniElasticNetGcvSpec<T>,
) -> HastieTibshiraniElasticNetGcvReport<T> {
    let pairs = s.design_matrix_x.iter().zip(&s.response_y);
    let n = pairs.len() as f64;
    let mut gram = [[T::zero(); 3]; 3];
    let mut rhs = [T::zero(); 3];
    for (&x, &y) in pairs.clone() {
        for i in 0..3 {
            for j in 0..3 {
                gram[i][j] += x[i] * x[j];
            }
            rhs[i] += x[i] * y;
        }
    }
    let nan = T::from_f64(f64::NAN);
    let ols = ql_math::checked_small_solve(gram, rhs).unwrap_or([nan; 3]);
    let mut base = gram;
    for (i, row) in base.iter_mut().enumerate() {
        row[i] += s.l2_penalty_lambda2;
    }
    let ridge = ql_math::checked_small_solve(base, rhs).unwrap_or([nan; 3]);
    let (en, df) = elastic_fit(gram, base, rhs, s.l1_penalty_lambda1, s.smoothing_eps)
        .unwrap_or(([nan; 3], nan));
    let mut mse = T::zero();
    for (&x, &y) in pairs {
        let e = y - dot3(x, en);
        mse += e * e;
    }
    mse = mse / n;
    let unused = T::one() - df / n;
    let gcv = mse / unused / unused;
    let norm = |b: [T; 3]| b[0].abs() + b[1].abs() + b[2].abs();
    let shrink = norm(en) / norm(ols);
    HastieTibshiraniElasticNetGcvReport {
        ols_weights: ols,
        ridge_weights: ridge,
        elastic_net_weights: en,
        effective_degrees_of_freedom: df,
        in_sample_mse: mse,
        generalized_cross_validation_gcv: gcv,
        l1_norm_shrinkage_ratio: shrink,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HastieKernelRidgeLoocvSpec<T: Real = f64> {
    pub feature_x: [T; 4],
    pub target_y: [T; 4],
    pub rbf_bandwidth_ell: T,
    pub ridge_penalty_lambda: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HastieKernelRidgeLoocvReport<T: Real = f64> {
    pub dual_weights_alpha: [T; 4],
    pub fitted_values: [T; 4],
    pub hat_matrix_leverages: [T; 4],
    pub effective_degrees_of_freedom: T,
    pub in_sample_mse: T,
    pub loocv_shortcut_mse: T,
    pub loocv_bruteforce_mse: T,
    pub loocv_shortcut_identity_error: T,
    pub gcv_score: T,
}

fn solve_loocv_system<T: Real, const N: usize>(a: [[T; N]; N], b: [T; N]) -> [T; N] {
    if let Some(x) = ql_math::checked_small_solve(a, b) {
        return x;
    }
    if (0..N).all(|i| {
        a[i][i].val().is_infinite()
            && b[i].all_lanes_finite()
            && (0..N).all(|j| i == j || a[i][j].all_lanes_finite())
    }) {
        return [T::zero(); N];
    }
    [T::from_f64(f64::NAN); N]
}

pub fn evaluate_hastie_kernel_ridge_and_exact_loocv<T: Real>(
    s: &HastieKernelRidgeLoocvSpec<T>,
) -> HastieKernelRidgeLoocvReport<T> {
    let mut k_mat = [[T::zero(); 4]; 4];
    let mut a_mat = [[T::zero(); 4]; 4];
    for i in 0..4 {
        k_mat[i][i] = T::one();
        a_mat[i][i] = T::one() + s.ridge_penalty_lambda;
        for j in (i + 1)..4 {
            let diff = s.feature_x[i] - s.feature_x[j];
            let ell = s.rbf_bandwidth_ell;
            let d = if diff.val().is_finite() {
                diff / ell
            } else {
                s.feature_x[i] / ell - s.feature_x[j] / ell
            };
            let kernel = (-d * 0.5 * d).exp();
            k_mat[i][j] = kernel;
            k_mat[j][i] = kernel;
            a_mat[i][j] = kernel;
            a_mat[j][i] = kernel;
        }
    }
    let alpha = solve_loocv_system(a_mat, s.target_y);
    let mut fit = [T::zero(); 4];
    let mut lev = [T::zero(); 4];
    let mut inverse_diagonal = [T::zero(); 4];
    let mut df = T::zero();
    for i in 0..4 {
        let mut yi = T::zero();
        for j in 0..4 {
            yi += k_mat[i][j] * alpha[j];
        }
        fit[i] = yi;
        let mut ei = [T::zero(); 4];
        ei[i] = T::one();
        let col = solve_loocv_system(a_mat, ei);
        inverse_diagonal[i] = col[i];
        let mut sii = T::zero();
        for j in 0..4 {
            sii += k_mat[i][j] * col[j];
        }
        lev[i] = sii;
        df += sii;
    }
    let mut in_mse = T::zero();
    let mut loocv_short = T::zero();
    let mut loocv_brute = T::zero();
    let mut id_err_sq = T::zero();
    // For A = K + λI, y - fitted = λα and I - H = λ A⁻¹.
    // Cancel λ analytically, including the interpolation limit λ = 0.
    let mean_diagonal = inverse_diagonal
        .iter()
        .copied()
        .fold(T::zero(), |a, b| a + b)
        / 4.;
    let infinite_penalty = s.ridge_penalty_lambda.val().is_infinite();
    let mut gcv = T::zero();
    for i in 0..4 {
        let res = s.target_y[i] - fit[i];
        in_mse += res * res;
        let e_short = if infinite_penalty {
            res
        } else {
            alpha[i] / inverse_diagonal[i]
        };
        let e_gcv = if infinite_penalty {
            res
        } else {
            alpha[i] / mean_diagonal
        };
        gcv += e_gcv * e_gcv;
        loocv_short += e_short * e_short;
        let mut sub_a = [[T::zero(); 3]; 3];
        let mut sub_y = [T::zero(); 3];
        let mut r_idx = 0;
        for r in 0..4 {
            if r != i {
                sub_y[r_idx] = s.target_y[r];
                let mut c_idx = 0;
                for (c, value) in a_mat[r].iter().enumerate() {
                    if c != i {
                        sub_a[r_idx][c_idx] = *value;
                        c_idx += 1;
                    }
                }
                r_idx += 1;
            }
        }
        let sub_alpha = solve_loocv_system(sub_a, sub_y);
        let mut y_hat_minus_i = T::zero();
        let mut c_idx = 0;
        for (c, value) in k_mat[i].iter().enumerate() {
            if c != i {
                y_hat_minus_i += *value * sub_alpha[c_idx];
                c_idx += 1;
            }
        }
        let e_brute = s.target_y[i] - y_hat_minus_i;
        loocv_brute += e_brute * e_brute;
        let diff = e_brute - e_short;
        id_err_sq += diff * diff;
    }
    let four = T::from_f64(4.0);
    in_mse /= four;
    loocv_short /= four;
    loocv_brute /= four;
    gcv /= four;
    HastieKernelRidgeLoocvReport {
        dual_weights_alpha: alpha,
        fitted_values: fit,
        hat_matrix_leverages: lev,
        effective_degrees_of_freedom: df,
        in_sample_mse: in_mse,
        loocv_shortcut_mse: loocv_short,
        loocv_bruteforce_mse: loocv_brute,
        loocv_shortcut_identity_error: if id_err_sq.val() == 0. {
            T::zero()
        } else {
            id_err_sq.sqrt()
        },
        gcv_score: gcv,
    }
}

pub(super) fn soft_threshold<T: Real>(score: T, penalty: T) -> T {
    if score.val() > penalty.val() {
        score - penalty
    } else if score.val() < -penalty.val() {
        score + penalty
    } else if penalty.val() == 0. {
        score
    } else {
        T::zero()
    }
}

// Solve the standardized two-feature problem in the sum and difference
// directions. A null direction with zero score takes the minimum-norm value.
fn grouped_ridge<T: Real>(x: T, y: T, rho: T, ridge: T) -> [T; 2] {
    let component = |score: T, eigenvalue: T| {
        if eigenvalue.val() == 0. && score.val() == 0. {
            T::zero()
        } else {
            score * 0.5 / eigenvalue
        }
    };
    let mean = component(x + y, T::one() + rho + ridge);
    let half_diff = component(x - y, T::one() - rho + ridge);
    [mean + half_diff, mean - half_diff]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HastieZouElasticNetGroupingSpec<T: Real = f64> {
    pub collinear_rho01: T,
    pub feature_target_corrs: [T; 3],
    pub lasso_penalty_lambda1: T,
    pub ridge_penalty_lambda2: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HastieZouElasticNetGroupingReport<T: Real = f64> {
    pub elastic_net_betas: [T; 3],
    pub pure_ridge_betas: [T; 3],
    pub collinear_pair_beta_gap: T,
    pub zou_hastie_grouping_upper_bound: T,
    pub grouping_theorem_bound_slack: T,
    pub elastic_net_objective_value: T,
    pub coordinate_fixed_point_error: T,
}

/// Unit-norm response and predictors, with objective ½ RSS + λ₁‖β‖₁ + ½ λ₂‖β‖².
/// The third predictor is orthogonal to the first two.
pub fn evaluate_hastie_zou_elastic_net_and_grouping<T: Real>(
    spec: &HastieZouElasticNetGroupingSpec<T>,
) -> HastieZouElasticNetGroupingReport<T> {
    let rho = spec.collinear_rho01;
    let c = spec.feature_target_corrs;
    let l1 = spec.lasso_penalty_lambda1.max_val(T::zero());
    let l2 = spec.ridge_penalty_lambda2.max_val(T::zero());
    let denom = T::one() + l2;
    let coordinate = |score: T| soft_threshold(score, l1) / denom;
    let [r0, r1] = grouped_ridge(c[0], c[1], rho, l2);

    // With one coefficient fixed at zero the other's solution is univariate.
    // The residual score identifies the sign (or inactivity) of the excluded
    // coefficient at the joint optimum by convexity.
    let active_sign = |i: usize, j: usize| {
        let other = soft_threshold(c[j].val(), l1.val());
        // Keep λ₂ separate so even a ridge below one ulp breaks a tie
        // between exchanging identical predictors and dropping one.
        let margin = |u: f64| (-rho.val()).mul_add(other, u) + l2.val() * u;
        if margin(c[i].val() - l1.val()) > 0. {
            1.
        } else if margin(c[i].val() + l1.val()) < 0. {
            -1.
        } else {
            0.
        }
    };
    let s0 = active_sign(0, 1);
    let s1 = active_sign(1, 0);
    let [x, y] = if l2.val() == 0. && rho.val().abs() == 1. && c[0].val() == rho.val() * c[1].val()
    {
        [coordinate(c[0]) * 0.5, coordinate(c[1]) * 0.5]
    } else if l1.val() > 0. && s0 == 0. {
        [T::zero(), coordinate(c[1])]
    } else if l1.val() > 0. && s1 == 0. {
        [coordinate(c[0]), T::zero()]
    } else {
        // At λ₁=0 an inactive coordinate stays zero as the penalty rises.
        // Its subgradient offsets the change in the other coefficient.
        let slope = |s, other| {
            if s == 0. {
                rho.val() * other / denom.val()
            } else {
                s
            }
        };
        grouped_ridge(
            c[0] - l1 * slope(s0, s1),
            c[1] - l1 * slope(s1, s0),
            rho,
            l2,
        )
    };
    let t = coordinate(c[2]);
    let gap = (x - y).abs();
    // Zou and Hastie, Theorem 1 and Eq. 20 with ‖y‖₂ = 1.
    let upper = if l2.val() > 0. {
        ((T::one() - rho) * 2.).sqrt() / l2
    } else {
        T::from_f64(f64::INFINITY)
    };
    let b = [x, y, t];
    let norm2 = dot3(b, b);
    let obj = (T::one() + (rho * x * y - dot3(c, b)) * 2. + norm2 * denom) * 0.5
        + l1 * (x.abs() + y.abs() + t.abs());

    HastieZouElasticNetGroupingReport {
        elastic_net_betas: b,
        pure_ridge_betas: [r0, r1, c[2] / denom],
        collinear_pair_beta_gap: gap,
        zou_hastie_grouping_upper_bound: upper,
        grouping_theorem_bound_slack: upper - gap,
        elastic_net_objective_value: obj,
        coordinate_fixed_point_error: (coordinate(c[0] - rho * y) - x).abs()
            + (coordinate(c[1] - rho * x) - y).abs(),
    }
}

// Hastie, Tibshirani & Friedman (2009) Positive-Part James–Stein Empirical-Bayes Shrinkage
// & Stein's Unbiased Risk Estimate (`SURE`) Dominance Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HastieJamesSteinSureSpec<T: Real = f64> {
    pub sample_means_y: [T; 4],
    pub grand_prior_target_mu0: T,
    pub noise_variance_sigma2: T,
    pub singular_values_squared: [T; 4],
    pub ridge_penalty_lambda: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HastieJamesSteinSureReport<T: Real = f64> {
    pub james_stein_shrinkage_factor_b: T,
    pub shrunk_estimates_theta_js: [T; 4],
    pub mle_expected_risk: T,
    pub stein_unbiased_risk_estimate_sure: T,
    pub sure_risk_reduction_pct: T,
    pub ridge_effective_degrees_of_freedom: T,
}

fn ridge_factor<T: Real>(eigenvalue: T, lambda: T) -> T {
    let scale = eigenvalue.val().max(lambda.val());
    if scale == 0. {
        return T::zero();
    }
    let d = eigenvalue / scale;
    d / (d + lambda / scale)
}

/// Positive-part James–Stein shrinkage about the supplied fixed prior.
/// SURE is an unbiased estimate and can be negative.
pub fn evaluate_hastie_james_stein_empirical_bayes_sure<T: Real>(
    spec: &HastieJamesSteinSureSpec<T>,
) -> HastieJamesSteinSureReport<T> {
    let sig2 = spec.noise_variance_sigma2;
    let target = spec.grand_prior_target_mu0;
    let deviations = spec.sample_means_y.map(|v| v - target);
    let unit = deviations.iter().map(|x| x.val().abs()).fold(0., f64::max);
    let b = if unit == 0. {
        T::from_f64(if sig2.val() == 0. { 0. } else { f64::INFINITY })
    } else {
        let radius = deviations.iter().fold(T::zero(), |sum, &x| {
            let z = x / unit;
            sum + z * z
        });
        (sig2 / unit / unit) * 2. / radius
    };
    let mle = sig2 * 4.;
    // Inside the positive-part cutoff, the estimate is constant, so its
    // divergence vanishes. Outside, use the ordinary James–Stein identity.
    let (theta, sure) = if b.val() >= 1. {
        let radius = deviations.into_iter().fold(T::zero(), |sum, x| sum + x * x);
        ([target; 4], radius - mle)
    } else {
        (
            deviations.map(|x| target + (T::one() - b) * x),
            sig2 * (T::from_f64(4.) - b * 2.),
        )
    };
    let lambda = spec.ridge_penalty_lambda.max_val(T::zero());
    let df = spec
        .singular_values_squared
        .into_iter()
        .fold(T::zero(), |sum, d| {
            sum + ridge_factor(d.max_val(T::zero()), lambda)
        });

    HastieJamesSteinSureReport {
        james_stein_shrinkage_factor_b: b,
        shrunk_estimates_theta_js: theta,
        mle_expected_risk: mle,
        stein_unbiased_risk_estimate_sure: sure,
        sure_risk_reduction_pct: if mle.val() == 0. {
            T::zero()
        } else {
            (T::one() - sure / mle) * 100.
        },
        ridge_effective_degrees_of_freedom: df,
    }
}

// Hastie, Tibshirani & Friedman (2009) Partial Least Squares (`PLS` Krylov Subspace)
// vs. Principal Component Regression (`PCR`) & Ridge Shrinkage Factors Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HtfPlsKrylovShrinkageSpec<T: Real = f64> {
    pub pc_eigenvalues_d2: [T; 3],
    pub ols_pc_projections_u: [T; 3],
    pub ridge_penalty_lambda: T,
    pub noise_variance_sigma2: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HtfPlsKrylovShrinkageReport<T: Real = f64> {
    pub pls1_direction_weights: [T; 3],
    pub pls1_shrinkage_factors: [T; 3],
    pub ridge_shrinkage_factors: [T; 3],
    pub pcr1_retained_projection: T,
    pub pls1_fitted_norm_sq: T,
    pub super_unitary_expansion_factor_max: T,
}

pub fn evaluate_htf_pls_vs_pcr_krylov_shrinkage<T: Real>(
    spec: &HtfPlsKrylovShrinkageSpec<T>,
) -> HtfPlsKrylovShrinkageReport<T> {
    let d = spec.pc_eigenvalues_d2.map(|x| x.max_val(T::zero()));
    let u = spec.ols_pc_projections_u;
    let lam = spec.ridge_penalty_lambda.max_val(T::zero());
    let ridge_f = d.map(|x| ridge_factor(x, lam));

    // The first Krylov direction is c = Xᵀy. Scale both inputs before
    // squaring, then regress on Xc. Both scale choices cancel analytically.
    let maximum = |xs: [T; 3]| xs.into_iter().map(|x| x.val().abs()).fold(0., f64::max);
    let d_unit = maximum(d);
    let u_unit = maximum(u);
    let mut pls_w = [T::zero(); 3];
    let mut pls_f = [T::zero(); 3];
    if d_unit > 0. && u_unit > 0. {
        let eigen = d.map(|x| x / d_unit);
        let c = std::array::from_fn(|j| eigen[j] * (u[j] / u_unit));
        let c_unit = maximum(c);
        if c_unit > 0. {
            let squares = c.map(|x| {
                let v = x / c_unit;
                v * v
            });
            let norm = squares[0] + squares[1] + squares[2];
            pls_w = squares.map(|x| x / norm);
            let projected = dot3(eigen, pls_w);
            pls_f = eigen.map(|x| x / projected);
        }
    }

    // Noise-regularized fitted response energy:
    let mut pls_norm_sq = T::zero();
    for j in 0..3 {
        let sh = pls_f[j] * u[j];
        pls_norm_sq += d[j] * sh * sh + spec.noise_variance_sigma2 * pls_f[j] * pls_f[j];
    }
    let max_f = pls_f[0].max_val(pls_f[1]).max_val(pls_f[2]);

    HtfPlsKrylovShrinkageReport {
        pls1_direction_weights: pls_w,
        pls1_shrinkage_factors: pls_f,
        ridge_shrinkage_factors: ridge_f,
        pcr1_retained_projection: u[0],
        pls1_fitted_norm_sq: pls_norm_sq,
        super_unitary_expansion_factor_max: max_f,
    }
}
