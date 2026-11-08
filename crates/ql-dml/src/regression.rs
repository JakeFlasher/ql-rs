use nalgebra::{DMatrix, DVector};
use ql_ad::Real;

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
fn solve_kkt_linear<T: Real>(aug: &mut [T], n: usize, out: &mut [T]) {
    let stride = n + 1;
    assert!(aug.len() >= n * stride && out.len() >= n);
    for i in 0..n {
        let mut p = i;
        for r in (i + 1)..n {
            if aug[r * stride + i].abs().val() > aug[p * stride + i].abs().val() {
                p = r;
            }
        }
        if p != i {
            for j in 0..stride {
                aug.swap(i * stride + j, p * stride + j);
            }
        }
        let piv = if aug[i * stride + i].abs().val() < 1e-14 {
            T::from_f64(1e-14)
        } else {
            aug[i * stride + i]
        };
        for j in i..=n {
            aug[i * stride + j] /= piv;
        }
        for r in 0..n {
            if r == i {
                continue;
            }
            let f = aug[r * stride + i];
            for j in i..=n {
                let pivot_value = aug[i * stride + j];
                aug[r * stride + j] -= f * pivot_value;
            }
        }
    }
    for i in 0..n {
        out[i] = aug[i * stride + n];
    }
}

pub fn solve_agrawal_boyd_differentiable_qp_layer<T: Real>(
    s: &AgrawalBoydDifferentiableQpSpec<T>,
) -> AgrawalBoydDifferentiableQpReport<T> {
    let n = s.q_linear.len();
    let m = s.g_ineq.len();
    let p = s.a_eq.len();
    let mut z = vec![T::zero(); n];
    if p > 0 {
        let mut aa = vec![T::zero(); p * (p + 1)];
        for i in 0..p {
            for j in 0..p {
                aa[i * (p + 1) + j] = (0..n).fold(T::zero(), |a, k| {
                    a + s.a_eq[i].get(k).copied().unwrap_or(T::zero())
                        * s.a_eq[j].get(k).copied().unwrap_or(T::zero())
                });
            }
            aa[i * (p + 1) + p] = s.b_eq.get(i).copied().unwrap_or(T::zero());
        }
        let mut y = vec![T::zero(); p];
        solve_kkt_linear(&mut aa, p, &mut y);
        for (k, z_value) in z.iter_mut().enumerate() {
            *z_value = (0..p).fold(T::zero(), |a, i| {
                a + s.a_eq[i].get(k).copied().unwrap_or(T::zero()) * y[i]
            });
        }
    }
    let mut lambda = vec![T::zero(); m];
    for j in 0..m {
        let gz = s.g_ineq[j]
            .iter()
            .zip(z.iter())
            .map(|(&a, &b)| a * b)
            .fold(T::zero(), |a, b| a + b);
        lambda[j] = s.barrier_tau
            / (s.h_ineq.get(j).copied().unwrap_or(T::zero()) - gz).max_val(T::from_f64(0.5));
    }
    let mut nu = vec![T::zero(); p];
    let mut slacks = vec![T::zero(); m];
    let dim = n + m + p;
    let stride = dim + 1;
    let mut aug = vec![T::zero(); dim * stride];
    let mut step = vec![T::zero(); dim];
    for _ in 0..25 {
        aug.fill(T::zero());
        for i in 0..n {
            for k in 0..n {
                aug[i * stride + k] = s
                    .q_matrix
                    .get(i)
                    .and_then(|r| r.get(k))
                    .copied()
                    .unwrap_or(T::zero());
            }
            for j in 0..m {
                aug[i * stride + n + j] = s.g_ineq[j].get(i).copied().unwrap_or(T::zero());
            }
            for l in 0..p {
                aug[i * stride + n + m + l] = s.a_eq[l].get(i).copied().unwrap_or(T::zero());
            }
            let mut r = s.q_linear[i];
            for k in 0..n {
                r += aug[i * stride + k] * z[k];
            }
            for j in 0..m {
                r += aug[i * stride + n + j] * lambda[j];
            }
            for l in 0..p {
                r += aug[i * stride + n + m + l] * nu[l];
            }
            aug[i * stride + dim] = -r;
        }
        for j in 0..m {
            let row = n + j;
            let gz = s.g_ineq[j]
                .iter()
                .zip(z.iter())
                .map(|(&a, &b)| a * b)
                .fold(T::zero(), |a, b| a + b);
            let slack =
                (s.h_ineq.get(j).copied().unwrap_or(T::zero()) - gz).max_val(T::from_f64(1e-8));
            slacks[j] = slack;
            for k in 0..n {
                aug[row * stride + k] =
                    lambda[j] * s.g_ineq[j].get(k).copied().unwrap_or(T::zero());
            }
            aug[row * stride + n + j] = -slack;
            aug[row * stride + dim] =
                -(lambda[j] * (gz - s.h_ineq.get(j).copied().unwrap_or(T::zero())) + s.barrier_tau);
        }
        for l in 0..p {
            let row = n + m + l;
            for k in 0..n {
                aug[row * stride + k] = s.a_eq[l].get(k).copied().unwrap_or(T::zero());
            }
            let az = s.a_eq[l]
                .iter()
                .zip(z.iter())
                .map(|(&a, &b)| a * b)
                .fold(T::zero(), |a, b| a + b);
            aug[row * stride + dim] = -(az - s.b_eq.get(l).copied().unwrap_or(T::zero()));
        }
        solve_kkt_linear(&mut aug, dim, &mut step);
        let mut alpha = T::one();
        for j in 0..m {
            if step[n + j].val() < 0.0 {
                alpha = alpha.min_val(T::from_f64(0.99) * (-lambda[j] / step[n + j]));
            }
            let gdz = s.g_ineq[j]
                .iter()
                .enumerate()
                .map(|(k, &g)| g * step[k])
                .fold(T::zero(), |a, b| a + b);
            if gdz.val() > 0.0 {
                alpha = alpha.min_val(T::from_f64(0.99) * slacks[j] / gdz);
            }
        }
        alpha = alpha.max_val(T::from_f64(1e-4));
        for k in 0..n {
            z[k] += alpha * step[k];
        }
        for j in 0..m {
            lambda[j] += alpha * step[n + j];
        }
        for l in 0..p {
            nu[l] += alpha * step[n + m + l];
        }
    }
    let mut obj = T::zero();
    for i in 0..n {
        for (j, &z_j) in z.iter().enumerate().take(n) {
            obj += T::from_f64(0.5)
                * z[i]
                * s.q_matrix
                    .get(i)
                    .and_then(|r| r.get(j))
                    .copied()
                    .unwrap_or(T::zero())
                * z_j;
        }
        obj += s.q_linear[i] * z[i];
    }
    let mut stationarity = T::zero();
    for i in 0..n {
        let mut r = s.q_linear[i];
        for (j, &z_j) in z.iter().enumerate().take(n) {
            r += s
                .q_matrix
                .get(i)
                .and_then(|row| row.get(j))
                .copied()
                .unwrap_or(T::zero())
                * z_j;
        }
        for j in 0..m {
            r += s.g_ineq[j].get(i).copied().unwrap_or(T::zero()) * lambda[j];
        }
        for l in 0..p {
            r += s.a_eq[l].get(i).copied().unwrap_or(T::zero()) * nu[l];
        }
        stationarity = stationarity.max_val(r.abs());
    }
    let feas = (0..p).fold(T::zero(), |acc, l| {
        let az = s.a_eq[l]
            .iter()
            .zip(z.iter())
            .map(|(&a, &b)| a * b)
            .fold(T::zero(), |a, b| a + b);
        acc.max_val((az - s.b_eq.get(l).copied().unwrap_or(T::zero())).abs())
    });
    let reverse_kkt_grad_b_eq = nu.iter().map(|&x| -x).collect();
    let reverse_kkt_grad_h_ineq = lambda.iter().map(|&x| -x).collect();
    AgrawalBoydDifferentiableQpReport {
        optimal_primal_z: z.clone(),
        optimal_ineq_dual_lambda: lambda,
        optimal_eq_dual_nu: nu,
        optimal_objective_value: obj,
        kkt_stationarity_max_error: stationarity,
        primal_eq_feasibility_error: feas,
        reverse_kkt_grad_q_linear: z,
        reverse_kkt_grad_b_eq,
        reverse_kkt_grad_h_ineq,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DiffPolynomialRegressor {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub exponents: Vec<Vec<usize>>,
    pub coefficients: Vec<f64>,
}
fn enumerate(d: usize, degree: usize) -> Vec<Vec<usize>> {
    fn rec(i: usize, d: usize, left: usize, a: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if i == d {
            out.push(a.clone());
            return;
        }
        for k in 0..=left {
            a.push(k);
            rec(i + 1, d, left - k, a, out);
            a.pop();
        }
    }
    let mut out = Vec::new();
    rec(0, d, degree, &mut Vec::new(), &mut out);
    out
}
impl DiffPolynomialRegressor {
    fn basis_into(&self, x: &[f64], z: &mut [f64], p: &mut [f64], der: &mut [f64]) {
        let d = self.mean.len();
        assert_eq!(x.len(), d, "regressor state dimension mismatch");
        assert_eq!(z.len(), d);
        assert_eq!(p.len(), self.exponents.len());
        assert_eq!(der.len(), d * self.exponents.len());
        for (i, (&v, zi)) in x.iter().zip(z.iter_mut()).enumerate() {
            *zi = (v - self.mean[i]) / self.std[i];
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
        let mean = (0..d)
            .map(|j| states.iter().map(|x| x[j]).sum::<f64>() / m as f64)
            .collect::<Vec<_>>();
        let std = (0..d)
            .map(|j| {
                (states.iter().map(|x| (x[j] - mean[j]).powi(2)).sum::<f64>() / m as f64)
                    .sqrt()
                    .max(1e-12)
            })
            .collect::<Vec<_>>();
        let exponents = enumerate(d, degree);
        let k = exponents.len();
        let tmp = Self {
            mean: mean.clone(),
            std: std.clone(),
            exponents: exponents.clone(),
            coefficients: vec![0.; k],
        };
        let mut lhs = DMatrix::zeros(k, k);
        let mut rhs = DVector::zeros(k);
        let y2 = payoffs.iter().map(|x| x * x).sum::<f64>() / m as f64;
        let lam: Vec<f64> = (0..d)
            .map(|q| {
                let z2 = diffs
                    .iter()
                    .map(|row| row[q] * std[q])
                    .map(|v| v * v)
                    .sum::<f64>()
                    / m as f64;
                diff_weight * y2 / z2.max(1e-12)
            })
            .collect();
        let mut z = vec![0.0; d];
        let mut p = vec![0.0; k];
        let mut der = vec![0.0; d * k];
        for s in 0..m {
            tmp.basis_into(&states[s], &mut z, &mut p, &mut der);
            for i in 0..k {
                rhs[i] += p[i] * payoffs[s];
                for j in 0..k {
                    lhs[(i, j)] += p[i] * p[j];
                }
            }
            if diff_weight > 0. {
                for q in 0..d {
                    let z = diffs[s][q] * std[q];
                    let lam = lam[q];
                    for i in 0..k {
                        let der_i = der[q * k + i];
                        rhs[i] += lam * der_i * z;
                        for j in 0..k {
                            lhs[(i, j)] += lam * der_i * der[q * k + j];
                        }
                    }
                }
            }
        }
        for i in 0..k {
            lhs[(i, i)] += ridge * m as f64;
        }
        let coefficients = lhs
            .svd(true, true)
            .solve(&rhs, 1e-12)
            .ok()
            .map(|sol| sol.iter().copied().collect())
            .unwrap_or_else(|| vec![0.0; k]);
        Self {
            mean,
            std,
            exponents,
            coefficients,
        }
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
            .map(|(&xi, (&mean_i, &std_i))| (xi - mean_i) / std_i)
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
    let mut mills = Vec::with_capacity(n);
    for &score in s.selection_z_scores.iter().take(n) {
        mills.push(score.norm_pdf() / score.norm_cdf().max_val(T::from_f64(1e-12)));
    }
    let nf = T::from_f64(n.max(1) as f64);
    let (mut sx, mut sy, mut sxx, mut sxy) = (T::zero(), T::zero(), T::zero(), T::zero());
    for (&x, &y) in s
        .factor_exposures_x
        .iter()
        .zip(s.observed_returns_y.iter())
        .take(n)
    {
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let den = (nf * sxx - sx * sx).abs().max_val(T::from_f64(1e-12));
    let beta = (nf * sxy - sx * sy) / den;
    let alpha = (sy - beta * sx) / nf;
    let mut sl = T::zero();
    for value in mills.iter().take(n) {
        sl += *value;
    }
    let mx = sx / nf;
    let my = sy / nf;
    let ml = sl / nf;
    let (mut cxx, mut cll, mut cxl, mut cxy, mut cyl) =
        (T::zero(), T::zero(), T::zero(), T::zero(), T::zero());
    for i in 0..n {
        let dx = s.factor_exposures_x[i] - mx;
        let dy = s.observed_returns_y[i] - my;
        let dl = mills[i] - ml;
        cxx += dx * dx;
        cll += dl * dl;
        cxl += dx * dl;
        cxy += dx * dy;
        cyl += dl * dy;
    }
    let det = (cxx * cll - cxl * cxl).abs().max_val(T::from_f64(1e-12));
    let cbeta = (cxy * cll - cyl * cxl) / det;
    let clambda = (cyl * cxx - cxy * cxl) / det;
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

fn evaluate_greene_wooldridge_heckman_survivorship_and_gmm_solve3<T: Real>(
    mut a: [[T; 4]; 3],
) -> [T; 3] {
    for col in 0..3 {
        let piv = if a[col][col] >= T::zero() {
            a[col][col].max_val(T::from_f64(1e-10))
        } else {
            a[col][col].min_val(T::from_f64(-1e-10))
        };
        for value in a[col][col..].iter_mut() {
            *value /= piv;
        }
        let pivot_row = a[col];
        for (k, row) in a.iter_mut().enumerate() {
            if k != col {
                let f = row[col];
                for (value, pivot_value) in row[col..].iter_mut().zip(pivot_row[col..].iter()) {
                    *value -= f * *pivot_value;
                }
            }
        }
    }
    [a[0][3], a[1][3], a[2][3]]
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
pub fn solve_hastie_tibshirani_elastic_net_and_gcv<T: Real>(
    s: &HastieTibshiraniElasticNetGcvSpec<T>,
) -> HastieTibshiraniElasticNetGcvReport<T> {
    let n = s.design_matrix_x.len().min(s.response_y.len());
    let mut gram = [[T::zero(); 4]; 3];
    for (i, row) in gram.iter_mut().enumerate() {
        row[3] = T::zero();
        for (j, cell) in row.iter_mut().take(3).enumerate() {
            for (x, _) in s.design_matrix_x.iter().zip(s.response_y.iter()).take(n) {
                *cell += x[i] * x[j];
            }
        }
        for (x, &response) in s.design_matrix_x.iter().zip(s.response_y.iter()).take(n) {
            row[3] += x[i] * response;
        }
    }
    let ols = evaluate_greene_wooldridge_heckman_survivorship_and_gmm_solve3(gram);
    let eps2 = s.smoothing_eps * s.smoothing_eps;
    let mut rg = gram;
    for (i, row) in rg.iter_mut().enumerate() {
        row[i] += s.l2_penalty_lambda2;
    }
    let ridge = evaluate_greene_wooldridge_heckman_survivorship_and_gmm_solve3(rg);
    let mut en = ridge;
    for _ in 0..8 {
        let mut eng = rg;
        for j in 0..3 {
            let smooth = (en[j] * en[j] + eps2).sqrt();
            eng[j][j] += s.l1_penalty_lambda1 / smooth.max_val(T::from_f64(1e-12));
        }
        en = evaluate_greene_wooldridge_heckman_survivorship_and_gmm_solve3(eng);
    }
    let mut mse = T::zero();
    for k in 0..n {
        let pred = en[0] * s.design_matrix_x[k][0]
            + en[1] * s.design_matrix_x[k][1]
            + en[2] * s.design_matrix_x[k][2];
        let e = s.response_y[k] - pred;
        mse += e * e;
    }
    mse /= T::from_f64(n.max(1) as f64);
    let mut smooth_en = [T::zero(); 3];
    for j in 0..3 {
        smooth_en[j] = (en[j] * en[j] + eps2).sqrt();
    }
    let mut df = T::zero();
    for j in 0..3 {
        let pen =
            s.l2_penalty_lambda2 + s.l1_penalty_lambda1 / smooth_en[j].max_val(T::from_f64(1e-12));
        df += gram[j][j] / (gram[j][j] + pen).max_val(T::from_f64(1e-12));
    }
    df = df.min_val(T::from_f64(3.0));
    let gcv = mse / (T::one() - df / T::from_f64(n.max(1) as f64)).powf(2.0);
    let l1_en = smooth_en[0] + smooth_en[1] + smooth_en[2];
    let l1_ols = (ols[0] * ols[0] + eps2).sqrt()
        + (ols[1] * ols[1] + eps2).sqrt()
        + (ols[2] * ols[2] + eps2).sqrt();
    let shrink = (l1_en / l1_ols.max_val(T::from_f64(1e-12))).min_val(T::one());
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

fn evaluate_hastie_kernel_ridge_and_exact_loocv_solve_4x4<T: Real>(
    mut a: [[T; 4]; 4],
    mut b: [T; 4],
) -> [T; 4] {
    for k in 0..4 {
        let piv = a[k][k];
        for value in a[k][k..].iter_mut() {
            *value /= piv;
        }
        b[k] /= piv;
        let pivot_row = a[k];
        let pivot_b = b[k];
        for (i, row) in a.iter_mut().enumerate() {
            if i != k {
                let f = row[k];
                for (value, pivot_value) in row[k..].iter_mut().zip(pivot_row[k..].iter()) {
                    *value -= f * *pivot_value;
                }
                b[i] -= f * pivot_b;
            }
        }
    }
    b
}

fn evaluate_hastie_kernel_ridge_and_exact_loocv_solve_3x3<T: Real>(
    mut a: [[T; 3]; 3],
    mut b: [T; 3],
) -> [T; 3] {
    for k in 0..3 {
        let piv = a[k][k];
        for value in a[k][k..].iter_mut() {
            *value /= piv;
        }
        b[k] /= piv;
        let pivot_row = a[k];
        let pivot_b = b[k];
        for (i, row) in a.iter_mut().enumerate() {
            if i != k {
                let f = row[k];
                for (value, pivot_value) in row[k..].iter_mut().zip(pivot_row[k..].iter()) {
                    *value -= f * *pivot_value;
                }
                b[i] -= f * pivot_b;
            }
        }
    }
    b
}

pub fn evaluate_hastie_kernel_ridge_and_exact_loocv<T: Real>(
    s: &HastieKernelRidgeLoocvSpec<T>,
) -> HastieKernelRidgeLoocvReport<T> {
    let mut k_mat = [[T::zero(); 4]; 4];
    let mut a_mat = [[T::zero(); 4]; 4];
    let two_l2 = T::from_f64(2.0) * s.rbf_bandwidth_ell * s.rbf_bandwidth_ell;
    for i in 0..4 {
        k_mat[i][i] = T::one();
        a_mat[i][i] = T::one() + s.ridge_penalty_lambda;
        for j in (i + 1)..4 {
            let d = s.feature_x[i] - s.feature_x[j];
            let kernel = (-d * d / two_l2).exp();
            k_mat[i][j] = kernel;
            k_mat[j][i] = kernel;
            a_mat[i][j] = kernel;
            a_mat[j][i] = kernel;
        }
    }
    let alpha = evaluate_hastie_kernel_ridge_and_exact_loocv_solve_4x4(a_mat, s.target_y);
    let mut fit = [T::zero(); 4];
    let mut lev = [T::zero(); 4];
    let mut df = T::zero();
    for i in 0..4 {
        let mut yi = T::zero();
        for j in 0..4 {
            yi += k_mat[i][j] * alpha[j];
        }
        fit[i] = yi;
        let mut ei = [T::zero(); 4];
        ei[i] = T::one();
        let col = evaluate_hastie_kernel_ridge_and_exact_loocv_solve_4x4(a_mat, ei);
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
    for i in 0..4 {
        let res = s.target_y[i] - fit[i];
        in_mse += res * res;
        let e_short = res / (T::one() - lev[i]);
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
        let sub_alpha = evaluate_hastie_kernel_ridge_and_exact_loocv_solve_3x3(sub_a, sub_y);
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
    let gcv_denom = T::one() - df / four;
    let gcv = in_mse / (gcv_denom * gcv_denom);
    HastieKernelRidgeLoocvReport {
        dual_weights_alpha: alpha,
        fitted_values: fit,
        hat_matrix_leverages: lev,
        effective_degrees_of_freedom: df,
        in_sample_mse: in_mse,
        loocv_shortcut_mse: loocv_short,
        loocv_bruteforce_mse: loocv_brute,
        loocv_shortcut_identity_error: (id_err_sq + T::from_f64(1e-30)).sqrt(),
        gcv_score: gcv,
    }
}

#[inline]
fn evaluate_hastie_zou_elastic_net_and_grouping_smax<T: Real>(a: T, b: T) -> T {
    let d = a - b;
    T::from_f64(0.5) * (a + b + (d * d + T::from_f64(1e-16)).sqrt())
}

#[inline]
fn evaluate_hastie_zou_elastic_net_and_grouping_sabs<T: Real>(z: T) -> T {
    (z * z + T::from_f64(1e-16)).sqrt()
}

#[inline]
fn evaluate_hastie_zou_elastic_net_and_grouping_soft_thresh<T: Real>(r: T, lam1: T) -> T {
    let mag = evaluate_hastie_zou_elastic_net_and_grouping_sabs(r);
    r * evaluate_hastie_zou_elastic_net_and_grouping_smax(mag - lam1, T::zero()) / mag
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

pub fn evaluate_hastie_zou_elastic_net_and_grouping<T: Real>(
    spec: &HastieZouElasticNetGroupingSpec<T>,
) -> HastieZouElasticNetGroupingReport<T> {
    let rho = spec.collinear_rho01;
    let c = &spec.feature_target_corrs;
    let l1 = spec.lasso_penalty_lambda1.max_val(T::zero());
    let l2 = spec.ridge_penalty_lambda2.max_val(T::from_f64(1e-6));
    let denom = T::one() + l2;

    let mut b = [T::zero(); 3];
    for _ in 0..24 {
        let r0 = c[0] - rho * b[1];
        b[0] = evaluate_hastie_zou_elastic_net_and_grouping_soft_thresh(r0, l1) / denom;
        let r1 = c[1] - rho * b[0];
        b[1] = evaluate_hastie_zou_elastic_net_and_grouping_soft_thresh(r1, l1) / denom;
        let r2 = c[2];
        b[2] = evaluate_hastie_zou_elastic_net_and_grouping_soft_thresh(r2, l1) / denom;
    }

    let b0_next =
        evaluate_hastie_zou_elastic_net_and_grouping_soft_thresh(c[0] - rho * b[1], l1) / denom;
    let b1_next =
        evaluate_hastie_zou_elastic_net_and_grouping_soft_thresh(c[1] - rho * b[0], l1) / denom;
    let b2_next = evaluate_hastie_zou_elastic_net_and_grouping_soft_thresh(c[2], l1) / denom;
    let fp_err = evaluate_hastie_zou_elastic_net_and_grouping_sabs(b0_next - b[0])
        + evaluate_hastie_zou_elastic_net_and_grouping_sabs(b1_next - b[1])
        + evaluate_hastie_zou_elastic_net_and_grouping_sabs(b2_next - b[2]);

    let det01 = denom * denom - rho * rho;
    let ridge_b = [
        (denom * c[0] - rho * c[1]) / det01,
        (denom * c[1] - rho * c[0]) / det01,
        c[2] / denom,
    ];

    let sabs_b0 = evaluate_hastie_zou_elastic_net_and_grouping_sabs(b[0]);
    let sabs_b1 = evaluate_hastie_zou_elastic_net_and_grouping_sabs(b[1]);
    let gap = evaluate_hastie_zou_elastic_net_and_grouping_sabs(b[0] - b[1]);
    let upper = (evaluate_hastie_zou_elastic_net_and_grouping_sabs(c[0] - c[1])
        + (T::one() - rho) * (sabs_b0 + sabs_b1))
        / l2;
    let slack = upper - gap;

    let l2_norm2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    let quad = l2_norm2 + T::from_f64(2.0) * rho * b[0] * b[1];
    let lin = c[0] * b[0] + c[1] * b[1] + c[2] * b[2];
    let l1_norm = sabs_b0 + sabs_b1 + evaluate_hastie_zou_elastic_net_and_grouping_sabs(b[2]);
    let obj = T::from_f64(0.5) * (T::one() - T::from_f64(2.0) * lin + quad)
        + l1 * l1_norm
        + T::from_f64(0.5) * l2 * l2_norm2;

    HastieZouElasticNetGroupingReport {
        elastic_net_betas: b,
        pure_ridge_betas: ridge_b,
        collinear_pair_beta_gap: gap,
        zou_hastie_grouping_upper_bound: upper,
        grouping_theorem_bound_slack: slack,
        elastic_net_objective_value: obj,
        coordinate_fixed_point_error: fp_err,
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

pub fn evaluate_hastie_james_stein_empirical_bayes_sure<T: Real>(
    spec: &HastieJamesSteinSureSpec<T>,
) -> HastieJamesSteinSureReport<T> {
    let p = T::from_f64(4.0);
    let p_minus_2 = T::from_f64(2.0);
    let sig2 = spec.noise_variance_sigma2.max_val(T::from_f64(1e-8));

    let mut sq_norm = T::zero();
    for i in 0..4 {
        let diff = spec.sample_means_y[i] - spec.grand_prior_target_mu0;
        sq_norm += diff * diff;
    }
    let denom = sq_norm.max_val(T::from_f64(1e-8));

    // James-Stein shrinkage factor B = (p - 2) * sigma^2 / ||y - mu_0||^2
    let b_raw = (p_minus_2 * sig2) / denom;
    // Positive-part James-Stein multiplier (1 - B)_+:
    let mult = (T::one() - b_raw).max_val(T::zero());
    let mut theta_js = [T::zero(); 4];
    for i in 0..4 {
        theta_js[i] = spec.grand_prior_target_mu0
            + mult * (spec.sample_means_y[i] - spec.grand_prior_target_mu0);
    }

    // Stein's Unbiased Risk Estimate (SURE) for p = 4 >= 3:
    // SURE = p * sigma^2 - (p - 2)^2 * sigma^4 / ||y - mu_0||^2
    let mle_risk = p * sig2;
    let sure_risk = (mle_risk - (p_minus_2 * p_minus_2 * sig2 * sig2) / denom).max_val(T::zero());
    let risk_red_pct = ((mle_risk - sure_risk) / mle_risk) * T::from_f64(100.0);

    // Effective degrees of freedom df(lambda) = sum_{j=1}^p d_j^2 / (d_j^2 + lambda)
    let lam = spec.ridge_penalty_lambda.max_val(T::zero());
    let mut df = T::zero();
    for &sv in &spec.singular_values_squared {
        let d2 = sv.max_val(T::from_f64(1e-8));
        df += d2 / (d2 + lam);
    }

    HastieJamesSteinSureReport {
        james_stein_shrinkage_factor_b: b_raw,
        shrunk_estimates_theta_js: theta_js,
        mle_expected_risk: mle_risk,
        stein_unbiased_risk_estimate_sure: sure_risk,
        sure_risk_reduction_pct: risk_red_pct,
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
    let d0 = spec.pc_eigenvalues_d2[0].max_val(T::from_f64(1e-4));
    let d1 = spec.pc_eigenvalues_d2[1].max_val(T::from_f64(1e-4));
    let d2 = spec.pc_eigenvalues_d2[2].max_val(T::from_f64(1e-4));
    let d = [d0, d1, d2];
    let u = spec.ols_pc_projections_u;
    let lam = spec.ridge_penalty_lambda.max_val(T::from_f64(1e-4));

    // In the principal-component basis of X^T X = diag(d_j^2), X^T y has coordinates c_j = d_j^2 u_j.
    // First PLS direction (Helland 1988; HTF Eq. 3.64) has shrinkage factors:
    // f_j^{(1)} = (sum_k d_k^2 c_k^2 / sum_k d_k^4 c_k^2) * d_j^2
    let mut num = T::zero();
    let mut den = T::zero();
    let mut c_sq = [T::zero(); 3];
    for j in 0..3 {
        let cj = d[j] * u[j];
        c_sq[j] = cj * cj;
        num += c_sq[j];
        den += d[j] * c_sq[j];
    }
    let scale = num / den.max_val(T::from_f64(1e-8));
    let pls_f = [scale * d[0], scale * d[1], scale * d[2]];
    let ridge_f = [
        d[0] / (d[0] + lam),
        d[1] / (d[1] + lam),
        d[2] / (d[2] + lam),
    ];

    let w_sum = (c_sq[0] + c_sq[1] + c_sq[2]).max_val(T::from_f64(1e-8));
    let pls_w = [c_sq[0] / w_sum, c_sq[1] / w_sum, c_sq[2] / w_sum];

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
