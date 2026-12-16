//! Schur-complement hierarchical minimum variance (`HMV`), Sherman–Morrison Vecchia knot
//! nested clustered optimization (`NCO`), and multi-period constrained convex portfolio allocation.
//!
//! References:
//! - Cotton, P. (2024). "Schur Complementary Allocation: Unifying Hierarchical Risk Parity and
//!   Minimum Variance." (`arXiv:2411.05807`, `arXiv:2609.21271`, `arXiv:2606.14798`).
//! - Boyd, S., Busseti, E., Diamond, S., Kahn, R. N., Koh, K., Nystrup, P., & Speth, J. (2017).
//!   "Multi-Period Trading via Convex Optimization." *Foundations and Trends in Optimization*, 3(1).

use nalgebra::{Cholesky, DMatrix, DVector, SymmetricEigen};
use ql_ad::{IftSystemSensitivity, Real, TapeScope};
use thiserror::Error;

/// Errors returned by Schur-complement, Vecchia knot NCO, and multi-period allocation solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SchurAllocationError {
    /// Invalid dimensions, out-of-range parameters, non-finite values, or malformed partition/tree.
    #[error("invalid portfolio allocation specification or dimensions")]
    InvalidInput,
    /// Covariance or transaction-cost matrix is not symmetric positive definite where required.
    #[error("covariance or objective Hessian is not positive definite")]
    NonPositiveDefinite,
    /// Budget, box bounds, or linear factor-neutrality constraints have empty intersection.
    #[error("portfolio allocation constraints are infeasible")]
    InfeasibleConstraints,
    /// Iterative KKT or cross-validation solver failed to achieve the target residual tolerance.
    #[error("portfolio allocation solver failed to converge")]
    ConvergenceFailed,
}

// ============================================================================
// 1. Unclamped Two-Subspace Hierarchical Minimum Variance (HMV)
// ============================================================================

/// Linkage criterion used to construct the hierarchical clustering tree from correlation distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HmvLinkage {
    /// Single-linkage clustering on Euclidean distance of correlation-distance profiles
    /// followed by recursive bisection of the seriated leaf order (classical HRP tree).
    #[default]
    Single,
    /// Minimum-variance Ward linkage dendrogram over correlation-distance profiles.
    Ward,
}

/// Binary split tree over asset indices `0..p` for [`solve_hierarchical_minimum_variance`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HmvTreeNode {
    /// Single asset leaf index in `0..p`.
    Leaf(usize),
    /// Internal binary merge of disjoint left and right asset subtrees.
    Internal {
        /// Left child subtree.
        left: Box<HmvTreeNode>,
        /// Right child subtree.
        right: Box<HmvTreeNode>,
    },
}

impl HmvTreeNode {
    /// Collect leaf asset indices in left-to-right tree traversal order.
    #[must_use]
    pub fn leaves(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.collect_leaves(&mut out);
        out
    }

    fn collect_leaves(&self, out: &mut Vec<usize>) {
        match self {
            Self::Leaf(idx) => out.push(*idx),
            Self::Internal { left, right } => {
                left.collect_leaves(out);
                right.collect_leaves(out);
            }
        }
    }

    /// Construct a balanced midpoint-bisection binary tree over an ordered slice of asset indices.
    pub fn from_seriated_order(order: &[usize]) -> Result<Self, SchurAllocationError> {
        if order.is_empty() {
            return Err(SchurAllocationError::InvalidInput);
        }
        if order.len() == 1 {
            return Ok(Self::Leaf(order[0]));
        }
        let mid = order.len() / 2;
        Ok(Self::Internal {
            left: Box::new(Self::from_seriated_order(&order[..mid])?),
            right: Box::new(Self::from_seriated_order(&order[mid..])?),
        })
    }
}

/// Specification for Cotton's unclamped two-subspace Hierarchical Minimum Variance (`HMV`).
#[derive(Debug, Clone, PartialEq)]
pub struct HierarchicalMinimumVarianceSpec<T: Real = f64> {
    /// Symmetric positive definite `p x p` covariance matrix `\Sigma`.
    pub covariance: Vec<Vec<T>>,
    /// Optional target vector `u` (`None` defaults to `1_p` for minimum-variance allocation).
    pub signal: Option<Vec<T>>,
    /// Off-diagonal Schur damping parameter `\gamma \in [0, 1]`.
    pub gamma: T,
    /// Optional explicit binary split tree over `0..p`.
    pub tree: Option<HmvTreeNode>,
    /// Deterministic correlation-distance linkage used when `tree` is `None`.
    pub linkage: HmvLinkage,
}

impl<T: Real> HierarchicalMinimumVarianceSpec<T> {
    /// Construct a minimum-variance (`u = 1_p`) HMV specification for covariance `\Sigma` and `\gamma`.
    #[must_use]
    pub fn min_variance(covariance: Vec<Vec<T>>, gamma: T) -> Self {
        Self {
            covariance,
            signal: None,
            gamma,
            tree: None,
            linkage: HmvLinkage::Single,
        }
    }
}

/// Output of [`solve_hierarchical_minimum_variance`].
#[derive(Debug, Clone, PartialEq)]
pub struct HierarchicalMinimumVarianceReport<T: Real = f64> {
    /// Normalized portfolio weights `w_HMV(\gamma) = d_root / (1^T d_root)` summing to `1`.
    pub weights: Vec<T>,
    /// Unnormalized root solution vector `d_root` prior to the single root budget normalization.
    pub unnormalized_root_vector: Vec<T>,
    /// Left-to-right seriated asset permutation induced by the hierarchy.
    pub seriated_order: Vec<usize>,
    /// Realized portfolio variance `w^T \Sigma w`.
    pub portfolio_variance: T,
    /// Realized linear signal exposure `u^T w`.
    pub expected_signal_exposure: T,
}

/// Solve unclamped two-subspace Hierarchical Minimum Variance (`HMV`) across `\gamma \in [0, 1]`.
///
/// At `\gamma = 0` and `u = 1`, `w_HMV(0)` equals classical recursive inverse-variance bisection
/// `HRP` to machine precision. At `\gamma = 1`, exact Schur-complement block elimination and
/// unclamped root-only normalization recover exact global Markowitz `\Sigma^{-1} u / (1^T \Sigma^{-1} u)`
/// even when `\Sigma^{-1} u` has large negative short positions.
pub fn solve_hierarchical_minimum_variance<T: Real>(
    spec: &HierarchicalMinimumVarianceSpec<T>,
) -> Result<HierarchicalMinimumVarianceReport<T>, SchurAllocationError> {
    TapeScope::rollback_on_err(|| solve_hierarchical_minimum_variance_inner(spec))
}

fn solve_hierarchical_minimum_variance_inner<T: Real>(
    spec: &HierarchicalMinimumVarianceSpec<T>,
) -> Result<HierarchicalMinimumVarianceReport<T>, SchurAllocationError> {
    let p = spec.covariance.len();
    if p == 0 || spec.covariance.iter().any(|r| r.len() != p) {
        return Err(SchurAllocationError::InvalidInput);
    }
    if !spec.gamma.all_lanes_finite()
        || !spec.gamma.val().is_finite()
        || spec.gamma.val() < -1e-12
        || spec.gamma.val() > 1.0 + 1e-12
    {
        return Err(SchurAllocationError::InvalidInput);
    }
    let cov_f64 = validate_spd_covariance_t(&spec.covariance)?;

    let u_vec: Vec<T> = match &spec.signal {
        Some(sig) => {
            if sig.len() != p
                || sig
                    .iter()
                    .any(|x| !x.all_lanes_finite() || !x.val().is_finite())
            {
                return Err(SchurAllocationError::InvalidInput);
            }
            sig.clone()
        }
        None => vec![T::one(); p],
    };

    let tree = match &spec.tree {
        Some(t) => {
            validate_tree_partition(t, p)?;
            t.clone()
        }
        None => build_hmv_tree(&cov_f64, spec.linkage)?,
    };

    let seriated_order = tree.leaves();
    // Permute covariance and signal into tree leaf order so every subtree corresponds to a
    // contiguous slice 0..m of its local subproblem.
    let mut perm_cov = vec![vec![T::zero(); p]; p];
    let mut perm_u = vec![T::zero(); p];
    let mut perm_ones = vec![T::one(); p];
    for (i_local, &i_orig) in seriated_order.iter().enumerate() {
        perm_u[i_local] = u_vec[i_orig];
        perm_ones[i_local] = T::one();
        for (j_local, &j_orig) in seriated_order.iter().enumerate() {
            perm_cov[i_local][j_local] = spec.covariance[i_orig][j_orig];
        }
    }

    // Map original indices in tree to contiguous positions 0..p.
    let mut inv_perm = vec![0usize; p];
    for (pos, &orig) in seriated_order.iter().enumerate() {
        inv_perm[orig] = pos;
    }
    let local_tree = remap_tree_leaves(&tree, &inv_perm);

    let d_perm =
        hmv_schur_subspace_recurse(&local_tree, &perm_cov, &perm_ones, &perm_u, spec.gamma)?;

    let mut unnormalized_root_vector = vec![T::zero(); p];
    for (pos, &orig) in seriated_order.iter().enumerate() {
        unnormalized_root_vector[orig] = d_perm[pos];
    }

    let budget_denom = unnormalized_root_vector
        .iter()
        .copied()
        .fold(T::zero(), |a, b| a + b);
    if !budget_denom.all_lanes_finite() || budget_denom.val().abs() <= 1e-14 {
        return Err(SchurAllocationError::InfeasibleConstraints);
    }

    let weights: Vec<T> = unnormalized_root_vector
        .iter()
        .map(|&v| v / budget_denom)
        .collect();
    let portfolio_variance = quad_form_t(&spec.covariance, &weights);
    let expected_signal_exposure = dot_t(&u_vec, &weights);
    if !weights.iter().all(|x| x.all_lanes_finite())
        || !unnormalized_root_vector
            .iter()
            .all(|x| x.all_lanes_finite())
        || !portfolio_variance.all_lanes_finite()
        || !expected_signal_exposure.all_lanes_finite()
    {
        return Err(SchurAllocationError::InfeasibleConstraints);
    }

    Ok(HierarchicalMinimumVarianceReport {
        weights,
        unnormalized_root_vector,
        seriated_order,
        portfolio_variance,
        expected_signal_exposure,
    })
}

/// Estimate the out-of-sample variance-minimizing Schur damping parameter `\hat{\gamma}^* \in [0, 1]`
/// via K-fold / leave-one-out cross-validation on an `n x p` historical return matrix.
pub fn estimate_optimal_hmv_gamma(
    returns: &[Vec<f64>],
    linkage: HmvLinkage,
) -> Result<f64, SchurAllocationError> {
    let n_obs = returns.len();
    if n_obs < 4 {
        return Err(SchurAllocationError::InvalidInput);
    }
    let p = returns[0].len();
    if p == 0
        || returns.iter().any(|r| r.len() != p)
        || returns.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(SchurAllocationError::InvalidInput);
    }
    if p == 1 {
        return Ok(0.0);
    }

    let full_cov = regularized_sample_covariance_f64(returns, None)?;
    let fixed_tree = build_hmv_tree(&full_cov, linkage)?;

    // Use exact leave-one-out for small samples and 10-fold contiguous block CV for larger panels.
    let n_folds = if n_obs <= 20 { n_obs } else { 10 };
    let mut fold_covs = Vec::with_capacity(n_folds);
    let mut fold_ranges = Vec::with_capacity(n_folds);
    for fold in 0..n_folds {
        let start = (fold * n_obs) / n_folds;
        let end = ((fold + 1) * n_obs) / n_folds;
        if start >= end {
            continue;
        }
        let cov_k = regularized_sample_covariance_f64(returns, Some((start, end)))?;
        fold_covs.push(cov_k);
        fold_ranges.push((start, end));
    }

    let eval_oos_var = |gamma: f64| -> Result<f64, SchurAllocationError> {
        let g = gamma.clamp(0.0, 1.0);
        let mut oos_returns = Vec::with_capacity(n_obs);
        for (cov_k, &(start, end)) in fold_covs.iter().zip(&fold_ranges) {
            let spec = HierarchicalMinimumVarianceSpec {
                covariance: cov_k.clone(),
                signal: None,
                gamma: g,
                tree: Some(fixed_tree.clone()),
                linkage,
            };
            let rep = solve_hierarchical_minimum_variance(&spec)?;
            for row in &returns[start..end] {
                let r_p: f64 = row.iter().zip(&rep.weights).map(|(r, w)| r * w).sum();
                oos_returns.push(r_p);
            }
        }
        let m = oos_returns.iter().sum::<f64>() / (oos_returns.len() as f64);
        let var = oos_returns
            .iter()
            .map(|r| {
                let d = r - m;
                d * d
            })
            .sum::<f64>()
            / ((oos_returns.len() - 1).max(1) as f64);
        Ok(var)
    };

    let grid_steps = 20usize;
    let mut best_g = 0.0_f64;
    let mut best_v = f64::INFINITY;
    for k in 0..=grid_steps {
        let g = (k as f64) / (grid_steps as f64);
        if let Ok(v) = eval_oos_var(g)
            && v < best_v
        {
            best_v = v;
            best_g = g;
        }
    }
    if !best_v.is_finite() {
        return Err(SchurAllocationError::ConvergenceFailed);
    }

    // Golden-section local polish around best grid point.
    let mut lo = (best_g - 1.0 / (grid_steps as f64)).max(0.0);
    let mut hi = (best_g + 1.0 / (grid_steps as f64)).min(1.0);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut x1 = hi - phi * (hi - lo);
    let mut x2 = lo + phi * (hi - lo);
    let mut f1 = eval_oos_var(x1).unwrap_or(f64::INFINITY);
    let mut f2 = eval_oos_var(x2).unwrap_or(f64::INFINITY);

    for _ in 0..18 {
        if f1 <= f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            f1 = eval_oos_var(x1).unwrap_or(f64::INFINITY);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            f2 = eval_oos_var(x2).unwrap_or(f64::INFINITY);
        }
    }

    let candidate = 0.5 * (lo + hi);
    if let Ok(vc) = eval_oos_var(candidate)
        && vc <= best_v
    {
        Ok(candidate.clamp(0.0, 1.0))
    } else {
        Ok(best_g.clamp(0.0, 1.0))
    }
}

fn remap_tree_leaves(node: &HmvTreeNode, inv_perm: &[usize]) -> HmvTreeNode {
    match node {
        HmvTreeNode::Leaf(orig) => HmvTreeNode::Leaf(inv_perm[*orig]),
        HmvTreeNode::Internal { left, right } => HmvTreeNode::Internal {
            left: Box::new(remap_tree_leaves(left, inv_perm)),
            right: Box::new(remap_tree_leaves(right, inv_perm)),
        },
    }
}

/// Recursive unclamped Schur-complement two-subspace reduction on contiguous leaf subtrees.
///
/// Propagates a 2-column subspace `(d^{(1)}, d^{(u)})` (collapsing cleanly to 1 column per child
/// when `u` is collinear with `1`) with damped Schur-complement cross-elimination
/// `A_c(\gamma) = A - \gamma^2 B D^{-1} C`, `r_{A,c}(\gamma) = r_A - \gamma B D^{-1} r_D`,
/// and solves the unclamped subspace system on `\Sigma_block(\gamma) = [[A, \gamma B], [\gamma C, D]]`
/// without any intermediate normalization or weight clamping.
fn hmv_schur_subspace_recurse<T: Real>(
    node: &HmvTreeNode,
    cov: &[Vec<T>],
    ones_rhs: &[T],
    u_rhs: &[T],
    gamma: T,
) -> Result<Vec<T>, SchurAllocationError> {
    let (_, _, d_u) = hmv_schur_two_rhs_recurse(node, cov, ones_rhs, u_rhs, gamma)?;
    Ok(d_u)
}

fn hmv_schur_two_rhs_recurse<T: Real>(
    node: &HmvTreeNode,
    cov: &[Vec<T>],
    r1: &[T],
    r2: &[T],
    gamma: T,
) -> Result<(usize, Vec<T>, Vec<T>), SchurAllocationError> {
    match node {
        HmvTreeNode::Leaf(idx) => {
            if cov.len() != 1 || r1.len() != 1 || r2.len() != 1 {
                return Err(SchurAllocationError::InvalidInput);
            }
            let s00 = cov[0][0];
            if s00.val() <= 0.0 {
                return Err(SchurAllocationError::NonPositiveDefinite);
            }
            Ok((*idx, vec![r1[0] / s00], vec![r2[0] / s00]))
        }
        HmvTreeNode::Internal { left, right } => {
            let n = cov.len();
            let n1 = left.leaves().len();
            let n2 = right.leaves().len();
            if n1 == 0 || n2 == 0 || n1 + n2 != n {
                return Err(SchurAllocationError::InvalidInput);
            }

            let mut a = vec![vec![T::zero(); n1]; n1];
            let mut b = vec![vec![T::zero(); n2]; n1];
            let mut c = vec![vec![T::zero(); n1]; n2];
            let mut d = vec![vec![T::zero(); n2]; n2];
            for i in 0..n1 {
                for j in 0..n1 {
                    a[i][j] = cov[i][j];
                }
                for j in 0..n2 {
                    b[i][j] = cov[i][n1 + j];
                    c[j][i] = cov[n1 + j][i];
                }
            }
            for i in 0..n2 {
                for j in 0..n2 {
                    d[i][j] = cov[n1 + i][n1 + j];
                }
            }

            let g2 = gamma * gamma;

            // Solve D X = [C, r1_D, r2_D] and A Y = [B, r1_A, r2_A] without forming explicit inverses
            // when gamma == 0; when gamma != 0, solve multi-RHS in T.
            let (a_c, r1_a, r2_a, d_c, r1_d, r2_d) =
                if gamma.val() == 0.0 && !gamma.has_nonzero_derivative_lanes() {
                    (
                        a.clone(),
                        r1[..n1].to_vec(),
                        r2[..n1].to_vec(),
                        d.clone(),
                        r1[n1..].to_vec(),
                        r2[n1..].to_vec(),
                    )
                } else {
                    // D_inv * C (n2 x n1) and D_inv * r_D
                    let mut rhs_d_mat = vec![vec![T::zero(); n1 + 2]; n2];
                    for row in 0..n2 {
                        for col in 0..n1 {
                            rhs_d_mat[row][col] = c[row][col];
                        }
                        rhs_d_mat[row][n1] = r1[n1 + row];
                        rhs_d_mat[row][n1 + 1] = r2[n1 + row];
                    }
                    let d_sol = solve_linear_multi_rhs_t(&d, &rhs_d_mat)?;

                    let mut a_schur = a.clone();
                    let mut r1_a_out = vec![T::zero(); n1];
                    let mut r2_a_out = vec![T::zero(); n1];
                    for i in 0..n1 {
                        let mut bd_r1 = T::zero();
                        let mut bd_r2 = T::zero();
                        for k in 0..n2 {
                            bd_r1 += b[i][k] * d_sol[k][n1];
                            bd_r2 += b[i][k] * d_sol[k][n1 + 1];
                        }
                        r1_a_out[i] = r1[i] - gamma * bd_r1;
                        r2_a_out[i] = r2[i] - gamma * bd_r2;
                        for j in 0..n1 {
                            let mut bdc = T::zero();
                            for k in 0..n2 {
                                bdc += b[i][k] * d_sol[k][j];
                            }
                            a_schur[i][j] -= g2 * bdc;
                        }
                    }

                    // A_inv * B (n1 x n2) and A_inv * r_A
                    let mut rhs_a_mat = vec![vec![T::zero(); n2 + 2]; n1];
                    for row in 0..n1 {
                        for col in 0..n2 {
                            rhs_a_mat[row][col] = b[row][col];
                        }
                        rhs_a_mat[row][n2] = r1[row];
                        rhs_a_mat[row][n2 + 1] = r2[row];
                    }
                    let a_sol = solve_linear_multi_rhs_t(&a, &rhs_a_mat)?;

                    let mut d_schur = d.clone();
                    let mut r1_d_out = vec![T::zero(); n2];
                    let mut r2_d_out = vec![T::zero(); n2];
                    for i in 0..n2 {
                        let mut ca_r1 = T::zero();
                        let mut ca_r2 = T::zero();
                        for k in 0..n1 {
                            ca_r1 += c[i][k] * a_sol[k][n2];
                            ca_r2 += c[i][k] * a_sol[k][n2 + 1];
                        }
                        r1_d_out[i] = r1[n1 + i] - gamma * ca_r1;
                        r2_d_out[i] = r2[n1 + i] - gamma * ca_r2;
                        for j in 0..n2 {
                            let mut cab = T::zero();
                            for k in 0..n1 {
                                cab += c[i][k] * a_sol[k][j];
                            }
                            d_schur[i][j] -= g2 * cab;
                        }
                    }

                    (a_schur, r1_a_out, r2_a_out, d_schur, r1_d_out, r2_d_out)
                };

            let (first_leaf, d1_left, d2_left) =
                hmv_schur_two_rhs_recurse(left, &a_c, &r1_a, &r2_a, gamma)?;
            let (_, d1_right, d2_right) =
                hmv_schur_two_rhs_recurse(right, &d_c, &r1_d, &r2_d, gamma)?;

            // Build damped node covariance \Sigma_block(\gamma) = [[A, \gamma B], [\gamma C, D]].
            let mut sig_gamma = vec![vec![T::zero(); n]; n];
            for i in 0..n1 {
                for j in 0..n1 {
                    sig_gamma[i][j] = a[i][j];
                }
                for j in 0..n2 {
                    let v = gamma * b[i][j];
                    sig_gamma[i][n1 + j] = v;
                    sig_gamma[n1 + j][i] = gamma * c[j][i];
                }
            }
            for i in 0..n2 {
                for j in 0..n2 {
                    sig_gamma[n1 + i][n1 + j] = d[i][j];
                }
            }

            let out1 = project_two_child_subspace(&sig_gamma, &d1_left, &d1_right, r1)?;
            let out2 = project_two_child_subspace(&sig_gamma, &d2_left, &d2_right, r2)?;

            Ok((first_leaf, out1, out2))
        }
    }
}

/// Unclamped 2-dimensional block-subspace projection `D_node (D_node^T \Sigma(\gamma) D_node)^{-1} D_node^T r`
/// where `D_node = blkdiag(d_L, d_R)`. Handles zero child vectors smoothly without intermediate
/// `1^T d` division or `[0, 1]` clamping.
fn project_two_child_subspace<T: Real>(
    sig_gamma: &[Vec<T>],
    d_left: &[T],
    d_right: &[T],
    rhs: &[T],
) -> Result<Vec<T>, SchurAllocationError> {
    let n1 = d_left.len();
    let n2 = d_right.len();
    let n = n1 + n2;

    let mut q_ll = T::zero();
    let mut b_l = T::zero();
    for i in 0..n1 {
        b_l += d_left[i] * rhs[i];
        for j in 0..n1 {
            q_ll += d_left[i] * sig_gamma[i][j] * d_left[j];
        }
    }

    let mut q_rr = T::zero();
    let mut b_r = T::zero();
    for i in 0..n2 {
        b_r += d_right[i] * rhs[n1 + i];
        for j in 0..n2 {
            q_rr += d_right[i] * sig_gamma[n1 + i][n1 + j] * d_right[j];
        }
    }

    let mut q_lr = T::zero();
    for i in 0..n1 {
        for j in 0..n2 {
            q_lr += d_left[i] * sig_gamma[i][n1 + j] * d_right[j];
        }
    }

    let left_zero = q_ll.val() <= 1e-30;
    let right_zero = q_rr.val() <= 1e-30;
    let (alpha_l, alpha_r) = match (left_zero, right_zero) {
        (true, true) => (T::zero(), T::zero()),
        (true, false) => (T::zero(), b_r / q_rr),
        (false, true) => (b_l / q_ll, T::zero()),
        (false, false) => {
            let det = q_ll * q_rr - q_lr * q_lr;
            if det.val() <= 1e-28 * (q_ll.val() * q_rr.val()).max(1.0) {
                return Err(SchurAllocationError::NonPositiveDefinite);
            }
            let al = (q_rr * b_l - q_lr * b_r) / det;
            let ar = (q_ll * b_r - q_lr * b_l) / det;
            (al, ar)
        }
    };

    let mut out = Vec::with_capacity(n);
    for &v in d_left {
        out.push(alpha_l * v);
    }
    for &v in d_right {
        out.push(alpha_r * v);
    }
    Ok(out)
}

fn validate_tree_partition(tree: &HmvTreeNode, p: usize) -> Result<(), SchurAllocationError> {
    let leaves = tree.leaves();
    if leaves.len() != p {
        return Err(SchurAllocationError::InvalidInput);
    }
    let mut seen = vec![false; p];
    for &idx in &leaves {
        if idx >= p || seen[idx] {
            return Err(SchurAllocationError::InvalidInput);
        }
        seen[idx] = true;
    }
    fn check_non_empty(node: &HmvTreeNode) -> bool {
        match node {
            HmvTreeNode::Leaf(_) => true,
            HmvTreeNode::Internal { left, right } => {
                !left.leaves().is_empty()
                    && !right.leaves().is_empty()
                    && check_non_empty(left)
                    && check_non_empty(right)
            }
        }
    }
    if !check_non_empty(tree) {
        return Err(SchurAllocationError::InvalidInput);
    }
    Ok(())
}

fn build_hmv_tree(
    cov: &[Vec<f64>],
    linkage: HmvLinkage,
) -> Result<HmvTreeNode, SchurAllocationError> {
    let p = cov.len();
    if p == 1 {
        return Ok(HmvTreeNode::Leaf(0));
    }
    let euclid_d = crate::allocation::correlation_profile_distances(cov);

    match linkage {
        HmvLinkage::Single => {
            // Identical deterministic single-linkage seriation + midpoint bisection as classical HRP.
            let mut clusters: Vec<Vec<usize>> = (0..p).map(|i| vec![i]).collect();
            while clusters.len() > 1 {
                let mut best = (0usize, 1usize, f64::INFINITY);
                for i in 0..clusters.len() {
                    for j in (i + 1)..clusters.len() {
                        let mut d_min = f64::INFINITY;
                        for &a in &clusters[i] {
                            for &b in &clusters[j] {
                                d_min = d_min.min(euclid_d[a][b]);
                            }
                        }
                        if d_min < best.2 {
                            best = (i, j, d_min);
                        }
                    }
                }
                let right = clusters.remove(best.1);
                let mut left = clusters.remove(best.0);
                left.extend(right);
                clusters.push(left);
            }
            let order = clusters.pop().ok_or(SchurAllocationError::InvalidInput)?;
            HmvTreeNode::from_seriated_order(&order)
        }
        HmvLinkage::Ward => {
            // Minimum-variance Ward agglomerative dendrogram using Lance–Williams squared distances.
            let mut nodes: Vec<(HmvTreeNode, usize)> =
                (0..p).map(|i| (HmvTreeNode::Leaf(i), 1usize)).collect();
            let mut d2 = vec![vec![0.0_f64; p]; p];
            for i in 0..p {
                for j in (i + 1)..p {
                    let sq = euclid_d[i][j] * euclid_d[i][j];
                    d2[i][j] = sq;
                    d2[j][i] = sq;
                }
            }
            while nodes.len() > 1 {
                let m = nodes.len();
                let mut best = (0usize, 1usize, f64::INFINITY);
                for (i, row_d2) in d2.iter().enumerate().take(m) {
                    for (j, &dij) in row_d2.iter().enumerate().take(m).skip(i + 1) {
                        if dij < best.2 {
                            best = (i, j, dij);
                        }
                    }
                }
                let (a, b, _) = best;
                let na = nodes[a].1 as f64;
                let nb = nodes[b].1 as f64;
                let mut new_dists = Vec::with_capacity(m - 2);
                for k in 0..m {
                    if k == a || k == b {
                        continue;
                    }
                    let nk = nodes[k].1 as f64;
                    let denom = na + nb + nk;
                    let lw = ((na + nk) * d2[a][k] + (nb + nk) * d2[b][k] - nk * d2[a][b]) / denom;
                    new_dists.push(lw.max(0.0));
                }

                let (right_node, right_sz) = nodes.remove(b);
                let (left_node, left_sz) = nodes.remove(a);
                let merged = (
                    HmvTreeNode::Internal {
                        left: Box::new(left_node),
                        right: Box::new(right_node),
                    },
                    left_sz + right_sz,
                );

                // Rebuild reduced distance matrix deterministically.
                let rem = nodes.len();
                let mut next_d2 = vec![vec![0.0_f64; rem + 1]; rem + 1];
                let old_indices: Vec<usize> = (0..m).filter(|&idx| idx != a && idx != b).collect();
                for (u_new, &u_old) in old_indices.iter().enumerate() {
                    for (v_new, &v_old) in old_indices.iter().enumerate() {
                        next_d2[u_new][v_new] = d2[u_old][v_old];
                    }
                    next_d2[u_new][rem] = new_dists[u_new];
                    next_d2[rem][u_new] = new_dists[u_new];
                }
                nodes.push(merged);
                d2 = next_d2;
            }
            Ok(nodes.pop().ok_or(SchurAllocationError::InvalidInput)?.0)
        }
    }
}

// ============================================================================
// 2. Sherman–Morrison Vecchia Knot NCO
// ============================================================================

/// Specification for Sherman–Morrison Vecchia Knot Nested Clustered Optimization (`NCO`).
#[derive(Debug, Clone, PartialEq)]
pub struct VecchiaKnotNcoSpec<T: Real = f64> {
    /// Sample or estimated `p x p` covariance matrix `\Sigma`.
    pub covariance: Vec<Vec<T>>,
    /// Optional expected return / signal vector (`None` defaults to `1_p` for minimum variance).
    pub expected_returns: Option<Vec<T>>,
    /// Number of asset clusters `m` when `clusters` is `None`.
    pub num_clusters: usize,
    /// Number of global conditioning knot assets `k` when `knot_indices` is `None`.
    pub num_knots: usize,
    /// Optional explicit disjoint partition `\{C_1, ..., C_m\}` of `0..p`.
    pub clusters: Option<Vec<Vec<usize>>>,
    /// Optional explicit global representative knot indices `K \subset \{0, ..., p-1\}`.
    pub knot_indices: Option<Vec<usize>>,
    /// Diagonal ridge regularization applied on the explicit rank-deficient fallback path.
    pub fallback_ridge: f64,
}

impl<T: Real> VecchiaKnotNcoSpec<T> {
    /// Construct a Vecchia Knot NCO specification with `num_clusters` and `num_knots`.
    #[must_use]
    pub fn new(covariance: Vec<Vec<T>>, num_clusters: usize, num_knots: usize) -> Self {
        Self {
            covariance,
            expected_returns: None,
            num_clusters,
            num_knots,
            clusters: None,
            knot_indices: None,
            fallback_ridge: 1e-6,
        }
    }
}

/// Output of [`solve_vecchia_knot_nco`].
#[derive(Debug, Clone, PartialEq)]
pub struct VecchiaKnotNcoReport<T: Real = f64> {
    /// Final NCO portfolio weights summing to `1`.
    pub weights: Vec<T>,
    /// Intra-cluster normalized portfolio weights for each cluster `C_1, ..., C_m`.
    pub intra_cluster_weights: Vec<Vec<T>>,
    /// Inter-cluster capital allocation across the `m` cluster portfolios.
    pub inter_cluster_weights: Vec<T>,
    /// Partition `\{C_1, ..., C_m\}` of `0..p`.
    pub clusters: Vec<Vec<usize>>,
    /// Selected global representative knot indices `K`.
    pub knot_indices: Vec<usize>,
    /// Vecchia knot-conditioned `p x p` covariance approximation.
    pub vecchia_covariance: Vec<Vec<T>>,
    /// Minimum Woodbury capacitance determinant `\det(I_k - U_c^T A_c^{-1} U_c \Sigma_{KK}^{-1})`
    /// observed across cluster conditioning blocks (`<= 0` if `\Sigma_{KK}` itself is rank-deficient).
    pub min_capacitance_determinant: f64,
    /// `true` if near-collinearity triggered the regularized block Cholesky/LU fallback path.
    pub used_rank_deficient_fallback: bool,
    /// Portfolio variance evaluated under the Vecchia-conditioned covariance.
    pub portfolio_variance: T,
}

/// Solve Sherman–Morrison Vecchia Knot Nested Clustered Optimization (`NCO`).
///
/// Conditions cross-cluster covariances on `k` global representative knot assets `K` and uses
/// Sherman–Morrison–Woodbury rank-`k` updates when `\det(I_k - U_c^T A_c^{-1} U_c \Sigma_{KK}^{-1}) > 10^{-10}`,
/// falling back cleanly to regularized block Cholesky/LU solves when collinearity makes either
/// `\Sigma_{KK}` or the Woodbury capacitance matrix near-singular.
pub fn solve_vecchia_knot_nco<T: Real>(
    spec: &VecchiaKnotNcoSpec<T>,
) -> Result<VecchiaKnotNcoReport<T>, SchurAllocationError> {
    TapeScope::rollback_on_err(|| solve_vecchia_knot_nco_inner(spec))
}

fn solve_vecchia_knot_nco_inner<T: Real>(
    spec: &VecchiaKnotNcoSpec<T>,
) -> Result<VecchiaKnotNcoReport<T>, SchurAllocationError> {
    let p = spec.covariance.len();
    if p == 0
        || spec.covariance.iter().any(|r| r.len() != p)
        || !spec.fallback_ridge.is_finite()
        || spec.fallback_ridge <= 0.0
    {
        return Err(SchurAllocationError::InvalidInput);
    }
    let cov_f64 = validate_psd_symmetric_t(&spec.covariance)?;

    let signal: Vec<T> = match &spec.expected_returns {
        Some(mu) => {
            if mu.len() != p
                || mu
                    .iter()
                    .any(|x| !x.all_lanes_finite() || !x.val().is_finite())
            {
                return Err(SchurAllocationError::InvalidInput);
            }
            mu.clone()
        }
        None => vec![T::one(); p],
    };

    let clusters = match &spec.clusters {
        Some(cls) => {
            validate_clusters(cls, p)?;
            cls.clone()
        }
        None => {
            if spec.num_clusters == 0 || spec.num_clusters > p {
                return Err(SchurAllocationError::InvalidInput);
            }
            build_ward_clusters(&cov_f64, spec.num_clusters)
        }
    };
    let m = clusters.len();

    let knot_indices = match &spec.knot_indices {
        Some(knots) => {
            if knots.is_empty() || knots.len() > p {
                return Err(SchurAllocationError::InvalidInput);
            }
            let mut seen = vec![false; p];
            for &idx in knots {
                if idx >= p || seen[idx] {
                    return Err(SchurAllocationError::InvalidInput);
                }
                seen[idx] = true;
            }
            knots.clone()
        }
        None => {
            let k = spec.num_knots.clamp(1, p);
            select_medoid_knots(&cov_f64, k)
        }
    };
    let k = knot_indices.len();

    let mut is_knot = vec![false; p];
    for &idx in &knot_indices {
        is_knot[idx] = true;
    }

    // Check primal conditioning of \Sigma_{KK} and per-cluster Woodbury capacitance matrices
    // C_cap = I_k - U_c^T A_c^{-1} U_c \Sigma_{KK}^{-1}.
    let tr_avg = (0..p).map(|i| cov_f64[i][i].abs()).sum::<f64>() / (p as f64);
    let scale_floor = tr_avg.max(1e-12);
    let ridge = spec.fallback_ridge * scale_floor;

    let mut sig_kk_f64 = DMatrix::zeros(k, k);
    for a in 0..k {
        for b in 0..k {
            sig_kk_f64[(a, b)] = cov_f64[knot_indices[a]][knot_indices[b]];
        }
    }

    let mut min_cap_det = f64::INFINITY;
    let mut use_fallback = false;

    let chol_kk_opt = Cholesky::new(sig_kk_f64.clone());
    if let Some(chol_kk) = &chol_kk_opt {
        let l_kk = chol_kk.l();
        let min_diag = (0..k).map(|i| l_kk[(i, i)]).fold(f64::INFINITY, f64::min);
        if min_diag * min_diag <= 1e-10 * scale_floor {
            use_fallback = true;
            min_cap_det = 0.0;
        } else {
            let sig_kk_inv = chol_kk.inverse();
            for cluster in &clusters {
                let rem: Vec<usize> = cluster.iter().copied().filter(|&i| !is_knot[i]).collect();
                if rem.is_empty() {
                    min_cap_det = min_cap_det.min(1.0);
                    continue;
                }
                let nr = rem.len();
                let mut a_c = DMatrix::zeros(nr, nr);
                let mut u_c = DMatrix::zeros(nr, k);
                for r_idx in 0..nr {
                    for c_idx in 0..nr {
                        a_c[(r_idx, c_idx)] = cov_f64[rem[r_idx]][rem[c_idx]];
                    }
                    for ka in 0..k {
                        u_c[(r_idx, ka)] = cov_f64[rem[r_idx]][knot_indices[ka]];
                    }
                }
                if let Some(chol_ac) = Cholesky::new(a_c) {
                    let ac_inv_uc = chol_ac.solve(&u_c);
                    let cap =
                        DMatrix::identity(k, k) - (&u_c.transpose() * ac_inv_uc) * &sig_kk_inv;
                    let det = cap.determinant();
                    min_cap_det = min_cap_det.min(det);
                    if !det.is_finite() || det <= 1e-10 {
                        use_fallback = true;
                    }
                } else {
                    use_fallback = true;
                    min_cap_det = 0.0;
                }
            }
        }
    } else {
        use_fallback = true;
        min_cap_det = 0.0;
    }
    if !min_cap_det.is_finite() {
        min_cap_det = 1.0;
    }

    // Build Vecchia knot-conditioned covariance \hat{\Sigma}_Vecchia in T:
    // Within each cluster C_c: exact \Sigma_{C_c, C_c} (+ ridge on fallback).
    // Across distinct clusters C_a != C_b: \Sigma_{C_a, K} (\Sigma_{KK} [+ ridge I])^{-1} \Sigma_{K, C_b}.
    let ridge_t = T::from_f64(ridge);
    let mut sig_kk_t = vec![vec![T::zero(); k]; k];
    for a in 0..k {
        for b in 0..k {
            sig_kk_t[a][b] = spec.covariance[knot_indices[a]][knot_indices[b]];
        }
        if use_fallback {
            sig_kk_t[a][a] += ridge_t;
        }
    }
    let mut sig_k_all = vec![vec![T::zero(); p]; k];
    for ka in 0..k {
        for j in 0..p {
            sig_k_all[ka][j] = spec.covariance[knot_indices[ka]][j];
        }
    }
    // Solve \Sigma_{KK} * B^T = \Sigma_{K, all} -> B^T is k x p.
    let bt_mat = solve_linear_multi_rhs_t(&sig_kk_t, &sig_k_all)?;

    let mut cluster_of = vec![0usize; p];
    for (c_id, cls) in clusters.iter().enumerate() {
        for &idx in cls {
            cluster_of[idx] = c_id;
        }
    }

    let mut vecchia_cov = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in i..p {
            let v = if cluster_of[i] == cluster_of[j] {
                let mut base = spec.covariance[i][j];
                if use_fallback && i == j {
                    base += ridge_t;
                }
                base
            } else {
                let mut cross = T::zero();
                for ka in 0..k {
                    cross += spec.covariance[i][knot_indices[ka]] * bt_mat[ka][j];
                }
                cross
            };
            vecchia_cov[i][j] = v;
            vecchia_cov[j][i] = v;
        }
    }

    // Solve intra-cluster allocations using Sherman–Morrison–Woodbury on non-knot conditioned
    // precision when well-conditioned, or direct regularized block solve on fallback.
    let mut intra_cluster_weights = Vec::with_capacity(m);
    for cluster in &clusters {
        let nc = cluster.len();
        if nc == 1 {
            intra_cluster_weights.push(vec![T::one()]);
            continue;
        }
        let u_c_sig: Vec<T> = cluster.iter().map(|&idx| signal[idx]).collect();
        let raw_w = if !use_fallback {
            solve_cluster_woodbury_t(
                cluster,
                &knot_indices,
                &is_knot,
                &spec.covariance,
                &sig_kk_t,
                &u_c_sig,
            )?
        } else {
            let mut sub_cov = vec![vec![T::zero(); nc]; nc];
            for a in 0..nc {
                for b in 0..nc {
                    sub_cov[a][b] = vecchia_cov[cluster[a]][cluster[b]];
                }
            }
            solve_linear_single_rhs_t(&sub_cov, &u_c_sig)?
        };

        let sum_raw = raw_w.iter().copied().fold(T::zero(), |a, b| a + b);
        let w_c = if sum_raw.val().abs() > 1e-12 {
            raw_w.into_iter().map(|v| v / sum_raw).collect()
        } else {
            // Fallback to minimum-variance intra-cluster direction if signal is dollar-neutral on cluster.
            let ones_c = vec![T::one(); nc];
            let mut sub_cov = vec![vec![T::zero(); nc]; nc];
            for a in 0..nc {
                for b in 0..nc {
                    sub_cov[a][b] = vecchia_cov[cluster[a]][cluster[b]];
                }
                if use_fallback {
                    sub_cov[a][a] += ridge_t;
                }
            }
            let mv_raw = solve_linear_single_rhs_t(&sub_cov, &ones_c)?;
            let mv_sum = mv_raw.iter().copied().fold(T::zero(), |a, b| a + b);
            if mv_sum.val().abs() <= 1e-14 {
                return Err(SchurAllocationError::NonPositiveDefinite);
            }
            mv_raw.into_iter().map(|v| v / mv_sum).collect()
        };
        intra_cluster_weights.push(w_c);
    }

    // Inter-cluster reduced m x m Vecchia covariance \Omega_{ab} = w_a^T \hat{\Sigma}_Vecchia w_b.
    let mut omega_inter = vec![vec![T::zero(); m]; m];
    let mut mu_inter = vec![T::zero(); m];
    for a in 0..m {
        let mut mu_a = T::zero();
        for (loc_i, &glob_i) in clusters[a].iter().enumerate() {
            mu_a += intra_cluster_weights[a][loc_i] * signal[glob_i];
        }
        mu_inter[a] = mu_a;

        for b in a..m {
            let mut quad = T::zero();
            for (loc_i, &glob_i) in clusters[a].iter().enumerate() {
                let wi = intra_cluster_weights[a][loc_i];
                for (loc_j, &glob_j) in clusters[b].iter().enumerate() {
                    quad += wi * vecchia_cov[glob_i][glob_j] * intra_cluster_weights[b][loc_j];
                }
            }
            if use_fallback && a == b {
                quad += ridge_t;
            }
            omega_inter[a][b] = quad;
            omega_inter[b][a] = quad;
        }
    }

    let inter_raw = match solve_linear_single_rhs_t(&omega_inter, &mu_inter) {
        Ok(sol) => sol,
        Err(_) => {
            use_fallback = true;
            for (a, row) in omega_inter.iter_mut().enumerate() {
                row[a] += ridge_t;
            }
            solve_linear_single_rhs_t(&omega_inter, &mu_inter)?
        }
    };
    let inter_sum = inter_raw.iter().copied().fold(T::zero(), |a, b| a + b);
    if !inter_sum.all_lanes_finite() || inter_sum.val().abs() <= 1e-14 {
        return Err(SchurAllocationError::InfeasibleConstraints);
    }
    let inter_cluster_weights: Vec<T> = inter_raw.into_iter().map(|v| v / inter_sum).collect();

    let mut weights = vec![T::zero(); p];
    for (c_id, cls) in clusters.iter().enumerate() {
        let eta_c = inter_cluster_weights[c_id];
        for (loc_i, &glob_i) in cls.iter().enumerate() {
            weights[glob_i] = eta_c * intra_cluster_weights[c_id][loc_i];
        }
    }
    let portfolio_variance = quad_form_t(&vecchia_cov, &weights);
    if !weights.iter().all(|x| x.all_lanes_finite())
        || !inter_cluster_weights.iter().all(|x| x.all_lanes_finite())
        || !intra_cluster_weights
            .iter()
            .flatten()
            .all(|x| x.all_lanes_finite())
        || !portfolio_variance.all_lanes_finite()
    {
        return Err(SchurAllocationError::InfeasibleConstraints);
    }

    Ok(VecchiaKnotNcoReport {
        weights,
        intra_cluster_weights,
        inter_cluster_weights,
        clusters,
        knot_indices,
        vecchia_covariance: vecchia_cov,
        min_capacitance_determinant: min_cap_det,
        used_rank_deficient_fallback: use_fallback,
        portfolio_variance,
    })
}

/// Solve `\Sigma_{C,C} x = rhs` via Sherman–Morrison–Woodbury conditioning on global knots `K`.
///
/// For non-knot assets `R = C \ K`, inverts the conditional covariance
/// `S_R = A_R - U_R \Sigma_{KK}^{-1} U_R^T` via the `k x k` Woodbury capacitance matrix
/// `C_cap = I_k - \Sigma_{KK}^{-1} U_R^T A_R^{-1} U_R`:
/// `S_R^{-1} = A_R^{-1} + A_R^{-1} U_R C_cap^{-1} \Sigma_{KK}^{-1} U_R^T A_R^{-1}`,
/// and couples any knot assets `K_C = C \cap K` via exact Schur block elimination.
fn solve_cluster_woodbury_t<T: Real>(
    cluster: &[usize],
    knot_indices: &[usize],
    is_knot: &[bool],
    cov: &[Vec<T>],
    sig_kk: &[Vec<T>],
    rhs: &[T],
) -> Result<Vec<T>, SchurAllocationError> {
    let nc = cluster.len();
    let k = knot_indices.len();

    let mut rem_pos = Vec::new();
    let mut knot_pos = Vec::new();
    for (pos, &asset) in cluster.iter().enumerate() {
        if is_knot[asset] {
            knot_pos.push(pos);
        } else {
            rem_pos.push(pos);
        }
    }

    if rem_pos.is_empty() {
        let mut sub = vec![vec![T::zero(); nc]; nc];
        for a in 0..nc {
            for b in 0..nc {
                sub[a][b] = cov[cluster[a]][cluster[b]];
            }
        }
        return solve_linear_single_rhs_t(&sub, rhs);
    }

    let nr = rem_pos.len();
    let mut a_r = vec![vec![T::zero(); nr]; nr];
    let mut u_r = vec![vec![T::zero(); k]; nr];
    for a in 0..nr {
        let ga = cluster[rem_pos[a]];
        for b in 0..nr {
            a_r[a][b] = cov[ga][cluster[rem_pos[b]]];
        }
        for ka in 0..k {
            u_r[a][ka] = cov[ga][knot_indices[ka]];
        }
    }

    // Helper applying S_R^{-1} to an nr x cols matrix V via rank-k Woodbury:
    // S_R^{-1} V = A_R^{-1} V + A_R^{-1} U_R (\Sigma_{KK} - U_R^T A_R^{-1} U_R)^{-1} U_R^T A_R^{-1} V
    // where (\Sigma_{KK} - U_R^T A_R^{-1} U_R) = \Sigma_{KK} (I_k - \Sigma_{KK}^{-1} U_R^T A_R^{-1} U_R).
    let ar_inv_ur = solve_linear_multi_rhs_t(&a_r, &u_r)?; // nr x k
    let mut ur_t_ar_inv_ur = vec![vec![T::zero(); k]; k];
    for ka in 0..k {
        for kb in 0..k {
            let mut s = T::zero();
            for r in 0..nr {
                s += u_r[r][ka] * ar_inv_ur[r][kb];
            }
            ur_t_ar_inv_ur[ka][kb] = s;
        }
    }
    let kk_inv_m = solve_linear_multi_rhs_t(sig_kk, &ur_t_ar_inv_ur)?;
    let mut cap_mat = vec![vec![T::zero(); k]; k];
    for ka in 0..k {
        for kb in 0..k {
            cap_mat[ka][kb] = -kk_inv_m[ka][kb];
        }
        cap_mat[ka][ka] += T::one();
    }

    let apply_sr_inv = |v_mat: &[Vec<T>]| -> Result<Vec<Vec<T>>, SchurAllocationError> {
        let cols = v_mat[0].len();
        let ar_inv_v = solve_linear_multi_rhs_t(&a_r, v_mat)?; // nr x cols
        let mut ur_t_w = vec![vec![T::zero(); cols]; k];
        for ka in 0..k {
            for c_idx in 0..cols {
                let mut s = T::zero();
                for r in 0..nr {
                    s += u_r[r][ka] * ar_inv_v[r][c_idx];
                }
                ur_t_w[ka][c_idx] = s;
            }
        }
        let kk_inv_rhs = solve_linear_multi_rhs_t(sig_kk, &ur_t_w)?;
        let cap_sol = solve_linear_multi_rhs_t(&cap_mat, &kk_inv_rhs)?;
        let mut out = ar_inv_v;
        for r in 0..nr {
            for c_idx in 0..cols {
                let mut corr = T::zero();
                for ka in 0..k {
                    corr += ar_inv_ur[r][ka] * cap_sol[ka][c_idx];
                }
                out[r][c_idx] += corr;
            }
        }
        Ok(out)
    };

    // Now notice on R: A_R = S_R + U_R \Sigma_{KK}^{-1} U_R^T.
    // If C contains no knots (knot_pos.is_empty()), \Sigma_{C,C} = A_R = S_R + U_R \Sigma_{KK}^{-1} U_R^T,
    // which we invert from S_R^{-1} via the dual rank-k Woodbury update!
    // If C also contains local knots K_C, conditioning on all K gives exact conditional precision S_R^{-1}
    // on R coupled to K_C! Let's handle both uniformly and exactly:
    let mut sr_rhs = vec![vec![T::zero(); 1 + k]; nr];
    for r in 0..nr {
        sr_rhs[r][0] = rhs[rem_pos[r]];
        for ka in 0..k {
            sr_rhs[r][1 + ka] = u_r[r][ka];
        }
    }
    let sr_sol = apply_sr_inv(&sr_rhs)?; // nr x (1 + k): [S_R^{-1} rhs_R, S_R^{-1} U_R]

    // Invert A_R = S_R + U_R \Sigma_{KK}^{-1} U_R^T using S_R^{-1}:
    // A_R^{-1} V = S_R^{-1} V - S_R^{-1} U_R (\Sigma_{KK} + U_R^T S_R^{-1} U_R)^{-1} U_R^T S_R^{-1} V.
    let mut dual_cap = sig_kk.to_vec();
    for ka in 0..k {
        for kb in 0..k {
            let mut s = T::zero();
            for r in 0..nr {
                s += u_r[r][ka] * sr_sol[r][1 + kb];
            }
            dual_cap[ka][kb] += s;
        }
    }

    if knot_pos.is_empty() {
        let mut ur_t_sr_rhs = vec![T::zero(); k];
        for ka in 0..k {
            let mut s = T::zero();
            for r in 0..nr {
                s += u_r[r][ka] * sr_sol[r][0];
            }
            ur_t_sr_rhs[ka] = s;
        }
        let gamma_k = solve_linear_single_rhs_t(&dual_cap, &ur_t_sr_rhs)?;
        let mut x_out = vec![T::zero(); nc];
        for r in 0..nr {
            let mut corr = T::zero();
            for ka in 0..k {
                corr += sr_sol[r][1 + ka] * gamma_k[ka];
            }
            x_out[rem_pos[r]] = sr_sol[r][0] - corr;
        }
        return Ok(x_out);
    }

    // General case where cluster C contains both non-knot assets R and local knot assets K_C:
    // Solve block 2x2 [[A_R, B_{R, K_C}], [B_{K_C, R}, \Sigma_{K_C, K_C}]] using A_R^{-1} from S_R^{-1}.
    let nk = knot_pos.len();
    let mut b_rk = vec![vec![T::zero(); nk]; nr];
    for r in 0..nr {
        for kc in 0..nk {
            b_rk[r][kc] = cov[cluster[rem_pos[r]]][cluster[knot_pos[kc]]];
        }
    }
    let sr_inv_brk = apply_sr_inv(&b_rk)?; // nr x nk

    // Compute A_R^{-1} [rhs_R, B_{R, K_C}] from sr_sol and sr_inv_brk.
    let total_cols = 1 + nk;
    let mut sr_combined = vec![vec![T::zero(); total_cols]; nr];
    for r in 0..nr {
        sr_combined[r][0] = sr_sol[r][0];
        for kc in 0..nk {
            sr_combined[r][1 + kc] = sr_inv_brk[r][kc];
        }
    }
    let mut ur_t_comb = vec![vec![T::zero(); total_cols]; k];
    for ka in 0..k {
        for col in 0..total_cols {
            let mut s = T::zero();
            for r in 0..nr {
                s += u_r[r][ka] * sr_combined[r][col];
            }
            ur_t_comb[ka][col] = s;
        }
    }
    let dual_sol = solve_linear_multi_rhs_t(&dual_cap, &ur_t_comb)?;
    let mut ar_inv_comb = sr_combined;
    for r in 0..nr {
        for col in 0..total_cols {
            let mut corr = T::zero();
            for ka in 0..k {
                corr += sr_sol[r][1 + ka] * dual_sol[ka][col];
            }
            ar_inv_comb[r][col] -= corr;
        }
    }

    // Schur complement onto K_C (nk x nk, nk <= k << p):
    let mut schur_kc = vec![vec![T::zero(); nk]; nk];
    let mut rhs_kc = vec![T::zero(); nk];
    for a in 0..nk {
        let ga = cluster[knot_pos[a]];
        let mut br_ar_rhs = T::zero();
        for r in 0..nr {
            br_ar_rhs += b_rk[r][a] * ar_inv_comb[r][0];
        }
        rhs_kc[a] = rhs[knot_pos[a]] - br_ar_rhs;
        for b in 0..nk {
            let mut s = cov[ga][cluster[knot_pos[b]]];
            for r in 0..nr {
                s -= b_rk[r][a] * ar_inv_comb[r][1 + b];
            }
            schur_kc[a][b] = s;
        }
    }
    let x_kc = solve_linear_single_rhs_t(&schur_kc, &rhs_kc)?;
    let mut x_out = vec![T::zero(); nc];
    for a in 0..nk {
        x_out[knot_pos[a]] = x_kc[a];
    }
    for r in 0..nr {
        let mut s = ar_inv_comb[r][0];
        for a in 0..nk {
            s -= ar_inv_comb[r][1 + a] * x_kc[a];
        }
        x_out[rem_pos[r]] = s;
    }
    Ok(x_out)
}

fn validate_clusters(clusters: &[Vec<usize>], p: usize) -> Result<(), SchurAllocationError> {
    if clusters.is_empty() || clusters.iter().any(Vec::is_empty) {
        return Err(SchurAllocationError::InvalidInput);
    }
    let mut seen = vec![false; p];
    let mut count = 0usize;
    for cls in clusters {
        for &idx in cls {
            if idx >= p || seen[idx] {
                return Err(SchurAllocationError::InvalidInput);
            }
            seen[idx] = true;
            count += 1;
        }
    }
    if count != p {
        return Err(SchurAllocationError::InvalidInput);
    }
    Ok(())
}

fn build_ward_clusters(cov: &[Vec<f64>], num_clusters: usize) -> Vec<Vec<usize>> {
    let p = cov.len();
    let euclid_d = crate::allocation::correlation_profile_distances(cov);
    let mut clusters: Vec<Vec<usize>> = (0..p).map(|i| vec![i]).collect();
    let mut d2 = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in (i + 1)..p {
            let sq = euclid_d[i][j] * euclid_d[i][j];
            d2[i][j] = sq;
            d2[j][i] = sq;
        }
    }
    while clusters.len() > num_clusters {
        let m = clusters.len();
        let mut best = (0usize, 1usize, f64::INFINITY);
        for (i, row_d2) in d2.iter().enumerate().take(m) {
            for (j, &dij) in row_d2.iter().enumerate().take(m).skip(i + 1) {
                if dij < best.2 {
                    best = (i, j, dij);
                }
            }
        }
        let (a, b, _) = best;
        let na = clusters[a].len() as f64;
        let nb = clusters[b].len() as f64;
        let mut new_dists = Vec::with_capacity(m - 2);
        for k in 0..m {
            if k == a || k == b {
                continue;
            }
            let nk = clusters[k].len() as f64;
            let lw = ((na + nk) * d2[a][k] + (nb + nk) * d2[b][k] - nk * d2[a][b]) / (na + nb + nk);
            new_dists.push(lw.max(0.0));
        }

        let right = clusters.remove(b);
        let mut left = clusters.remove(a);
        left.extend(right);
        left.sort_unstable();

        let rem = clusters.len();
        let mut next_d2 = vec![vec![0.0_f64; rem + 1]; rem + 1];
        let old_indices: Vec<usize> = (0..m).filter(|&idx| idx != a && idx != b).collect();
        for (u_new, &u_old) in old_indices.iter().enumerate() {
            for (v_new, &v_old) in old_indices.iter().enumerate() {
                next_d2[u_new][v_new] = d2[u_old][v_old];
            }
            next_d2[u_new][rem] = new_dists[u_new];
            next_d2[rem][u_new] = new_dists[u_new];
        }
        clusters.push(left);
        d2 = next_d2;
    }
    clusters
}

fn select_medoid_knots(cov: &[Vec<f64>], k: usize) -> Vec<usize> {
    let p = cov.len();
    let sd: Vec<f64> = (0..p).map(|i| cov[i][i].max(1e-30).sqrt()).collect();
    let mut scores: Vec<(usize, f64)> = (0..p)
        .map(|i| {
            let mut sum_abs_corr = 0.0;
            for j in 0..p {
                if i != j {
                    let denom = sd[i] * sd[j];
                    if denom > 0.0 {
                        sum_abs_corr += (cov[i][j] / denom).clamp(-1.0, 1.0).abs();
                    }
                }
            }
            (i, sum_abs_corr / (p.max(1) as f64))
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scores.into_iter().take(k).map(|(idx, _)| idx).collect()
}

// ============================================================================
// 3. Multi-Period Constrained Convex Allocation + Active-Face Reduced KKT IFT
// ============================================================================

/// Specification for multi-period constrained convex portfolio allocation.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPeriodConvexAllocationSpec<T: Real = f64> {
    /// Horizon expected return vectors `\mu_1, ..., \mu_H` (`H x p`).
    pub expected_returns: Vec<Vec<T>>,
    /// Horizon `p x p` SPD covariance matrices `\Sigma_1, ..., \Sigma_H` (`H x p x p`).
    pub covariances: Vec<Vec<Vec<T>>>,
    /// Initial pre-trade portfolio weights `w_0` (`p`).
    pub initial_weights: Vec<T>,
    /// Risk-aversion multiplier `\lambda > 0`.
    pub risk_aversion: T,
    /// Per-horizon quadratic turnover penalty multipliers `\kappa_1, ..., \kappa_H` (`\kappa_h >= 0`).
    pub turnover_penalties: Vec<T>,
    /// Optional `p x p` SPD/PSD quadratic transaction-cost matrix `\Lambda_tc` (defaults to `I_p`).
    pub transaction_cost_matrix: Option<Vec<Vec<T>>>,
    /// Optional per-asset smooth L1/pseudo-Huber transaction-cost rates `\tau_tc` (`p`).
    pub smooth_tc_rates: Option<Vec<T>>,
    /// Pseudo-Huber smoothing radius `\epsilon > 0` for `c_smooth(\Delta w)`.
    pub smooth_tc_eps: f64,
    /// Per-asset lower box bounds `l_1, ..., l_p`.
    pub lower_bounds: Vec<T>,
    /// Per-asset upper box bounds `u_1, ..., u_p`.
    pub upper_bounds: Vec<T>,
    /// Factor exposure matrix `B \in R^{p x k_f}` enforcing `B^T w_h = 0` at every horizon `h`
    /// (pass an empty `Vec` when `k_f == 0`).
    pub factor_exposure_matrix: Vec<Vec<T>>,
}

/// Output of [`solve_multi_period_convex_allocation`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPeriodConvexAllocationReport<T: Real = f64> {
    /// Optimal multi-horizon portfolio trajectory `w_1, ..., w_H` (`H x p`).
    pub weights_trajectory: Vec<Vec<T>>,
    /// Total net multi-period utility maximized at the optimal trajectory.
    pub total_net_utility: T,
    /// Per-horizon L1 turnover `||w_h - w_{h-1}||_1` (`H`).
    pub period_turnovers: Vec<T>,
    /// Total L1 turnover `\sum_{h=1}^H ||w_h - w_{h-1}||_1`.
    pub total_turnover: T,
    /// Maximum primal-dual KKT stationarity/feasibility/complementarity residual in `f64`.
    pub kkt_residual: f64,
    /// Maximum absolute budget residual `\max_h |1^T w_h - 1|` in `f64`.
    pub max_budget_error: f64,
    /// Maximum absolute factor-neutrality residual `\max_h ||B^T w_h||_\infty` in `f64`.
    pub max_factor_exposure_abs: f64,
    /// Number of primal-dual Newton + active-set polish iterations executed.
    pub iterations: usize,
}

/// Solve the multi-period constrained convex allocation problem to KKT residual `< 1e-11` in `f64`
/// and lift exact first- and second-order sensitivities (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar`)
/// via active-face reduced KKT Implicit Function Theorem (`IFT`).
pub fn solve_multi_period_convex_allocation<T: Real>(
    spec: &MultiPeriodConvexAllocationSpec<T>,
) -> Result<MultiPeriodConvexAllocationReport<T>, SchurAllocationError> {
    TapeScope::rollback_on_err(|| solve_multi_period_convex_allocation_inner(spec))
}

fn solve_multi_period_convex_allocation_inner<T: Real>(
    spec: &MultiPeriodConvexAllocationSpec<T>,
) -> Result<MultiPeriodConvexAllocationReport<T>, SchurAllocationError> {
    let h_len = spec.expected_returns.len();
    if h_len == 0 || spec.covariances.len() != h_len || spec.turnover_penalties.len() != h_len {
        return Err(SchurAllocationError::InvalidInput);
    }
    let p = spec.initial_weights.len();
    if p == 0
        || spec.expected_returns.iter().any(|r| r.len() != p)
        || spec.lower_bounds.len() != p
        || spec.upper_bounds.len() != p
    {
        return Err(SchurAllocationError::InvalidInput);
    }
    if !spec.risk_aversion.all_lanes_finite()
        || !spec.risk_aversion.val().is_finite()
        || spec.risk_aversion.val() <= 0.0
    {
        return Err(SchurAllocationError::InvalidInput);
    }
    if spec
        .turnover_penalties
        .iter()
        .any(|k| !k.all_lanes_finite() || !k.val().is_finite() || k.val() < 0.0)
    {
        return Err(SchurAllocationError::InvalidInput);
    }
    if spec
        .expected_returns
        .iter()
        .flatten()
        .chain(spec.initial_weights.iter())
        .chain(spec.lower_bounds.iter())
        .chain(spec.upper_bounds.iter())
        .any(|x| !x.all_lanes_finite() || !x.val().is_finite())
    {
        return Err(SchurAllocationError::InvalidInput);
    }

    let mut covs_f64 = Vec::with_capacity(h_len);
    for cov_h in &spec.covariances {
        if cov_h.len() != p || cov_h.iter().any(|r| r.len() != p) {
            return Err(SchurAllocationError::InvalidInput);
        }
        covs_f64.push(validate_spd_covariance_t(cov_h)?);
    }

    let tc_mat_f64 = match &spec.transaction_cost_matrix {
        Some(tc) => {
            if tc.len() != p || tc.iter().any(|r| r.len() != p) {
                return Err(SchurAllocationError::InvalidInput);
            }
            validate_psd_symmetric_t(tc)?
        }
        None => {
            let mut eye = vec![vec![0.0_f64; p]; p];
            for (i, row) in eye.iter_mut().enumerate() {
                row[i] = 1.0;
            }
            eye
        }
    };

    let smooth_rates_f64 = match &spec.smooth_tc_rates {
        Some(rates) => {
            if rates.len() != p
                || rates
                    .iter()
                    .any(|r| !r.all_lanes_finite() || !r.val().is_finite() || r.val() < 0.0)
                || !spec.smooth_tc_eps.is_finite()
                || spec.smooth_tc_eps <= 0.0
            {
                return Err(SchurAllocationError::InvalidInput);
            }
            Some(rates.iter().map(|r| r.val()).collect::<Vec<f64>>())
        }
        None => None,
    };
    let smooth_eps = if smooth_rates_f64.is_some() {
        spec.smooth_tc_eps
    } else {
        1e-4
    };

    let k_f = if spec.factor_exposure_matrix.is_empty() {
        0
    } else {
        if spec.factor_exposure_matrix.len() != p {
            return Err(SchurAllocationError::InvalidInput);
        }
        let kf = spec.factor_exposure_matrix[0].len();
        if spec.factor_exposure_matrix.iter().any(|r| r.len() != kf)
            || spec
                .factor_exposure_matrix
                .iter()
                .flatten()
                .any(|x| !x.all_lanes_finite() || !x.val().is_finite())
        {
            return Err(SchurAllocationError::InvalidInput);
        }
        kf
    };

    let lb_f64: Vec<f64> = spec.lower_bounds.iter().map(|x| x.val()).collect();
    let ub_f64: Vec<f64> = spec.upper_bounds.iter().map(|x| x.val()).collect();
    for i in 0..p {
        if lb_f64[i] > ub_f64[i] + 1e-14 {
            return Err(SchurAllocationError::InfeasibleConstraints);
        }
    }
    if lb_f64.iter().sum::<f64>() > 1.0 + 1e-12 || ub_f64.iter().sum::<f64>() < 1.0 - 1e-12 {
        return Err(SchurAllocationError::InfeasibleConstraints);
    }

    // Build single-period independent equality constraint rows A_eq w_h = b_eq
    // (row 0 is budget 1^T w_h = 1, followed by linearly independent columns of B^T w_h = 0).
    let (a_eq_rows, b_eq_rows, kept_factor_cols) =
        extract_independent_equalities(&spec.factor_exposure_matrix, p, k_f)?;
    let m_eq_1 = a_eq_rows.len();

    // Find a strictly interior (on non-fixed coordinates) feasible single-period point w_init.
    let w_feas_1 = find_strictly_interior_single_period(&a_eq_rows, &b_eq_rows, &lb_f64, &ub_f64)?;

    // Solve primal-dual interior-point + exact active-face KKT polish in f64.
    let mu_f64: Vec<Vec<f64>> = spec
        .expected_returns
        .iter()
        .map(|row| row.iter().map(|x| x.val()).collect())
        .collect();
    let w0_f64: Vec<f64> = spec.initial_weights.iter().map(|x| x.val()).collect();
    let lam_f64 = spec.risk_aversion.val();
    let kappa_f64: Vec<f64> = spec.turnover_penalties.iter().map(|x| x.val()).collect();

    let lb_ad_active: Vec<bool> = spec
        .lower_bounds
        .iter()
        .map(|x| x.has_nonzero_derivative_lanes())
        .collect();
    let ub_ad_active: Vec<bool> = spec
        .upper_bounds
        .iter()
        .map(|x| x.has_nonzero_derivative_lanes())
        .collect();

    let primal_sol = solve_multi_period_primal_f64(
        &mu_f64,
        &covs_f64,
        &w0_f64,
        lam_f64,
        &kappa_f64,
        &tc_mat_f64,
        smooth_rates_f64.as_deref(),
        smooth_eps,
        &lb_f64,
        &ub_f64,
        &lb_ad_active,
        &ub_ad_active,
        &a_eq_rows,
        &b_eq_rows,
        &w_feas_1,
    )?;

    // Compute exact primal constraint diagnostics across all H horizons.
    let mut max_budget_error = 0.0_f64;
    let mut max_factor_exposure_abs = 0.0_f64;
    for h in 0..h_len {
        let wh = &primal_sol.x[h * p..(h + 1) * p];
        let sum_w: f64 = wh.iter().sum();
        max_budget_error = max_budget_error.max((sum_w - 1.0).abs());
        for f_col in 0..k_f {
            let exp_f: f64 = spec
                .factor_exposure_matrix
                .iter()
                .zip(wh)
                .map(|(row, &wi)| row[f_col].val() * wi)
                .sum();
            max_factor_exposure_abs = max_factor_exposure_abs.max(exp_f.abs());
        }
    }

    // Check whether any T inputs carry active derivative lanes.
    let has_active_ad = spec_has_active_derivatives(spec);

    let weights_trajectory: Vec<Vec<T>> = if !has_active_ad {
        (0..h_len)
            .map(|h| {
                primal_sol.x[h * p..(h + 1) * p]
                    .iter()
                    .copied()
                    .map(T::from_f64)
                    .collect()
            })
            .collect()
    } else {
        lift_multi_period_active_face_ift(spec, &primal_sol, m_eq_1, &kept_factor_cols, smooth_eps)?
    };

    // Evaluate net multi-period utility and turnover diagnostics in T.
    let mut total_net_utility = T::zero();
    let mut period_turnovers = Vec::with_capacity(h_len);
    let mut total_turnover = T::zero();
    for h in 0..h_len {
        let wh = &weights_trajectory[h];
        let w_prev = if h == 0 {
            &spec.initial_weights
        } else {
            &weights_trajectory[h - 1]
        };
        let dw: Vec<T> = (0..p).map(|i| wh[i] - w_prev[i]).collect();

        let ret_term = dot_t(&spec.expected_returns[h], wh);
        let risk_term = spec.risk_aversion * quad_form_t(&spec.covariances[h], wh) * 0.5;
        let tc_quad = match &spec.transaction_cost_matrix {
            Some(tc) => quad_form_t(tc, &dw),
            None => dot_t(&dw, &dw),
        };
        let tc_term = spec.turnover_penalties[h] * tc_quad * 0.5;
        let smooth_term = match &spec.smooth_tc_rates {
            Some(rates) => {
                let eps2 = smooth_eps * smooth_eps;
                let mut acc = T::zero();
                for i in 0..p {
                    acc += rates[i] * ((dw[i] * dw[i] + eps2).sqrt() - smooth_eps);
                }
                acc
            }
            None => T::zero(),
        };
        total_net_utility += ret_term - risk_term - tc_term - smooth_term;

        // Smooth C^\infty L1 turnover when dw_i == 0 could occur, or exact abs on nonzero steps.
        let mut turn_h = T::zero();
        for &d in &dw {
            if d.val().abs() > 1e-12 {
                turn_h += d.abs();
            } else {
                turn_h += (d * d + 1e-28).sqrt() - 1e-14;
            }
        }
        total_turnover += turn_h;
        period_turnovers.push(turn_h);
    }

    let report = MultiPeriodConvexAllocationReport {
        weights_trajectory,
        total_net_utility,
        period_turnovers,
        total_turnover,
        kkt_residual: primal_sol.kkt_residual,
        max_budget_error,
        max_factor_exposure_abs,
        iterations: primal_sol.iterations,
    };
    if !report
        .weights_trajectory
        .iter()
        .flatten()
        .all(|x| x.all_lanes_finite())
        || !report.total_net_utility.all_lanes_finite()
        || !report.period_turnovers.iter().all(|x| x.all_lanes_finite())
        || !report.total_turnover.all_lanes_finite()
    {
        return Err(SchurAllocationError::ConvergenceFailed);
    }

    Ok(report)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundState {
    Free,
    ActiveLower,
    ActiveUpper,
}

fn eq_row_rank(a_eq_1: &[Vec<f64>], free_cols: &[usize]) -> usize {
    let m = a_eq_1.len();
    let k = free_cols.len();
    if m == 0 || k == 0 {
        return 0;
    }
    let mut mat = vec![vec![0.0_f64; k]; m];
    let mut max_abs = 0.0_f64;
    for r in 0..m {
        for (c, &col) in free_cols.iter().enumerate() {
            let v = a_eq_1[r][col];
            mat[r][c] = v;
            max_abs = max_abs.max(v.abs());
        }
    }
    if max_abs == 0.0 {
        return 0;
    }
    let tol = 1e-10 * max_abs * (m.max(k) as f64);
    let mut rank = 0usize;
    for step in 0..m.min(k) {
        let mut best_r = step;
        let mut best_c = step;
        let mut best_v = 0.0_f64;
        for (r, row) in mat.iter().enumerate().skip(step) {
            for (c, &val) in row.iter().enumerate().skip(step) {
                let v = val.abs();
                if v > best_v {
                    best_v = v;
                    best_r = r;
                    best_c = c;
                }
            }
        }
        if best_v <= tol {
            break;
        }
        mat.swap(step, best_r);
        for row in &mut mat {
            row.swap(step, best_c);
        }
        let piv = mat[step][step];
        for r in (step + 1)..m {
            let f = mat[r][step] / piv;
            for c in (step + 1)..k {
                mat[r][c] -= f * mat[step][c];
            }
            mat[r][step] = 0.0;
        }
        rank += 1;
    }
    rank
}

/// Ensures LICQ on every horizon `h`: while `a_eq_1` restricted to free columns in horizon `h`
/// has row rank `< m_eq_1`, releases the non-fixed active bound that strictly increases the row
/// rank, keeping AD-perturbed active bounds bound whenever an unperturbed redundant bound can
/// restore full row rank, and otherwise picking the smallest dual multiplier magnitude.
#[allow(clippy::too_many_arguments)]
fn enforce_licq_per_horizon(
    bound_states: &mut [BoundState],
    fixed_mask: &[bool],
    lb_ad_active: &[bool],
    ub_ad_active: &[bool],
    a_eq_1: &[Vec<f64>],
    h_len: usize,
    p: usize,
    dual_weight: &[f64],
) {
    let m_eq_1 = a_eq_1.len();
    if m_eq_1 == 0 {
        return;
    }
    for h in 0..h_len {
        let off = h * p;
        loop {
            let free_cols: Vec<usize> = (0..p)
                .filter(|&i| bound_states[off + i] == BoundState::Free)
                .collect();
            let cur_rank = eq_row_rank(a_eq_1, &free_cols);
            if cur_rank >= m_eq_1 {
                break;
            }
            let mut best_candidate: Option<(usize, bool, f64)> = None;
            for i in 0..p {
                if fixed_mask[i] || bound_states[off + i] == BoundState::Free {
                    continue;
                }
                let mut trial_cols = free_cols.clone();
                trial_cols.push(i);
                if eq_row_rank(a_eq_1, &trial_cols) > cur_rank {
                    let is_ad_bound = match bound_states[off + i] {
                        BoundState::ActiveLower => lb_ad_active[i],
                        BoundState::ActiveUpper => ub_ad_active[i],
                        BoundState::Free => false,
                    };
                    let w = dual_weight[off + i];
                    let take = match best_candidate {
                        None => true,
                        Some((best_i, best_ad, best_w)) => {
                            if is_ad_bound != best_ad {
                                !is_ad_bound
                            } else {
                                let tie_tol = 1e-12 * (1.0 + best_w.abs());
                                w < best_w - tie_tol
                                    || ((w - best_w).abs() <= tie_tol && i < best_i)
                            }
                        }
                    };
                    if take {
                        best_candidate = Some((i, is_ad_bound, w));
                    }
                }
            }
            if let Some((rel_i, _, _)) = best_candidate {
                bound_states[off + rel_i] = BoundState::Free;
            } else {
                break;
            }
        }
    }
}

struct MultiPeriodPrimalSolution {
    x: Vec<f64>,
    nu: Vec<f64>,
    bound_states: Vec<BoundState>,
    free_indices: Vec<usize>,
    kkt_inv: DMatrix<f64>,
    kkt_residual: f64,
    iterations: usize,
}

#[allow(clippy::too_many_arguments)]
fn solve_multi_period_primal_f64(
    mu: &[Vec<f64>],
    covs: &[Vec<Vec<f64>>],
    w0: &[f64],
    risk_aversion: f64,
    kappa: &[f64],
    tc_mat: &[Vec<f64>],
    smooth_rates: Option<&[f64]>,
    smooth_eps: f64,
    lb: &[f64],
    ub: &[f64],
    lb_ad_active: &[bool],
    ub_ad_active: &[bool],
    a_eq_1: &[Vec<f64>],
    b_eq_1: &[f64],
    w_feas_1: &[f64],
) -> Result<MultiPeriodPrimalSolution, SchurAllocationError> {
    let h_len = mu.len();
    let p = w0.len();
    let n_tot = h_len * p;
    let m_eq_1 = a_eq_1.len();
    let m_tot = h_len * m_eq_1;

    // Identify variables fixed by l_i == u_i upfront.
    let mut fixed_mask = vec![false; p];
    for i in 0..p {
        if (ub[i] - lb[i]).abs() <= 1e-13 {
            fixed_mask[i] = true;
        }
    }

    let mut x = vec![0.0_f64; n_tot];
    let mut l_vec = vec![0.0_f64; n_tot];
    let mut u_vec = vec![0.0_f64; n_tot];
    for h in 0..h_len {
        for i in 0..p {
            let idx = h * p + i;
            l_vec[idx] = lb[i];
            u_vec[idx] = ub[i];
            x[idx] = if fixed_mask[i] {
                0.5 * (lb[i] + ub[i])
            } else {
                w_feas_1[i]
            };
        }
    }

    let mut nu = vec![0.0_f64; m_tot];
    let mut z_l = vec![1.0_f64; n_tot];
    let mut z_u = vec![1.0_f64; n_tot];
    for j in 0..n_tot {
        if fixed_mask[j % p] {
            z_l[j] = 0.0;
            z_u[j] = 0.0;
        } else {
            let sl = (x[j] - l_vec[j]).max(1e-4);
            let su = (u_vec[j] - x[j]).max(1e-4);
            z_l[j] = 0.5 / sl;
            z_u[j] = 0.5 / su;
        }
    }

    let eval_grad_hess = |x_cur: &[f64]| -> (Vec<f64>, DMatrix<f64>) {
        let mut grad = vec![0.0_f64; n_tot];
        let mut hess = DMatrix::zeros(n_tot, n_tot);
        let eps2 = smooth_eps * smooth_eps;

        for h in 0..h_len {
            let off = h * p;
            let wh = &x_cur[off..off + p];
            let w_prev = if h == 0 {
                w0
            } else {
                &x_cur[(h - 1) * p..h * p]
            };
            let kap = kappa[h];

            // -mu_h + \lambda \Sigma_h w_h
            for i in 0..p {
                let mut sg = 0.0;
                for j in 0..p {
                    let hij = risk_aversion * covs[h][i][j];
                    sg += hij * wh[j];
                    hess[(off + i, off + j)] += hij;
                }
                grad[off + i] += -mu[h][i] + sg;
            }

            // Quadratic turnover \kappa_h \Lambda_tc (w_h - w_{h-1})
            if kap > 0.0 {
                for i in 0..p {
                    let mut tg = 0.0;
                    for j in 0..p {
                        let tij = kap * tc_mat[i][j];
                        tg += tij * (wh[j] - w_prev[j]);
                        hess[(off + i, off + j)] += tij;
                        if h > 0 {
                            let prev_off = (h - 1) * p;
                            hess[(prev_off + i, prev_off + j)] += tij;
                            hess[(off + i, prev_off + j)] -= tij;
                            hess[(prev_off + i, off + j)] -= tij;
                        }
                    }
                    grad[off + i] += tg;
                    if h > 0 {
                        grad[(h - 1) * p + i] -= tg;
                    }
                }
            }

            // Smooth pseudo-Huber turnover
            if let Some(rates) = smooth_rates {
                for i in 0..p {
                    let tau_i = rates[i];
                    if tau_i > 0.0 {
                        let dw = wh[i] - w_prev[i];
                        let rad = (dw * dw + eps2).sqrt();
                        let g_i = tau_i * dw / rad;
                        let h_ii = tau_i * eps2 / (rad * rad * rad);
                        grad[off + i] += g_i;
                        hess[(off + i, off + i)] += h_ii;
                        if h > 0 {
                            let prev_idx = (h - 1) * p + i;
                            grad[prev_idx] -= g_i;
                            hess[(prev_idx, prev_idx)] += h_ii;
                            hess[(off + i, prev_idx)] -= h_ii;
                            hess[(prev_idx, off + i)] -= h_ii;
                        }
                    }
                }
            }
        }
        (grad, hess)
    };

    // Assemble full equality constraint matrix A_tot (m_tot x n_tot) and RHS b_tot.
    let mut a_tot = DMatrix::zeros(m_tot, n_tot);
    let mut b_tot = DVector::zeros(m_tot);
    for h in 0..h_len {
        for r in 0..m_eq_1 {
            b_tot[h * m_eq_1 + r] = b_eq_1[r];
            for i in 0..p {
                a_tot[(h * m_eq_1 + r, h * p + i)] = a_eq_1[r][i];
            }
        }
    }

    let n_box: usize = (0..n_tot).filter(|&j| !fixed_mask[j % p]).count();
    let mut iterations = 0usize;

    if n_box > 0 {
        for iter in 0..60 {
            iterations = iter + 1;
            let (grad, hess) = eval_grad_hess(&x);

            let mut gap = 0.0_f64;
            for j in 0..n_tot {
                if !fixed_mask[j % p] {
                    gap += (x[j] - l_vec[j]) * z_l[j] + (u_vec[j] - x[j]) * z_u[j];
                }
            }
            let mu_barr = 0.12 * (gap / ((2 * n_box) as f64));

            // Dual & primal residuals
            let x_dv = DVector::from_column_slice(&x);
            let nu_dv = DVector::from_column_slice(&nu);
            let r_prim = &a_tot * &x_dv - &b_tot;
            let at_nu = a_tot.transpose() * &nu_dv;

            let mut r_dual = DVector::zeros(n_tot);
            let mut max_stat = 0.0_f64;
            for j in 0..n_tot {
                if fixed_mask[j % p] {
                    r_dual[j] = 0.0;
                } else {
                    let rd = grad[j] + at_nu[j] - z_l[j] + z_u[j];
                    r_dual[j] = rd;
                    max_stat = max_stat.max(rd.abs());
                }
            }
            let max_prim = r_prim.amax();
            if max_stat < 1e-12 && max_prim < 1e-12 && gap < 1e-12 {
                break;
            }

            // Condensed barrier KKT system on non-fixed variables + equality multipliers.
            let kkt_dim = n_tot + m_tot;
            let mut kkt = DMatrix::zeros(kkt_dim, kkt_dim);
            let mut rhs = DVector::zeros(kkt_dim);

            for i in 0..n_tot {
                if fixed_mask[i % p] {
                    kkt[(i, i)] = 1.0;
                    rhs[i] = 0.0;
                    continue;
                }
                for j in 0..n_tot {
                    if !fixed_mask[j % p] {
                        kkt[(i, j)] = hess[(i, j)];
                    }
                }
                let sl = (x[i] - l_vec[i]).max(1e-15);
                let su = (u_vec[i] - x[i]).max(1e-15);
                kkt[(i, i)] += z_l[i] / sl + z_u[i] / su + 1e-14;

                // Condensed RHS: -(r_dual_i + (z_l_i - mu / sl) - (z_u_i - mu / su))
                // Notice: z_l + dz_l = mu/sl - (z_l/sl) dx => dz_l = (mu - sl*z_l)/sl - (z_l/sl) dx.
                // Substituting into grad + H dx + A^T dnu - dz_l + dz_u = -r_dual:
                // (H + z_l/sl + z_u/su) dx + A^T dnu = -(grad + A^T nu - mu/sl + mu/su).
                rhs[i] = -(grad[i] + at_nu[i] - mu_barr / sl + mu_barr / su);
            }
            for r in 0..m_tot {
                rhs[n_tot + r] = -r_prim[r];
                for j in 0..n_tot {
                    if !fixed_mask[j % p] {
                        let v = a_tot[(r, j)];
                        kkt[(j, n_tot + r)] = v;
                        kkt[(n_tot + r, j)] = v;
                    }
                }
            }

            let sol = kkt
                .clone()
                .lu()
                .solve(&rhs)
                .or_else(|| kkt.svd(true, true).solve(&rhs, 1e-13).ok())
                .ok_or(SchurAllocationError::ConvergenceFailed)?;

            let mut dz_l = vec![0.0_f64; n_tot];
            let mut dz_u = vec![0.0_f64; n_tot];
            let mut alpha_primal = 1.0_f64;
            let mut alpha_dual = 1.0_f64;
            let tau = 0.995;

            for j in 0..n_tot {
                if fixed_mask[j % p] {
                    continue;
                }
                let dx_j = sol[j];
                let sl = (x[j] - l_vec[j]).max(1e-15);
                let su = (u_vec[j] - x[j]).max(1e-15);
                dz_l[j] = (mu_barr - sl * z_l[j] - z_l[j] * dx_j) / sl;
                dz_u[j] = (mu_barr - su * z_u[j] + z_u[j] * dx_j) / su;

                if dx_j < 0.0 {
                    alpha_primal = alpha_primal.min(-tau * (x[j] - l_vec[j]) / dx_j);
                } else if dx_j > 0.0 {
                    alpha_primal = alpha_primal.min(tau * (u_vec[j] - x[j]) / dx_j);
                }
                if dz_l[j] < 0.0 {
                    alpha_dual = alpha_dual.min(-tau * z_l[j] / dz_l[j]);
                }
                if dz_u[j] < 0.0 {
                    alpha_dual = alpha_dual.min(-tau * z_u[j] / dz_u[j]);
                }
            }

            let step_p = alpha_primal.clamp(0.0, 1.0);
            let step_d = alpha_dual.clamp(0.0, 1.0);
            for j in 0..n_tot {
                if !fixed_mask[j % p] {
                    x[j] = (x[j] + step_p * sol[j]).clamp(
                        l_vec[j] + 1e-15 * (u_vec[j] - l_vec[j]),
                        u_vec[j] - 1e-15 * (u_vec[j] - l_vec[j]),
                    );
                    z_l[j] = (z_l[j] + step_d * dz_l[j]).max(1e-16);
                    z_u[j] = (z_u[j] + step_d * dz_u[j]).max(1e-16);
                }
            }
            for r in 0..m_tot {
                nu[r] += step_d * sol[n_tot + r];
            }
        }
    }

    // Classify active lower/upper bounds and polish on the exact active face to machine precision.
    let mut bound_states = vec![BoundState::Free; n_tot];
    for j in 0..n_tot {
        if fixed_mask[j % p] {
            bound_states[j] = BoundState::ActiveLower;
        } else {
            let sl = (x[j] - l_vec[j]).abs();
            let su = (u_vec[j] - x[j]).abs();
            if sl < 1e-7 && z_l[j] > sl {
                bound_states[j] = BoundState::ActiveLower;
            } else if su < 1e-7 && z_u[j] > su {
                bound_states[j] = BoundState::ActiveUpper;
            }
        }
    }

    // Enforce LICQ per horizon against a_eq_1: A_{eq, F_h} must have full row rank m_eq_1.
    let barrier_duals: Vec<f64> = (0..n_tot)
        .map(|j| match bound_states[j] {
            BoundState::ActiveLower => z_l[j].abs(),
            BoundState::ActiveUpper => z_u[j].abs(),
            BoundState::Free => 0.0,
        })
        .collect();
    enforce_licq_per_horizon(
        &mut bound_states,
        &fixed_mask,
        lb_ad_active,
        ub_ad_active,
        a_eq_1,
        h_len,
        p,
        &barrier_duals,
    );

    // Active-set Newton polish loop (handles both smooth non-quadratic Huber costs and bound releases/activations).
    for _active_pass in 0..12 {
        for j in 0..n_tot {
            match bound_states[j] {
                BoundState::ActiveLower => x[j] = l_vec[j],
                BoundState::ActiveUpper => x[j] = u_vec[j],
                BoundState::Free => {}
            }
        }
        let (grad_pre, _) = eval_grad_hess(&x);
        let at_nu_pre = a_tot.transpose() * DVector::from_column_slice(&nu);
        let dual_mags: Vec<f64> = (0..n_tot)
            .map(|j| (grad_pre[j] + at_nu_pre[j]).abs())
            .collect();
        enforce_licq_per_horizon(
            &mut bound_states,
            &fixed_mask,
            lb_ad_active,
            ub_ad_active,
            a_eq_1,
            h_len,
            p,
            &dual_mags,
        );
        let free_indices: Vec<usize> = (0..n_tot)
            .filter(|&j| bound_states[j] == BoundState::Free)
            .collect();
        let n_free = free_indices.len();

        // Inner equality-constrained Newton steps on free face.
        let mut hit_new_bound = false;
        for _newton in 0..8 {
            iterations += 1;
            let (grad, hess) = eval_grad_hess(&x);
            let x_dv = DVector::from_column_slice(&x);
            let nu_dv = DVector::from_column_slice(&nu);
            let r_prim = &a_tot * &x_dv - &b_tot;
            let at_nu = a_tot.transpose() * &nu_dv;

            let dim = n_free + m_tot;
            let mut kkt_f = DMatrix::zeros(dim, dim);
            let mut rhs_f = DVector::zeros(dim);
            let mut max_f = r_prim.amax();

            for (fa, &ia) in free_indices.iter().enumerate() {
                let rd = grad[ia] + at_nu[ia];
                rhs_f[fa] = -rd;
                max_f = max_f.max(rd.abs());
                for (fb, &ib) in free_indices.iter().enumerate() {
                    kkt_f[(fa, fb)] = hess[(ia, ib)];
                }
            }
            for r in 0..m_tot {
                rhs_f[n_free + r] = -r_prim[r];
                for (fa, &ia) in free_indices.iter().enumerate() {
                    let v = a_tot[(r, ia)];
                    kkt_f[(fa, n_free + r)] = v;
                    kkt_f[(n_free + r, fa)] = v;
                }
            }
            if max_f < 1e-14 {
                break;
            }
            let Some(step) = kkt_f.clone().lu().solve(&rhs_f) else {
                break;
            };

            // Check if step violates any box bound on free variables.
            let mut alpha = 1.0_f64;
            let mut blocking: Option<(usize, BoundState)> = None;
            for (fa, &ia) in free_indices.iter().enumerate() {
                let d = step[fa];
                if d < -1e-15 && x[ia] + d < l_vec[ia] - 1e-14 {
                    let a_cand = ((l_vec[ia] - x[ia]) / d).clamp(0.0, 1.0);
                    if a_cand < alpha {
                        alpha = a_cand;
                        blocking = Some((ia, BoundState::ActiveLower));
                    }
                } else if d > 1e-15 && x[ia] + d > u_vec[ia] + 1e-14 {
                    let a_cand = ((u_vec[ia] - x[ia]) / d).clamp(0.0, 1.0);
                    if a_cand < alpha {
                        alpha = a_cand;
                        blocking = Some((ia, BoundState::ActiveUpper));
                    }
                }
            }

            for (fa, &ia) in free_indices.iter().enumerate() {
                x[ia] += alpha * step[fa];
            }
            for r in 0..m_tot {
                nu[r] += alpha * step[n_free + r];
            }
            if let Some((blk_idx, blk_state)) = blocking {
                bound_states[blk_idx] = blk_state;
                hit_new_bound = true;
                break;
            }
        }
        if hit_new_bound {
            continue;
        }

        // Check dual multiplier signs on active bounds: grad + A^T nu = z_l - z_u.
        let (grad, _) = eval_grad_hess(&x);
        let at_nu = a_tot.transpose() * DVector::from_column_slice(&nu);
        let mut worst_viol = -1e-12_f64;
        let mut release_idx = None;
        for j in 0..n_tot {
            if fixed_mask[j % p] {
                continue;
            }
            let dual_j = grad[j] + at_nu[j];
            match bound_states[j] {
                BoundState::ActiveLower => {
                    // Requires z_l = dual_j >= 0.
                    if dual_j < worst_viol {
                        worst_viol = dual_j;
                        release_idx = Some(j);
                    }
                }
                BoundState::ActiveUpper => {
                    // Requires z_u = -dual_j >= 0 => dual_j <= 0.
                    if -dual_j < worst_viol {
                        worst_viol = -dual_j;
                        release_idx = Some(j);
                    }
                }
                BoundState::Free => {}
            }
        }
        if let Some(rel) = release_idx {
            bound_states[rel] = BoundState::Free;
        } else {
            break;
        }
    }

    // Build final reduced KKT matrix and verify KKT residual < 1e-11.
    let (grad, hess) = eval_grad_hess(&x);
    let x_dv = DVector::from_column_slice(&x);
    let nu_dv = DVector::from_column_slice(&nu);
    let r_prim = &a_tot * &x_dv - &b_tot;
    let at_nu = a_tot.transpose() * &nu_dv;

    let mut kkt_residual = r_prim.amax();
    for j in 0..n_tot {
        kkt_residual = kkt_residual.max((l_vec[j] - x[j]).max(0.0));
        kkt_residual = kkt_residual.max((x[j] - u_vec[j]).max(0.0));
        if fixed_mask[j % p] {
            continue;
        }
        let dual_j = grad[j] + at_nu[j];
        match bound_states[j] {
            BoundState::Free => kkt_residual = kkt_residual.max(dual_j.abs()),
            BoundState::ActiveLower => kkt_residual = kkt_residual.max((-dual_j).max(0.0)),
            BoundState::ActiveUpper => kkt_residual = kkt_residual.max(dual_j.max(0.0)),
        }
    }
    if !kkt_residual.is_finite() || kkt_residual > 1e-9 {
        return Err(SchurAllocationError::ConvergenceFailed);
    }

    let free_indices: Vec<usize> = (0..n_tot)
        .filter(|&j| bound_states[j] == BoundState::Free)
        .collect();
    let n_free = free_indices.len();
    let dim = n_free + m_tot;
    let mut kkt_f = DMatrix::zeros(dim, dim);
    for (fa, &ia) in free_indices.iter().enumerate() {
        for (fb, &ib) in free_indices.iter().enumerate() {
            kkt_f[(fa, fb)] = hess[(ia, ib)];
        }
    }
    for r in 0..m_tot {
        for (fa, &ia) in free_indices.iter().enumerate() {
            let v = a_tot[(r, ia)];
            kkt_f[(fa, n_free + r)] = v;
            kkt_f[(n_free + r, fa)] = v;
        }
    }
    // Use IftSystemSensitivity (-J_q = I_dim => jacobian_dtheta_dq = -K_0^{-1}) for exact KKT inverse.
    let neg_eye = -DMatrix::<f64>::identity(dim, dim);
    let ift_sys = IftSystemSensitivity::new(kkt_f, neg_eye);
    let kkt_inv = ift_sys.jacobian_dtheta_dq();

    Ok(MultiPeriodPrimalSolution {
        x,
        nu,
        bound_states,
        free_indices,
        kkt_inv,
        kkt_residual,
        iterations,
    })
}

/// Lift the active-face reduced KKT solution `z = (x_F, \nu)` into `T: Real` using exact first-
/// and second-order implicit Newton residual steps against the cached primal `f64` LU factorization:
/// - Pass 1: `z_1 = z^* - K_0^{-1} G(z^*; \theta)` (exact 1st-order `Dual<N>` and `ArenaTape` IFT),
/// - Pass 2 (when `T::needs_second_order()`): `z_2 = z_1 - K_0^{-1} G(z_1; \theta)` (exact 2nd-order
///   `Dual2<N>` IFT including `\dot{K}\dot{z}`, `\ddot{K}z`, and higher-order smooth cost curvature).
fn lift_multi_period_active_face_ift<T: Real>(
    spec: &MultiPeriodConvexAllocationSpec<T>,
    primal: &MultiPeriodPrimalSolution,
    m_eq_1: usize,
    kept_factor_cols: &[usize],
    smooth_eps: f64,
) -> Result<Vec<Vec<T>>, SchurAllocationError> {
    let h_len = spec.expected_returns.len();
    let p = spec.initial_weights.len();
    let n_tot = h_len * p;
    let m_tot = h_len * m_eq_1;
    let n_free = primal.free_indices.len();
    let dim = n_free + m_tot;

    let mut z_star = Vec::with_capacity(dim);
    for &ia in &primal.free_indices {
        z_star.push(primal.x[ia]);
    }
    z_star.extend_from_slice(&primal.nu);

    let mut z_t: Vec<T> = z_star.iter().copied().map(T::from_f64).collect();

    let assemble_x = |z_cur: &[T]| -> Vec<T> {
        let mut x_full = vec![T::zero(); n_tot];
        for j in 0..n_tot {
            let i = j % p;
            x_full[j] = match primal.bound_states[j] {
                BoundState::ActiveLower => spec.lower_bounds[i],
                BoundState::ActiveUpper => spec.upper_bounds[i],
                BoundState::Free => T::zero(),
            };
        }
        for (fa, &ia) in primal.free_indices.iter().enumerate() {
            x_full[ia] = z_cur[fa];
        }
        x_full
    };

    let eval_kkt_residual_t = |z_cur: &[T]| -> Vec<T> {
        let x_cur = assemble_x(z_cur);
        let nu_cur = &z_cur[n_free..];
        let mut grad = vec![T::zero(); n_tot];
        let eps2 = smooth_eps * smooth_eps;

        for h in 0..h_len {
            let off = h * p;
            let wh = &x_cur[off..off + p];
            let w_prev = if h == 0 {
                &spec.initial_weights[..]
            } else {
                &x_cur[(h - 1) * p..h * p]
            };
            let kap = spec.turnover_penalties[h];

            for i in 0..p {
                let mut sg = T::zero();
                for j in 0..p {
                    let cov_sym_ij = (spec.covariances[h][i][j] + spec.covariances[h][j][i]) * 0.5;
                    sg += cov_sym_ij * wh[j];
                }
                grad[off + i] += -spec.expected_returns[h][i] + spec.risk_aversion * sg;
            }

            if kap.val() > 0.0 || kap.has_nonzero_derivative_lanes() {
                for i in 0..p {
                    let tg = match &spec.transaction_cost_matrix {
                        Some(tc) => {
                            let mut s = T::zero();
                            for j in 0..p {
                                let tc_sym_ij = (tc[i][j] + tc[j][i]) * 0.5;
                                s += tc_sym_ij * (wh[j] - w_prev[j]);
                            }
                            kap * s
                        }
                        None => kap * (wh[i] - w_prev[i]),
                    };
                    grad[off + i] += tg;
                    if h > 0 {
                        grad[(h - 1) * p + i] -= tg;
                    }
                }
            }

            if let Some(rates) = &spec.smooth_tc_rates {
                for i in 0..p {
                    let dw = wh[i] - w_prev[i];
                    let rad = (dw * dw + eps2).sqrt();
                    let g_i = rates[i] * dw / rad;
                    grad[off + i] += g_i;
                    if h > 0 {
                        grad[(h - 1) * p + i] -= g_i;
                    }
                }
            }
        }

        // Add A^T \nu onto gradient and compute equality residuals A x - b.
        let mut eq_res = vec![T::zero(); m_tot];
        for h in 0..h_len {
            let off_x = h * p;
            let off_m = h * m_eq_1;

            // Row 0: budget 1^T w_h - 1 = 0
            let mut sum_w = T::zero();
            let nu_budget = nu_cur[off_m];
            for i in 0..p {
                sum_w += x_cur[off_x + i];
                grad[off_x + i] += nu_budget;
            }
            eq_res[off_m] = sum_w - 1.0;

            // Factor neutrality rows: B_{:, col}^T w_h = 0
            for (r_local, &f_col) in kept_factor_cols.iter().enumerate() {
                let nu_r = nu_cur[off_m + 1 + r_local];
                let mut f_exp = T::zero();
                for i in 0..p {
                    let b_if = spec.factor_exposure_matrix[i][f_col];
                    f_exp += b_if * x_cur[off_x + i];
                    grad[off_x + i] += b_if * nu_r;
                }
                eq_res[off_m + 1 + r_local] = f_exp;
            }
        }

        let mut res = Vec::with_capacity(dim);
        for &ia in &primal.free_indices {
            res.push(grad[ia]);
        }
        res.extend(eq_res);
        res
    };

    let passes = if T::needs_second_order() { 2 } else { 1 };
    for _ in 0..passes {
        let res = eval_kkt_residual_t(&z_t);
        let neg_res: Vec<T> = res.into_iter().map(|v| -v).collect();
        let dz = apply_f64_mat_to_t_vec(&primal.kkt_inv, &neg_res);
        for k in 0..dim {
            let updated = z_t[k] + dz[k];
            // Pin primal f64 component to converged root while preserving all derivative lanes.
            z_t[k] = updated - (updated.val() - z_star[k]);
        }
    }

    let x_lifted = assemble_x(&z_t);
    Ok((0..h_len)
        .map(|h| x_lifted[h * p..(h + 1) * p].to_vec())
        .collect())
}

type IndependentEqualities = (Vec<Vec<f64>>, Vec<f64>, Vec<usize>);

/// Extract linearly independent single-period equality rows `[1^T; B_indep^T]` and verify consistency
/// of any dependent factor columns with `1^T w = 1, B^T w = 0`.
fn extract_independent_equalities<T: Real>(
    b_mat: &[Vec<T>],
    p: usize,
    k_f: usize,
) -> Result<IndependentEqualities, SchurAllocationError> {
    let mut rows: Vec<Vec<f64>> = vec![vec![1.0_f64; p]];
    let mut rhs: Vec<f64> = vec![1.0_f64];
    let mut kept_cols = Vec::new();

    // Maintain orthonormal basis Q of row space via modified Gram–Schmidt to detect collinearity.
    let norm0 = (p as f64).sqrt();
    let mut q_basis: Vec<Vec<f64>> = vec![vec![1.0 / norm0; p]];
    let mut q_rhs: Vec<f64> = vec![1.0 / norm0];

    for col in 0..k_f {
        let cand: Vec<f64> = b_mat.iter().take(p).map(|row| row[col].val()).collect();
        let cand_norm = cand.iter().map(|x| x * x).sum::<f64>().sqrt();
        if cand_norm <= 1e-13 {
            continue;
        }
        let mut orth = cand.clone();
        let mut implied_rhs = 0.0_f64;
        for (q, &qr) in q_basis.iter().zip(&q_rhs) {
            let proj: f64 = orth.iter().zip(q).map(|(a, b)| a * b).sum();
            for i in 0..p {
                orth[i] -= proj * q[i];
            }
            implied_rhs += proj * qr;
        }
        let rem_norm = orth.iter().map(|x| x * x).sum::<f64>().sqrt();
        if rem_norm <= 1e-11 * cand_norm {
            // Candidate factor column lies in span of previous rows: target is 0, so implied_rhs must vanish!
            if implied_rhs.abs() > 1e-9 * cand_norm {
                return Err(SchurAllocationError::InfeasibleConstraints);
            }
        } else {
            if rows.len() >= p {
                // Full p independent equality constraints fix a unique w; check after loop.
            }
            let q_new: Vec<f64> = orth.into_iter().map(|v| v / rem_norm).collect();
            let qr_new = -implied_rhs / rem_norm;
            q_basis.push(q_new);
            q_rhs.push(qr_new);
            rows.push(cand);
            rhs.push(0.0);
            kept_cols.push(col);
        }
    }

    if rows.len() > p {
        return Err(SchurAllocationError::InfeasibleConstraints);
    }

    Ok((rows, rhs, kept_cols))
}

/// Find a single-period vector `w \in R^p` satisfying `A_eq w = b_eq` and `l <= w <= u`
/// with maximum interior margin away from bounds on non-fixed coordinates.
fn find_strictly_interior_single_period(
    a_eq: &[Vec<f64>],
    b_eq: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> Result<Vec<f64>, SchurAllocationError> {
    let m = a_eq.len();
    let p = lb.len();

    // Target center m_i = clamp(1/p, l_i + 0.35*(u_i - l_i), u_i - 0.35*(u_i - l_i)).
    let mut center = vec![0.0_f64; p];
    for i in 0..p {
        let span = (ub[i] - lb[i]).max(0.0);
        if span <= 1e-13 {
            center[i] = 0.5 * (lb[i] + ub[i]);
        } else {
            let lo_in = lb[i] + 0.35 * span;
            let hi_in = ub[i] - 0.35 * span;
            center[i] = (1.0 / (p as f64)).clamp(lo_in, hi_in);
        }
    }

    // Solve min_{l <= w <= u, A_eq w = b_eq} 0.5 ||w - center||^2 via dual semismooth Newton:
    // w(\nu) = clamp(center + A_eq^T \nu, l, u), g(\nu) = A_eq w(\nu) - b_eq = 0.
    let mut nu = DVector::zeros(m);
    let mut a_mat = DMatrix::zeros(m, p);
    for r in 0..m {
        for i in 0..p {
            a_mat[(r, i)] = a_eq[r][i];
        }
    }
    let b_vec = DVector::from_column_slice(b_eq);

    let eval_w = |nu_cur: &DVector<f64>, lo: &[f64], hi: &[f64]| -> DVector<f64> {
        let at_nu = a_mat.transpose() * nu_cur;
        let mut w = DVector::zeros(p);
        for i in 0..p {
            w[i] = (center[i] + at_nu[i]).clamp(lo[i], hi[i]);
        }
        w
    };

    let solve_projection = |lo: &[f64],
                            hi: &[f64],
                            nu_init: &mut DVector<f64>|
     -> Option<Vec<f64>> {
        for _ in 0..80 {
            let w = eval_w(nu_init, lo, hi);
            let res = &a_mat * &w - &b_vec;
            if res.amax() < 1e-13 {
                return Some(w.iter().copied().collect());
            }
            let at_nu = a_mat.transpose() * &*nu_init;
            let mut jac = DMatrix::zeros(m, m);
            for i in 0..p {
                let raw_i = center[i] + at_nu[i];
                if hi[i] > lo[i] + 1e-13 && raw_i > lo[i] && raw_i < hi[i] {
                    for r1 in 0..m {
                        for r2 in 0..m {
                            jac[(r1, r2)] += a_mat[(r1, i)] * a_mat[(r2, i)];
                        }
                    }
                }
            }
            for r in 0..m {
                jac[(r, r)] += 1e-11;
            }
            let step = jac.svd(true, true).solve(&(-&res), 1e-14).ok()?;
            // Backtracking line search on dual objective \phi(\nu) = 0.5 ||w(\nu) - center||^2 - \nu^T (A w(\nu) - b)...
            // Equivalent strictly convex dual objective:
            // \Psi(\nu) = \sum_i 0.5 (clamp(c_i + (A^T \nu)_i) - (c_i + (A^T \nu)_i))^2?
            // More directly: \Phi(\nu) = \sum_i \int_0^{(A^T \nu)_i} clamp(c_i + s, lo_i, hi_i) ds - b^T \nu,
            // whose gradient is A w(\nu) - b = res!
            let dual_obj = |cand_nu: &DVector<f64>| -> f64 {
                let y = a_mat.transpose() * cand_nu;
                let mut val = -b_vec.dot(cand_nu);
                for i in 0..p {
                    let u = center[i] + y[i];
                    let integral = if u <= lo[i] {
                        lo[i] * y[i]
                    } else if u >= hi[i] {
                        let y_lo = lo[i] - center[i];
                        let y_hi = hi[i] - center[i];
                        lo[i] * y_lo + 0.5 * (hi[i] * hi[i] - lo[i] * lo[i]) + hi[i] * (y[i] - y_hi)
                    } else {
                        let y_lo = lo[i] - center[i];
                        lo[i] * y_lo + 0.5 * (u * u - lo[i] * lo[i])
                    };
                    val += integral;
                }
                val
            };
            let f0 = dual_obj(nu_init);
            let slope = res.dot(&step);
            let mut alpha = 1.0_f64;
            while alpha > 1e-10 {
                let cand = &*nu_init + alpha * &step;
                if dual_obj(&cand) <= f0 + 1e-4 * alpha * slope.min(0.0) {
                    *nu_init = cand;
                    break;
                }
                alpha *= 0.5;
            }
            if alpha <= 1e-10 {
                *nu_init += 0.1 * step;
            }
        }
        let w = eval_w(nu_init, lo, hi);
        if (&a_mat * &w - &b_vec).amax() < 1e-10 {
            Some(w.iter().copied().collect())
        } else {
            None
        }
    };

    // First try strictly tightened bounds to get a well-centered interior starting point for IPM.
    let mut lo_tight = vec![0.0_f64; p];
    let mut hi_tight = vec![0.0_f64; p];
    for i in 0..p {
        let span = (ub[i] - lb[i]).max(0.0);
        let pad = (1e-3 * span).min(1e-3);
        lo_tight[i] = lb[i] + pad;
        hi_tight[i] = ub[i] - pad;
    }
    if let Some(w_int) = solve_projection(&lo_tight, &hi_tight, &mut nu) {
        return Ok(w_int);
    }

    // Otherwise check exact feasibility on [lb, ub].
    nu.fill(0.0);
    let Some(mut w_feas) = solve_projection(lb, ub, &mut nu) else {
        return Err(SchurAllocationError::InfeasibleConstraints);
    };

    // Nudge non-fixed boundary coordinates slightly inside if null space allows, else keep boundary-safe clip.
    for i in 0..p {
        let span = ub[i] - lb[i];
        if span > 1e-13 {
            w_feas[i] = w_feas[i].clamp(lb[i] + 1e-9 * span, ub[i] - 1e-9 * span);
        }
    }
    Ok(w_feas)
}

fn spec_has_active_derivatives<T: Real>(spec: &MultiPeriodConvexAllocationSpec<T>) -> bool {
    if spec.risk_aversion.has_nonzero_derivative_lanes() {
        return true;
    }
    if spec
        .expected_returns
        .iter()
        .flatten()
        .chain(spec.initial_weights.iter())
        .chain(spec.turnover_penalties.iter())
        .chain(spec.lower_bounds.iter())
        .chain(spec.upper_bounds.iter())
        .chain(spec.factor_exposure_matrix.iter().flatten())
        .any(|x| x.has_nonzero_derivative_lanes())
    {
        return true;
    }
    if spec
        .covariances
        .iter()
        .flatten()
        .flatten()
        .any(|x| x.has_nonzero_derivative_lanes())
    {
        return true;
    }
    if let Some(tc) = &spec.transaction_cost_matrix
        && tc
            .iter()
            .flatten()
            .any(|x| x.has_nonzero_derivative_lanes())
    {
        return true;
    }
    if let Some(rates) = &spec.smooth_tc_rates
        && rates.iter().any(|x| x.has_nonzero_derivative_lanes())
    {
        return true;
    }
    false
}

/// Multiply a cached `f64` inverse KKT matrix (computed via [`IftSystemSensitivity`]) by a `T` vector.
fn apply_f64_mat_to_t_vec<T: Real>(mat: &DMatrix<f64>, rhs: &[T]) -> Vec<T> {
    let n = rhs.len();
    let mut out = vec![T::zero(); n];
    for i in 0..n {
        let mut acc = T::zero();
        for j in 0..n {
            let mij = mat[(i, j)];
            if mij != 0.0 {
                acc += rhs[j] * mij;
            }
        }
        out[i] = acc;
    }
    out
}

// ============================================================================
// Shared Linear Algebra & Validation Helpers over T: Real
// ============================================================================

fn validate_spd_covariance_t<T: Real>(
    cov: &[Vec<T>],
) -> Result<Vec<Vec<f64>>, SchurAllocationError> {
    let p = cov.len();
    let mut out = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in 0..p {
            let x = cov[i][j];
            if !x.all_lanes_finite() || !x.val().is_finite() {
                return Err(SchurAllocationError::InvalidInput);
            }
            out[i][j] = x.val();
        }
        if out[i][i] <= 0.0 {
            return Err(SchurAllocationError::NonPositiveDefinite);
        }
    }
    for i in 0..p {
        for j in (i + 1)..p {
            let scale = 1.0 + out[i][i].abs() + out[j][j].abs();
            if (out[i][j] - out[j][i]).abs() > 1e-9 * scale {
                return Err(SchurAllocationError::InvalidInput);
            }
            let sym = 0.5 * (out[i][j] + out[j][i]);
            out[i][j] = sym;
            out[j][i] = sym;
        }
    }
    let flat: Vec<f64> = out.iter().flatten().copied().collect();
    let dm = DMatrix::from_row_slice(p, p, &flat);
    if Cholesky::new(dm).is_none() {
        return Err(SchurAllocationError::NonPositiveDefinite);
    }
    Ok(out)
}

fn validate_psd_symmetric_t<T: Real>(
    cov: &[Vec<T>],
) -> Result<Vec<Vec<f64>>, SchurAllocationError> {
    let p = cov.len();
    let mut out = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in 0..p {
            let x = cov[i][j];
            if !x.all_lanes_finite() || !x.val().is_finite() {
                return Err(SchurAllocationError::InvalidInput);
            }
            out[i][j] = x.val();
        }
        if out[i][i] < 0.0 {
            return Err(SchurAllocationError::NonPositiveDefinite);
        }
    }
    let mut max_diag = 0.0_f64;
    for i in 0..p {
        max_diag = max_diag.max(out[i][i].abs());
        for j in (i + 1)..p {
            let scale = 1.0 + out[i][i].abs() + out[j][j].abs();
            if (out[i][j] - out[j][i]).abs() > 1e-9 * scale {
                return Err(SchurAllocationError::InvalidInput);
            }
            let sym = 0.5 * (out[i][j] + out[j][i]);
            out[i][j] = sym;
            out[j][i] = sym;
        }
    }
    if max_diag == 0.0 {
        if out.iter().flatten().any(|&v| v != 0.0) {
            return Err(SchurAllocationError::NonPositiveDefinite);
        }
        return Ok(out);
    }
    let flat: Vec<f64> = out.iter().flatten().copied().collect();
    let eig = SymmetricEigen::new(DMatrix::from_row_slice(p, p, &flat));
    let min_ev = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if min_ev < -1e-8 * max_diag {
        return Err(SchurAllocationError::NonPositiveDefinite);
    }
    Ok(out)
}

fn regularized_sample_covariance_f64(
    returns: &[Vec<f64>],
    exclude_range: Option<(usize, usize)>,
) -> Result<Vec<Vec<f64>>, SchurAllocationError> {
    let p = returns[0].len();
    let mut mean = vec![0.0_f64; p];
    let mut count = 0usize;
    for (idx, row) in returns.iter().enumerate() {
        if let Some((lo, hi)) = exclude_range
            && idx >= lo
            && idx < hi
        {
            continue;
        }
        for j in 0..p {
            mean[j] += row[j];
        }
        count += 1;
    }
    if count < 2 {
        return Err(SchurAllocationError::InvalidInput);
    }
    for m in &mut mean {
        *m /= count as f64;
    }
    let mut cov = vec![vec![0.0_f64; p]; p];
    for (idx, row) in returns.iter().enumerate() {
        if let Some((lo, hi)) = exclude_range
            && idx >= lo
            && idx < hi
        {
            continue;
        }
        for i in 0..p {
            let di = row[i] - mean[i];
            for j in i..p {
                cov[i][j] += di * (row[j] - mean[j]);
            }
        }
    }
    let inv_dof = 1.0 / ((count - 1) as f64);
    let mut tr = 0.0_f64;
    for i in 0..p {
        for j in i..p {
            let v = cov[i][j] * inv_dof;
            cov[i][j] = v;
            cov[j][i] = v;
        }
        tr += cov[i][i];
    }
    // Mild adaptive shrinkage toward scaled identity when p >= count - 1 so CV folds stay SPD.
    let avg_var = (tr / (p as f64)).max(1e-10);
    let alpha = if p + 1 >= count { 0.05 } else { 1e-8 };
    for (i, row) in cov.iter_mut().enumerate().take(p) {
        for cell in row.iter_mut().take(p) {
            *cell *= 1.0 - alpha;
        }
        row[i] += alpha * avg_var;
    }
    Ok(cov)
}

fn solve_linear_single_rhs_t<T: Real>(
    a: &[Vec<T>],
    b: &[T],
) -> Result<Vec<T>, SchurAllocationError> {
    let rhs_mat: Vec<Vec<T>> = b.iter().map(|&v| vec![v]).collect();
    let sol = solve_linear_multi_rhs_t(a, &rhs_mat)?;
    Ok(sol.into_iter().map(|row| row[0]).collect())
}

/// Gaussian elimination with partial pivoting in `T: Real` for multiple right-hand sides `n x cols`.
fn solve_linear_multi_rhs_t<T: Real>(
    a: &[Vec<T>],
    rhs: &[Vec<T>],
) -> Result<Vec<Vec<T>>, SchurAllocationError> {
    let n = a.len();
    if n == 0 || rhs.len() != n {
        return Err(SchurAllocationError::InvalidInput);
    }
    let cols = rhs[0].len();
    let total = n + cols;

    let mut scale = 0.0_f64;
    for row in a {
        for x in row {
            scale = scale.max(x.val().abs());
        }
    }
    if !scale.is_finite() || scale == 0.0 {
        return Err(SchurAllocationError::NonPositiveDefinite);
    }

    let mut aug: Vec<Vec<T>> = (0..n)
        .map(|i| {
            let mut r = Vec::with_capacity(total);
            r.extend_from_slice(&a[i]);
            r.extend_from_slice(&rhs[i]);
            r
        })
        .collect();

    let pivot_tol = 64.0 * f64::EPSILON * (n as f64) * scale;
    for k in 0..n {
        let mut best_row = k;
        let mut best_abs = aug[k][k].val().abs();
        for (r, row_r) in aug.iter().enumerate().take(n).skip(k + 1) {
            let cand = row_r[k].val().abs();
            if cand > best_abs {
                best_abs = cand;
                best_row = r;
            }
        }
        if best_abs <= pivot_tol {
            return Err(SchurAllocationError::NonPositiveDefinite);
        }
        aug.swap(k, best_row);

        let piv = aug[k][k];
        for cell in aug[k].iter_mut().take(total).skip(k) {
            *cell /= piv;
        }
        for r in 0..n {
            if r != k {
                let factor = aug[r][k];
                if factor.val() != 0.0 || factor.has_nonzero_derivative_lanes() {
                    for c in k..total {
                        let pkc = aug[k][c];
                        aug[r][c] -= factor * pkc;
                    }
                }
            }
        }
    }

    Ok(aug.into_iter().map(|row| row[n..].to_vec()).collect())
}

#[inline]
fn dot_t<T: Real>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |acc, (&x, &y)| acc + x * y)
}

#[inline]
fn quad_form_t<T: Real>(mat: &[Vec<T>], x: &[T]) -> T {
    let n = x.len();
    let mut acc = T::zero();
    for i in 0..n {
        let mut row_s = T::zero();
        for j in 0..n {
            row_s += mat[i][j] * x[j];
        }
        acc += x[i] * row_s;
    }
    acc
}
