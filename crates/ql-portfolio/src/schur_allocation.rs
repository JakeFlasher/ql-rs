//! Schur-complement hierarchical minimum variance (`HMV`), Sherman–Morrison Vecchia knot
//! nested clustered optimization (`NCO`), and multi-period constrained convex portfolio allocation.
//!
//! References:
//! - Cotton, P. (2024). "Schur Complementary Allocation: Unifying Hierarchical Risk Parity and
//!   Minimum Variance." (`arXiv:2411.05807`, `arXiv:2609.21271`, `arXiv:2606.14798`).
//! - Boyd, S., Busseti, E., Diamond, S., Kahn, R. N., Koh, K., Nystrup, P., & Speth, J. (2017).
//!   "Multi-Period Trading via Convex Optimization." *Foundations and Trends in Optimization*, 3(1).

use crate::smrc_and_multistate_npv::abs_ad;
use nalgebra::{Cholesky, DMatrix, DVector};
use ql_ad::{IftSystemSensitivity, Real, ScaledJetCoeff, TapeScope};
use ql_math::sample_moments::OrderedRiskSum;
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
    /// Off-diagonal damping `\gamma \in [0, 1]`. Scaling the cross
    /// blocks before elimination scales the Schur correction by `\gamma^2`.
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
/// At `\gamma = 0` and `u = 1`, each split uses inverse variances of the recursively
/// allocated child portfolios. At `\gamma = 1`, exact Schur-complement block elimination and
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
    if !spec.gamma.all_lanes_finite() || !(0.0..=1.0).contains(&spec.gamma.val()) {
        return Err(SchurAllocationError::InvalidInput);
    }
    let cov_f64 = validated_covariance(&spec.covariance, false)?;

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
    // Congruence by a frozen diagonal leaves each subspace projection
    // unchanged in the original coordinates. Use it when an asset would
    // otherwise overwhelm a smaller pivot or even the symmetric sum.
    let diag = (0..p).map(|i| cov_f64[i][i]);
    let peak = diag.clone().fold(0., f64::max);
    let equilibrate = !(1e-60..=1e60).contains(&peak) || diag.clone().any(|d| d / peak < 1e-10);
    let units: Vec<_> = diag
        .map(|d| if equilibrate { d.sqrt() } else { 1. })
        .collect();
    let mut perm_cov = vec![vec![T::zero(); p]; p];
    let mut perm_u = vec![T::zero(); p];
    for (i, &a) in seriated_order.iter().enumerate() {
        let scale = |x: T, b: usize| {
            if equilibrate {
                x / units[a].min(units[b]) / units[a].max(units[b])
            } else {
                x
            }
        };
        perm_u[i] = if equilibrate {
            u_vec[a] / units[a]
        } else {
            u_vec[a]
        };
        perm_cov[i][i] = scale(spec.covariance[a][a], a);
        for (j, &b) in seriated_order[..i].iter().enumerate() {
            let sym = (scale(spec.covariance[a][b], b) + scale(spec.covariance[b][a], b)) * 0.5;
            perm_cov[i][j] = sym;
            perm_cov[j][i] = sym;
        }
    }

    // At full coupling the exact solve also retains sensitivities when an
    // entire child portfolio vanishes. A live gamma still needs the recursion.
    let d_perm = if spec.gamma.val() == 1. && !spec.gamma.has_nonzero_derivative_lanes() {
        solve_linear_single_rhs_t(&perm_cov, &perm_u)?
    } else {
        hmv_schur_subspace_recurse(&tree, &perm_cov, &perm_u, spec.gamma)?
    };

    let mut unnormalized_root_vector = vec![T::zero(); p];
    for (pos, &orig) in seriated_order.iter().enumerate() {
        unnormalized_root_vector[orig] = if equilibrate {
            d_perm[pos] / units[orig]
        } else {
            d_perm[pos]
        };
    }

    let signal_scale = unnormalized_root_vector
        .iter()
        .map(|x| x.val().abs())
        .fold(0., f64::max);
    let unit = crate::allocation::extreme_unit(signal_scale);
    let normalized = |v: T| if unit == 1. { v } else { v / unit };
    let budget_denom = unnormalized_root_vector
        .iter()
        .fold(T::zero(), |a, &b| a + normalized(b));
    if !budget_denom.all_lanes_finite() || budget_denom.val().abs() <= 1e-14 * (signal_scale / unit)
    {
        return Err(SchurAllocationError::InfeasibleConstraints);
    }

    let weights: Vec<T> = unnormalized_root_vector
        .iter()
        .map(|&v| normalized(v) / budget_denom)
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

    // Fit both covariance and clustering on the training rows of each
    // fold. Keep that hierarchy fixed across all candidate gamma values.
    let n_folds = if n_obs <= 20 { n_obs } else { 10 };
    let mut folds = Vec::with_capacity(n_folds);
    for fold in 0..n_folds {
        let start = (fold * n_obs) / n_folds;
        let end = ((fold + 1) * n_obs) / n_folds;
        let covariance = training_covariance(returns, start, end)?;
        let tree = build_hmv_tree(&covariance, linkage)?;
        let spec = HierarchicalMinimumVarianceSpec {
            covariance,
            signal: None,
            gamma: 0.,
            tree: Some(tree),
            linkage,
        };
        folds.push((&returns[start..end], spec));
    }

    // One common unit for comparing out-of-sample variances. It never
    // enters a training covariance or the construction of a fold's tree.
    // A common cash offset has no effect on a fully invested book's
    // variance. Remove it before the dot, avoiding amplification of a
    // one-ulp budget error by an arbitrarily large common return.
    let mut anchor = returns[0][0];
    let mut score_unit = returns
        .iter()
        .flatten()
        .map(|x| (x - anchor).abs())
        .fold(f64::MIN_POSITIVE, f64::max);
    if !score_unit.is_finite() {
        anchor = 0.;
        score_unit = f64::MAX;
    }
    let mut eval_oos_var = |gamma: f64| -> Result<f64, SchurAllocationError> {
        let mut oos_returns = Vec::with_capacity(n_obs);
        for (held_out, spec) in &mut folds {
            spec.gamma = gamma;
            let rep = solve_hierarchical_minimum_variance(spec)?;
            for row in *held_out {
                let r_p: f64 = row
                    .iter()
                    .zip(&rep.weights)
                    .map(|(r, w)| ((r - anchor) / score_unit) * w)
                    .sum();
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

/// Recursive Schur reduction on contiguous leaf subtrees. Each child
/// eliminates its sibling, then supplies one direction for the parent solve.
fn hmv_schur_subspace_recurse<T: Real>(
    node: &HmvTreeNode,
    cov: &[Vec<T>],
    rhs: &[T],
    gamma: T,
) -> Result<Vec<T>, SchurAllocationError> {
    let HmvTreeNode::Internal { left, right } = node else {
        return Ok(vec![rhs[0] / cov[0][0]]);
    };
    let n = cov.len();
    let split = left.leaves().len();
    let child =
        |subtree: &HmvTreeNode, own: std::ops::Range<usize>, other: std::ops::Range<usize>| {
            // A singleton spans its whole coordinate even when the solution is
            // exactly zero. Dropping that column would lose its sensitivity.
            if own.len() == 1 {
                return Ok(vec![T::one()]);
            }
            let mut a: Vec<_> = cov[own.clone()]
                .iter()
                .map(|r| r[own.clone()].to_vec())
                .collect();
            let mut b = rhs[own.clone()].to_vec();
            if gamma.val() != 0. || gamma.has_nonzero_derivative_lanes() {
                // Solve D X = [C, r_D] once, then form A - γ² B D⁻¹ C and r_A - γ B D⁻¹ r_D.
                let d: Vec<_> = cov[other.clone()]
                    .iter()
                    .map(|r| r[other.clone()].to_vec())
                    .collect();
                let augmented: Vec<_> = other
                    .clone()
                    .map(|j| {
                        let mut row = cov[j][own.clone()].to_vec();
                        row.push(rhs[j]);
                        row
                    })
                    .collect();
                let x = solve_linear_multi_rhs_t(&d, &augmented)?;
                let g2 = gamma * gamma;
                for (i, row) in cov[own.clone()].iter().enumerate() {
                    let product = |j| {
                        row[other.clone()]
                            .iter()
                            .zip(&x)
                            .fold(T::zero(), |s, (&v, xk)| s + v * xk[j])
                    };
                    b[i] = product(own.len());
                    for (j, value) in a[i].iter_mut().enumerate() {
                        *value -= g2 * product(j);
                    }
                }
                // If r_A - γ a vanishes, its local limiting direction is a,
                // where a = B D⁻¹ r_D. Only the column scale has vanished.
                let own_rhs = &rhs[own];
                if b.iter()
                    .zip(own_rhs)
                    .any(|(x, r)| gamma.val() * x.val() != r.val())
                {
                    for (x, &r) in b.iter_mut().zip(own_rhs) {
                        *x = r - gamma * *x;
                    }
                }
            }
            let mut direction = hmv_schur_subspace_recurse(subtree, &a, &b, gamma)?;
            // Eq. (9) is invariant to independent nonzero column rescaling.
            let peak = direction.iter().map(|v| v.val().abs()).fold(0., f64::max);
            if peak > 0. {
                for x in &mut direction {
                    *x = *x / peak;
                }
            }
            Ok(direction)
        };
    let dl = child(left, 0..split, split..n)?;
    let dr = child(right, split..n, 0..split)?;
    project_two_child_subspace(cov, gamma, &dl, &dr, rhs)
}

/// Unclamped projection D (Dᵀ Σ(γ) D)⁻¹ Dᵀ r with D = blkdiag(d_L, d_R).
fn project_two_child_subspace<T: Real>(
    cov: &[Vec<T>],
    gamma: T,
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
            q_ll += d_left[i] * cov[i][j] * d_left[j];
        }
    }

    let mut q_rr = T::zero();
    let mut b_r = T::zero();
    for i in 0..n2 {
        b_r += d_right[i] * rhs[n1 + i];
        for j in 0..n2 {
            q_rr += d_right[i] * cov[n1 + i][n1 + j] * d_right[j];
        }
    }

    let mut q_lr = T::zero();
    for i in 0..n1 {
        for j in 0..n2 {
            q_lr += d_left[i] * (gamma * cov[i][n1 + j]) * d_right[j];
        }
    }

    let left_zero = q_ll.val() == 0.;
    let right_zero = q_rr.val() == 0.;
    let (alpha_l, alpha_r) = match (left_zero, right_zero) {
        (true, true) => (T::zero(), T::zero()),
        (true, false) => (T::zero(), b_r / q_rr),
        (false, true) => (b_l / q_ll, T::zero()),
        (false, false) => {
            let scale = q_ll.val().max(q_rr.val());
            q_ll = q_ll / scale;
            q_rr = q_rr / scale;
            q_lr = q_lr / scale;
            b_l = b_l / scale;
            b_r = b_r / scale;
            let det = q_ll * q_rr - q_lr * q_lr;
            if det.val() <= 0. {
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
    let distance = crate::allocation::correlation_profile_distances(cov);
    match linkage {
        HmvLinkage::Single => {
            let order = crate::allocation::single_link_order(&distance);
            HmvTreeNode::from_seriated_order(&order)
        }
        HmvLinkage::Ward => ward_forest(distance, 1)
            .pop()
            .ok_or(SchurAllocationError::InvalidInput),
    }
}

// Both the HMV dendrogram and knot NCO cut the same deterministic Ward
// tree. Maintain live node sizes and update squared distances in place.
fn ward_forest(mut d2: Vec<Vec<f64>>, k: usize) -> Vec<HmvTreeNode> {
    let mut nodes: Vec<_> = (0..d2.len())
        .map(|i| (HmvTreeNode::Leaf(i), 1usize))
        .collect();
    for x in d2.iter_mut().flatten() {
        *x *= *x;
    }
    while nodes.len() > k {
        let mut best = (0, 1, f64::INFINITY);
        for (i, row) in d2.iter().enumerate() {
            for (j, &d) in row.iter().enumerate().skip(i + 1) {
                if d < best.2 {
                    best = (i, j, d);
                }
            }
        }
        let (a, b, _) = best;
        let na = nodes[a].1 as f64;
        let nb = nodes[b].1 as f64;
        let mut merged = Vec::with_capacity(nodes.len() - 1);
        for (i, (_, count)) in nodes.iter().enumerate() {
            if i == a || i == b {
                continue;
            }
            let ni = *count as f64;
            let lw = ((na + ni) * d2[a][i] + (nb + ni) * d2[b][i] - ni * d2[a][b]) / (na + nb + ni);
            merged.push(lw.max(0.));
        }
        d2.remove(b);
        d2.remove(a);
        for (row, &value) in d2.iter_mut().zip(&merged) {
            row.remove(b);
            row.remove(a);
            row.push(value);
        }
        merged.push(0.);
        d2.push(merged);
        let (right, nr) = nodes.remove(b);
        let (left, nl) = nodes.remove(a);
        nodes.push((
            HmvTreeNode::Internal {
                left: Box::new(left),
                right: Box::new(right),
            },
            nl + nr,
        ));
    }
    nodes.into_iter().map(|(node, _)| node).collect()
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
    /// Fallback ridge as a fraction of mean diagonal variance.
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
/// All knots condition the cross-cluster covariances. Within each cluster,
/// a block solve applies the Woodbury correction for its own knots. Near-singular
/// knot correlation or a capacitance determinant at most `1e-10` triggers the ridge.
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
    let cov_f64 = validated_covariance(&spec.covariance, true)?;
    let mut signal: Vec<T> = match &spec.expected_returns {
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
            if !(1..=p).contains(&spec.num_knots) {
                return Err(SchurAllocationError::InvalidInput);
            }
            select_medoid_knots(&cov_f64, spec.num_knots)
        }
    };
    let k = knot_indices.len();

    let mut is_knot = vec![false; p];
    for &idx in &knot_indices {
        is_knot[idx] = true;
    }

    // A small positive variance has no bearing on the rank of the
    // correlation matrix. Test conditioning there before adding any ridge.
    let vol: Vec<_> = (0..p).map(|i| cov_f64[i][i].sqrt()).collect();
    let min_cap_det = vecchia_capacitance(&cov_f64, &vol, &clusters, &knot_indices, &is_knot);
    let mut use_fallback = min_cap_det <= 1e-10;

    // Solve in volatility units if the raw covariance would swamp a
    // pivot. A true rank deficiency still uses the cash-space ridge.
    let peak = (0..p).map(|i| cov_f64[i][i]).fold(0., f64::max);
    let mixed = !use_fallback && (0..p).any(|i| cov_f64[i][i] / peak < 1e-10);
    let unit = if mixed {
        1.
    } else {
        crate::allocation::extreme_unit(peak)
    };
    let cov = if mixed {
        std::borrow::Cow::Owned(
            spec.covariance
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    row.iter()
                        .enumerate()
                        .map(|(j, &x)| x / vol[i].min(vol[j]) / vol[i].max(vol[j]))
                        .collect()
                })
                .collect::<Vec<Vec<T>>>(),
        )
    } else {
        crate::allocation::normalized(&spec.covariance, unit)
    };
    let sd = |i: usize| if mixed { vol[i] } else { 1. };

    // The direction and all budgets are homogeneous in the signal.
    let one = ScaledJetCoeff::from_f64(1.);
    let exponent = signal
        .iter()
        .enumerate()
        .filter(|(_, x)| x.val() != 0.)
        .map(|(i, x)| (ScaledJetCoeff::from_f64(x.val()) / sd(i)).exp2)
        .max()
        .unwrap_or_default();
    if mixed || !(-200..=200).contains(&exponent) {
        let factor = one.scale_exp2(-exponent);
        for (i, x) in signal.iter_mut().enumerate() {
            *x = T::sum_products(&[(factor / sd(i), [*x])]);
        }
    }

    // Within a cluster use the original block, adding a common
    // fraction of average variance only if the rank check failed.
    let ridge = |basis_unit: f64| {
        if peak == 0. {
            return T::from_f64(spec.fallback_ridge * 1e-12);
        }
        let coeff = one * spec.fallback_ridge / (p as f64) / unit / basis_unit / basis_unit;
        let terms = (0..p)
            .map(|i| (coeff, [spec.covariance[i][i]]))
            .collect::<Vec<_>>();
        T::sum_products(&terms)
    };
    let ridge_t = if use_fallback { ridge(1.) } else { T::zero() };
    let sig_k_all: Vec<_> = knot_indices.iter().map(|&i| cov[i].clone()).collect();
    let sig_kk_t: Vec<_> = sig_k_all
        .iter()
        .enumerate()
        .map(|(a, row)| {
            let mut block: Vec<_> = knot_indices.iter().map(|&j| row[j]).collect();
            if use_fallback {
                block[a] += ridge_t;
            }
            block
        })
        .collect();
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
                let mut base = cov[i][j];
                if use_fallback && i == j {
                    base += ridge_t;
                }
                base
            } else {
                let mut cross = T::zero();
                for ka in 0..k {
                    cross += cov[i][knot_indices[ka]] * bt_mat[ka][j];
                }
                cross
            };
            vecchia_cov[i][j] = v;
            vecchia_cov[j][i] = v;
        }
    }

    let mut intra_cluster_weights = Vec::with_capacity(m);
    for cluster in &clusters {
        let nc = cluster.len();
        if nc == 1 {
            intra_cluster_weights.push(vec![T::one()]);
            continue;
        }
        let u_c_sig: Vec<T> = cluster.iter().map(|&idx| signal[idx]).collect();
        let block = || {
            cluster
                .iter()
                .map(|&i| cluster.iter().map(|&j| vecchia_cov[i][j]).collect())
                .collect::<Vec<_>>()
        };
        let budget = |mut raw: Vec<T>, tol| {
            if mixed {
                for (x, &i) in raw.iter_mut().zip(cluster) {
                    *x = *x / vol[i];
                }
            }
            normalize_direction(raw, tol)
        };
        let w_c = TapeScope::rollback_on_err(|| {
            let raw = if use_fallback {
                solve_linear_single_rhs_t(&block(), &u_c_sig)?
            } else {
                solve_cluster_woodbury_t(cluster, &is_knot, &cov, &u_c_sig)?
            };
            budget(raw, 1e-12)
        });
        let weights = match w_c {
            // A dollar-neutral direction cannot carry a cluster budget.
            Err(SchurAllocationError::InfeasibleConstraints) => {
                let ones = cluster
                    .iter()
                    .map(|&i| T::one() / sd(i))
                    .collect::<Vec<_>>();
                let raw = solve_linear_single_rhs_t(&block(), &ones)?;
                budget(raw, 1e-14)?
            }
            result => result?,
        };
        intra_cluster_weights.push(weights);
    }

    // Each reduced direction is D w_c in correlation units. A
    // passive rescaling of its column cancels from the final budget.
    let mut basis = std::borrow::Cow::Borrowed(intra_cluster_weights.as_slice());
    let mut basis_units = vec![1.; m];
    if mixed {
        for (c, cluster) in clusters.iter().enumerate() {
            let column = &mut basis.to_mut()[c];
            let scale = column
                .iter()
                .zip(cluster)
                .map(|(w, &i)| w.val().abs() * vol[i])
                .fold(0., f64::max);
            basis_units[c] = scale;
            for (w, &i) in column.iter_mut().zip(cluster) {
                *w = T::sum_products(&[(one * vol[i] / scale, [*w])]);
            }
        }
    }

    // Inter-cluster reduced m x m Vecchia covariance \Omega_{ab} = w_a^T \hat{\Sigma}_Vecchia w_b.
    let mut omega_inter = vec![vec![T::zero(); m]; m];
    let mut mu_inter = vec![T::zero(); m];
    for a in 0..m {
        let mut mu_a = T::zero();
        for (loc_i, &glob_i) in clusters[a].iter().enumerate() {
            mu_a += basis[a][loc_i] * signal[glob_i];
        }
        mu_inter[a] = mu_a;

        for b in a..m {
            let mut quad = T::zero();
            for (loc_i, &glob_i) in clusters[a].iter().enumerate() {
                let wi = basis[a][loc_i];
                for (loc_j, &glob_j) in clusters[b].iter().enumerate() {
                    quad += wi * vecchia_cov[glob_i][glob_j] * basis[b][loc_j];
                }
            }
            omega_inter[a][b] = quad;
            omega_inter[b][a] = quad;
        }
    }

    let mut inter_raw =
        match TapeScope::rollback_on_err(|| solve_linear_single_rhs_t(&omega_inter, &mu_inter)) {
            Ok(sol) => sol,
            Err(_) => {
                use_fallback = true;
                for (a, row) in omega_inter.iter_mut().enumerate() {
                    row[a] += ridge(basis_units[a]);
                }
                solve_linear_single_rhs_t(&omega_inter, &mu_inter)?
            }
        };
    if mixed {
        for (x, unit) in inter_raw.iter_mut().zip(basis_units) {
            *x = *x / unit;
        }
    }
    let inter_cluster_weights = normalize_direction(inter_raw, 1e-14)?;

    let mut weights = vec![T::zero(); p];
    for (c_id, cls) in clusters.iter().enumerate() {
        let eta_c = inter_cluster_weights[c_id];
        for (loc_i, &glob_i) in cls.iter().enumerate() {
            weights[glob_i] = eta_c * intra_cluster_weights[c_id][loc_i];
        }
    }
    if mixed || unit != 1. {
        for i in 0..p {
            for j in i..p {
                let value = if !mixed {
                    vecchia_cov[i][j] * unit
                } else if cluster_of[i] == cluster_of[j] || is_knot[i] || is_knot[j] {
                    // Conditioning reproduces these entries exactly.
                    spec.covariance[i][j]
                } else {
                    T::sum_products(&[(one * vol[i] * vol[j], [vecchia_cov[i][j]])])
                };
                vecchia_cov[i][j] = value;
                vecchia_cov[j][i] = value;
            }
        }
    }
    let portfolio_variance = quad_form_t(&vecchia_cov, &weights);
    if !weights.iter().all(|x| x.all_lanes_finite())
        || !vecchia_cov.iter().flatten().all(Real::all_lanes_finite)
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

// det(I − Uᵀ A⁻¹ U K⁻¹) is invariant under diagonal congruence.
// Conditioning on correlations avoids an explicit ill-scaled K inverse.
fn vecchia_capacitance(
    cov: &[Vec<f64>],
    vol: &[f64],
    clusters: &[Vec<usize>],
    knots: &[usize],
    is_knot: &[bool],
) -> f64 {
    if vol.contains(&0.) {
        return 0.;
    }
    let block = |rows: &[usize], cols: &[usize]| {
        DMatrix::from_fn(rows.len(), cols.len(), |r, c| {
            let i = rows[r];
            let j = cols[c];
            if i == j {
                1.
            } else {
                cov[i][j] / vol[i].min(vol[j]) / vol[i].max(vol[j])
            }
        })
    };
    let Some(kc) = Cholesky::new(block(knots, knots)) else {
        return 0.;
    };
    if kc.l().diagonal().iter().any(|d| d * d <= 1e-10) {
        return 0.;
    }
    let k = knots.len();
    let mut min_det = 1_f64;
    for cluster in clusters {
        let rem: Vec<_> = cluster.iter().copied().filter(|&i| !is_knot[i]).collect();
        if rem.is_empty() {
            continue;
        }
        let Some(ac) = Cholesky::new(block(&rem, &rem)) else {
            return 0.;
        };
        if ac
            .l()
            .diagonal()
            .iter()
            .any(|d| d * d <= 64. * f64::EPSILON * rem.len() as f64)
        {
            return 0.;
        }
        let u = block(&rem, knots);
        let cap = DMatrix::identity(k, k) - kc.solve(&(u.transpose() * ac.solve(&u)));
        let det = cap.determinant();
        if !det.is_finite() {
            return 0.;
        }
        min_det = min_det.min(det);
    }
    min_det
}

fn normalize_direction<T: Real>(mut raw: Vec<T>, tol: f64) -> Result<Vec<T>, SchurAllocationError> {
    let peak = raw.iter().map(|x| x.val().abs()).fold(0., f64::max);
    let unit = crate::allocation::extreme_unit(peak);
    if unit != 1. {
        for x in &mut raw {
            *x = *x / unit;
        }
    }
    let total = raw.iter().fold(T::zero(), |sum, &v| sum + v);
    if !total.all_lanes_finite() || total.val().abs() <= tol * (peak / unit) {
        return Err(SchurAllocationError::InfeasibleConstraints);
    }
    for x in &mut raw {
        *x /= total;
    }
    Ok(raw)
}

// The local block is [[A,B],[B',D]] with D indexed by its own knots.
// Eliminating the non-knots once gives the rank-k Woodbury correction.
// Global knots outside this cluster only enter the inter-cluster covariance.
fn solve_cluster_woodbury_t<T: Real>(
    cluster: &[usize],
    is_knot: &[bool],
    cov: &[Vec<T>],
    rhs: &[T],
) -> Result<Vec<T>, SchurAllocationError> {
    let (knots, rem): (Vec<_>, Vec<_>) = (0..cluster.len()).partition(|&i| is_knot[cluster[i]]);
    let entry = |i: usize, j: usize| cov[cluster[i]][cluster[j]];
    let block = |indices: &[usize]| {
        indices
            .iter()
            .map(|&i| indices.iter().map(|&j| entry(i, j)).collect())
            .collect::<Vec<Vec<T>>>()
    };
    if knots.is_empty() || rem.is_empty() {
        let all: Vec<_> = (0..cluster.len()).collect();
        return solve_linear_single_rhs_t(&block(&all), rhs);
    }
    // A⁻¹ [r, B] from one elimination.
    let cols = rem
        .iter()
        .map(|&i| {
            std::iter::once(rhs[i])
                .chain(knots.iter().map(|&j| entry(i, j)))
                .collect()
        })
        .collect::<Vec<_>>();
    let solved = solve_linear_multi_rhs_t(&block(&rem), &cols)?;
    let mut schur = block(&knots);
    let mut reduced = Vec::with_capacity(knots.len());
    for (i, &ki) in knots.iter().enumerate() {
        let product = |j: usize| {
            rem.iter()
                .zip(&solved)
                .fold(T::zero(), |a, (&r, row)| a + entry(ki, r) * row[j])
        };
        reduced.push(rhs[ki] - product(0));
        for (j, x) in schur[i].iter_mut().enumerate() {
            *x -= product(j + 1);
        }
    }
    let z = solve_linear_single_rhs_t(&schur, &reduced)?;
    let mut out = vec![T::zero(); cluster.len()];
    for (&i, &x) in knots.iter().zip(&z) {
        out[i] = x;
    }
    for (&i, row) in rem.iter().zip(&solved) {
        out[i] = row[0] - dot_t(&row[1..], &z);
    }
    Ok(out)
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
    ward_forest(
        crate::allocation::correlation_profile_distances(cov),
        num_clusters,
    )
    .into_iter()
    .map(|node| {
        let mut group = node.leaves();
        group.sort_unstable();
        group
    })
    .collect()
}

fn select_medoid_knots(cov: &[Vec<f64>], k: usize) -> Vec<usize> {
    let p = cov.len();
    let sd: Vec<f64> = (0..p).map(|i| cov[i][i].sqrt()).collect();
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
    /// Per-horizon L1 turnover `||w_h - w_{h-1}||_1` (`H`), with zero subgradient for an exact tie.
    pub period_turnovers: Vec<T>,
    /// Total L1 turnover `\sum_{h=1}^H ||w_h - w_{h-1}||_1`.
    pub total_turnover: T,
    /// Maximum KKT residual after normalizing objective and factor units.
    pub kkt_residual: f64,
    /// Maximum absolute budget residual `\max_h |1^T w_h - 1|` in `f64`.
    pub max_budget_error: f64,
    /// Maximum absolute factor-neutrality residual `\max_h ||B^T w_h||_\infty` in `f64`.
    pub max_factor_exposure_abs: f64,
    /// Number of primal-dual Newton + active-set polish iterations executed.
    pub iterations: usize,
}

/// Solve the multi-period problem and lift sensitivities through the active-face
/// KKT equations. The report includes the normalized primal and dual residual.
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
        covs_f64.push(validated_covariance(cov_h, false)?);
    }

    let mut tc_mat_f64 = match &spec.transaction_cost_matrix {
        Some(tc) => {
            if tc.len() != p || tc.iter().any(|r| r.len() != p) {
                return Err(SchurAllocationError::InvalidInput);
            }
            validated_covariance(tc, true)?
        }
        None => {
            let mut eye = vec![vec![0.0_f64; p]; p];
            for (i, row) in eye.iter_mut().enumerate() {
                row[i] = 1.0;
            }
            eye
        }
    };

    let mut smooth_rates_f64 = match &spec.smooth_tc_rates {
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
        if lb_f64[i] > ub_f64[i] {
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

    // Find a strictly interior (on non-fixed coordinates) feasible single-period point w_init.
    let w_feas_1 = find_strictly_interior_single_period(&a_eq_rows, &b_eq_rows, &lb_f64, &ub_f64)?;

    // Solve primal-dual interior-point + exact active-face KKT polish in f64.
    let mut mu_f64: Vec<Vec<f64>> = spec
        .expected_returns
        .iter()
        .map(|row| row.iter().map(|x| x.val() - row[0].val()).collect())
        .collect();
    let w0_f64: Vec<f64> = spec.initial_weights.iter().map(|x| x.val()).collect();
    let lam_f64 = spec.risk_aversion.val();
    let mut kappa_f64: Vec<f64> = spec.turnover_penalties.iter().map(|x| x.val()).collect();

    // A common return per horizon is constant on the budget plane. Scale
    // the remaining objective as a whole before applying KKT tolerances.
    let cov_peak = covs_f64
        .iter()
        .flatten()
        .flatten()
        .copied()
        .fold(0., f64::max);
    let tc_peak = tc_mat_f64.iter().flatten().copied().fold(0., f64::max);
    let objective_scale = mu_f64
        .iter()
        .flatten()
        .map(|x| x.abs())
        .chain(kappa_f64.iter().map(|k| k * tc_peak))
        .chain(smooth_rates_f64.iter().flatten().copied())
        .fold(lam_f64 * cov_peak, f64::max);
    if !objective_scale.is_finite() || objective_scale <= 0. {
        return Err(SchurAllocationError::ConvergenceFailed);
    }
    // Apply each coefficient before division into objective units. A
    // representable normalized Hessian can have λ / scale above MAX.
    for x in covs_f64.iter_mut().flatten().flatten() {
        *x = (*x * lam_f64) / objective_scale;
    }
    if tc_peak > 0. {
        for x in tc_mat_f64.iter_mut().flatten() {
            *x /= tc_peak;
        }
    }
    for k in &mut kappa_f64 {
        *k *= tc_peak;
    }
    for value in mu_f64
        .iter_mut()
        .flatten()
        .chain(&mut kappa_f64)
        .chain(smooth_rates_f64.iter_mut().flatten())
    {
        *value /= objective_scale;
    }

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
        spec_has_active_derivatives(spec),
    )?;

    // Net offsetting signed exposures before rounding to the caller's units.
    let mut max_budget_error = 0.0_f64;
    let mut max_factor_exposure_abs = 0.0_f64;
    let mut terms = Vec::new();
    for wh in primal_sol.x.chunks_exact(p) {
        let sum_w = crate::wdro_evar_allocation::sum(wh);
        if !sum_w.is_finite() {
            return Err(SchurAllocationError::ConvergenceFailed);
        }
        max_budget_error = max_budget_error.max((sum_w - 1.0).abs());
        for f_col in 0..k_f {
            terms.clear();
            terms.extend(
                spec.factor_exposure_matrix
                    .iter()
                    .map(|row| row[f_col].val()),
            );
            let exp_f = crate::risk_measures::dot(&terms, wh);
            if !exp_f.is_finite() {
                return Err(SchurAllocationError::ConvergenceFailed);
            }
            max_factor_exposure_abs = max_factor_exposure_abs.max(exp_f.abs());
        }
    }

    let weights_trajectory = if let Some(inverse) = &primal_sol.kkt_inv {
        lift_multi_period_active_face_ift(
            spec,
            &primal_sol,
            inverse,
            &kept_factor_cols,
            smooth_eps,
            objective_scale,
        )?
    } else {
        primal_sol
            .x
            .chunks_exact(p)
            .map(|w| w.iter().copied().map(T::from_f64).collect())
            .collect()
    };

    // Evaluate net multi-period utility and turnover diagnostics in T.
    let mut utility = OrderedRiskSum::default();
    let mut period_turnovers = Vec::with_capacity(h_len);
    let mut turnover = OrderedRiskSum::default();
    for h in 0..h_len {
        let wh = &weights_trajectory[h];
        let w_prev = if h == 0 {
            &spec.initial_weights
        } else {
            &weights_trajectory[h - 1]
        };
        let dw: Vec<T> = (0..p).map(|i| wh[i] - w_prev[i]).collect();

        utility.add(crate::wdro_evar_allocation::dot(
            &spec.expected_returns[h],
            wh,
        ));
        utility.add(-quadratic_charge(
            wh,
            Some(&spec.covariances[h]),
            spec.risk_aversion,
        ));
        utility.add(-quadratic_charge(
            &dw,
            spec.transaction_cost_matrix.as_deref(),
            spec.turnover_penalties[h],
        ));
        if let Some(rates) = &spec.smooth_tc_rates {
            for (&d, &rate) in dw.iter().zip(rates) {
                utility.add(-rate * abs_ad(d, smooth_eps));
            }
        }
        let mut traded = OrderedRiskSum::default();
        for d in dw {
            if d.val() != 0. {
                traded.add(d.abs());
            }
        }
        let period = traded.value();
        turnover.add(period);
        period_turnovers.push(period);
    }
    let total_net_utility = utility.value();
    let total_turnover = turnover.value();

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

// Keep the multiplier inside each product. The unweighted quadratic
// form may overflow even though its actual monetary penalty is finite.
fn quadratic_charge<T: Real>(w: &[T], matrix: Option<&[Vec<T>]>, coefficient: T) -> T {
    if coefficient.val() == 0. && !coefficient.has_nonzero_derivative_lanes() {
        return T::zero();
    }
    let half = ScaledJetCoeff::from_f64(0.5);
    let mut terms = Vec::new();
    if let Some(m) = matrix {
        for (&x, row) in w.iter().zip(m) {
            for (&y, &a) in w.iter().zip(row) {
                if a.val() != 0. || a.has_nonzero_derivative_lanes() {
                    terms.push((half, [coefficient, a, x, y]));
                }
            }
        }
    } else {
        terms.extend(w.iter().map(|&x| (half, [coefficient, T::one(), x, x])));
    }
    T::sum_products(&terms)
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
    kkt_inv: Option<DMatrix<f64>>,
    kkt_residual: f64,
    iterations: usize,
}

#[allow(clippy::too_many_arguments)]
fn solve_multi_period_primal_f64(
    mu: &[Vec<f64>],
    covs: &[Vec<Vec<f64>>],
    w0: &[f64],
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
    need_ift: bool,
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
                lb[i].midpoint(ub[i])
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
                    let hij = covs[h][i][j];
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
                        let rad = dw.hypot(smooth_eps);
                        let g_i = tau_i * (dw / rad);
                        let h_ii = tau_i * (smooth_eps / rad).powi(2) / rad;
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
                    let pad = 1e-15 * (u_vec[j] - l_vec[j]).min(1.);
                    x[j] = (x[j] + step_p * sol[j]).clamp(l_vec[j] + pad, u_vec[j] - pad);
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
        for _newton in 0..32 {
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
            let Some(step) = kkt_f.lu().solve(&rhs_f) else {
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

            // A full Newton step can jump across a narrow pseudo-Huber
            // transition. On a feasible face the directional slope of the
            // quadratic model is (t-1) dᵀHd. Replace just the nonlinear
            // part with its exact slope and bracket the minimum if crossed.
            if let Some(rates) = smooth_rates
                && r_prim.amax() < 1e-10
                && alpha > 0.0
            {
                let descent = step.rows(0, n_free).dot(&rhs_f.rows(0, n_free));
                let mut dx = vec![0.0; n_tot];
                for (fa, &ia) in free_indices.iter().enumerate() {
                    dx[ia] = step[fa];
                }
                let slope = |t: f64| {
                    let mut s = (t - 1.0) * descent;
                    for j in 0..n_tot {
                        let u = x[j] - if j < p { w0[j] } else { x[j - p] };
                        let v = dx[j] - if j < p { 0.0 } else { dx[j - p] };
                        let r = u.hypot(smooth_eps);
                        let y = u + t * v;
                        let linear = u / r + (t * v / r) * (smooth_eps / r).powi(2);
                        s += rates[j % p] * v * (y / y.hypot(smooth_eps) - linear);
                    }
                    s
                };
                if descent > 0.0 && slope(alpha) > 0.25 * descent {
                    let mut low = 0.0;
                    for _ in 0..32 {
                        let mid = 0.5 * (low + alpha);
                        if slope(mid) > 0.0 {
                            alpha = mid;
                        } else {
                            low = mid;
                        }
                    }
                    blocking = None;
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

    // Verify the polished solution before computing any sensitivities.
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
    let kkt_inv = need_ift.then(|| {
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
        // With J_q = -I, the IFT Jacobian equals K_0^{-1}.
        let neg_eye = -DMatrix::<f64>::identity(dim, dim);
        let ift_sys = IftSystemSensitivity::new(kkt_f, neg_eye);
        ift_sys.jacobian_dtheta_dq()
    });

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

/// Each residual correction with the frozen KKT inverse recovers one derivative order.
fn lift_multi_period_active_face_ift<T: Real>(
    spec: &MultiPeriodConvexAllocationSpec<T>,
    primal: &MultiPeriodPrimalSolution,
    kkt_inv: &DMatrix<f64>,
    kept_factor_cols: &[(usize, f64)],
    smooth_eps: f64,
    objective_scale: f64,
) -> Result<Vec<Vec<T>>, SchurAllocationError> {
    let h_len = spec.expected_returns.len();
    let p = spec.initial_weights.len();
    let n_tot = h_len * p;
    let m_eq_1 = 1 + kept_factor_cols.len();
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

    let weighted = |a: &[Vec<T>], i: usize, j: usize, weight: T| {
        let v = weight * a[i][j];
        if i == j {
            v
        } else {
            v * 0.5 + (weight * a[j][i]) * 0.5
        }
    };
    let eval_kkt_residual_t = |z_cur: &[T]| -> Vec<T> {
        let x_cur = assemble_x(z_cur);
        let nu_cur = &z_cur[n_free..];
        let mut grad = vec![T::zero(); n_tot];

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
                for (j, &weight) in wh.iter().enumerate() {
                    sg += weighted(&spec.covariances[h], i, j, spec.risk_aversion) * weight;
                }
                grad[off + i] += (spec.expected_returns[h][0] - spec.expected_returns[h][i]) + sg;
            }

            if kap.val() > 0.0 || kap.has_nonzero_derivative_lanes() {
                for i in 0..p {
                    let tg = match &spec.transaction_cost_matrix {
                        Some(tc) => {
                            let mut s = T::zero();
                            for j in 0..p {
                                s += weighted(tc, i, j, kap) * (wh[j] - w_prev[j]);
                            }
                            s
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
                    let rad = ql_math::scaled_math::hypot(dw, T::from_f64(smooth_eps));
                    let g_i = rates[i] * (dw / rad);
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
                grad[off_x + i] = grad[off_x + i] / objective_scale + nu_budget;
            }
            eq_res[off_m] = sum_w - 1.0;

            // Factor neutrality rows: B_{:, col}^T w_h = 0
            for (r_local, &(f_col, unit)) in kept_factor_cols.iter().enumerate() {
                let nu_r = nu_cur[off_m + 1 + r_local];
                let mut f_exp = T::zero();
                for i in 0..p {
                    let b_if = spec.factor_exposure_matrix[i][f_col] / unit;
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

    for _ in 0..T::derivative_order() {
        let res = eval_kkt_residual_t(&z_t);
        let neg_res: Vec<T> = res.into_iter().map(|v| -v).collect();
        let dz = apply_f64_mat_to_t_vec(kkt_inv, &neg_res);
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

type IndependentEqualities = (Vec<Vec<f64>>, Vec<f64>, Vec<(usize, f64)>);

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
        let unit = b_mat
            .iter()
            .map(|row| row[col].val().abs())
            .fold(0., f64::max);
        if unit == 0. {
            continue;
        }
        let cand: Vec<f64> = b_mat.iter().map(|row| row[col].val() / unit).collect();
        let cand_norm = cand.iter().map(|x| x * x).sum::<f64>().sqrt();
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
            let q_new: Vec<f64> = orth.into_iter().map(|v| v / rem_norm).collect();
            let qr_new = -implied_rhs / rem_norm;
            q_basis.push(q_new);
            q_rhs.push(qr_new);
            rows.push(cand);
            rhs.push(0.0);
            kept_cols.push((col, unit));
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

    // Bound the starting margin in units of the portfolio budget. A loose
    // short or long limit must not move the initial point arbitrarily far.
    let mut center = vec![0.0_f64; p];
    for i in 0..p {
        let span = (ub[i] - lb[i]).min(1.0);
        if span <= 1e-13 {
            center[i] = lb[i].midpoint(ub[i]);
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

    let solve_projection =
        |lo: &[f64], hi: &[f64], nu_init: &mut DVector<f64>| -> Option<Vec<f64>> {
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
                // Antiderivative of clamp(u, lo, hi), up to a constant.
                // Avoid squaring a distant bound when u lies inside the box.
                let dual_obj = |cand_nu: &DVector<f64>| -> f64 {
                    let y = a_mat.transpose() * cand_nu;
                    let mut val = -b_vec.dot(cand_nu);
                    for i in 0..p {
                        let u = center[i] + y[i];
                        let w = u.clamp(lo[i], hi[i]);
                        val += w * (u - 0.5 * w);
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
        let span = (ub[i] - lb[i]).min(1.0);
        let pad = 1e-3 * span;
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
        let span = (ub[i] - lb[i]).min(1.);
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

fn validated_covariance<T: Real>(
    cov: &[Vec<T>],
    allow_singular: bool,
) -> Result<Vec<Vec<f64>>, SchurAllocationError> {
    crate::allocation::validate_covariance(cov, allow_singular).map_err(|error| match error {
        crate::AllocationError::SingularCovariance => SchurAllocationError::NonPositiveDefinite,
        _ => SchurAllocationError::InvalidInput,
    })?;
    Ok(cov
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, x)| x.val().midpoint(cov[j][i].val()))
                .collect()
        })
        .collect())
}

fn training_covariance(
    returns: &[Vec<f64>],
    start: usize,
    end: usize,
) -> Result<Vec<Vec<f64>>, SchurAllocationError> {
    let p = returns[0].len();
    let training = returns[..start].iter().chain(&returns[end..]);
    let count = returns.len() - (end - start);
    if count < 2 {
        return Err(SchurAllocationError::InvalidInput);
    }
    // Fit each column relative to the first training observation.
    // The held-out rows do not enter either the origins or the scale.
    let mut origin = training.clone().next().unwrap().clone();
    let mut unit = training
        .clone()
        .flat_map(|row| row.iter().zip(&origin))
        .map(|(v, a)| (v - a).abs())
        .fold(f64::MIN_POSITIVE, f64::max);
    if !unit.is_finite() {
        origin.fill(0.);
        unit = f64::MAX;
    }
    let mut mean = vec![0.0_f64; p];
    for row in training.clone() {
        for j in 0..p {
            mean[j] += (row[j] - origin[j]) / unit;
        }
    }
    for m in &mut mean {
        *m /= count as f64;
    }
    let mut cov = vec![vec![0.0_f64; p]; p];
    for row in training {
        for i in 0..p {
            let di = (row[i] - origin[i]) / unit - mean[i];
            for j in i..p {
                cov[i][j] += di * ((row[j] - origin[j]) / unit - mean[j]);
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
    let avg_var = if tr > 0. { tr / p as f64 } else { 1. };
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
    crate::allocation::reduce_augmented(&mut aug, pivot_tol)
        .map_err(|_| SchurAllocationError::NonPositiveDefinite)?;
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
